import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.database import load_sales_transactions
from src.features import (
    FEATURE_COLUMNS,
    FEATURES_PATH,
    TARGET_COLUMN,
    build_feature_frame,
    build_preprocessor,
    load_features,
)

EXPERIMENT_NAME = "sadat-surgical-demand-forecasting"
TRACKING_PATH = PROJECT_ROOT / "mlruns"
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
BASELINE_FEATURE = "sales_lag_7"
BASELINE_NAME = "previous_week_baseline"
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
RANDOM_STATE = 42

MODEL_CONFIGURATIONS = {
    "random_forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=16,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "gradient_boosting": GradientBoostingRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        random_state=RANDOM_STATE,
    ),
}


def load_training_frame():
    if FEATURES_PATH.exists():
        return load_features(FEATURES_PATH)
    return build_feature_frame(load_sales_transactions())


def split_chronologically(features, train_fraction=TRAIN_FRACTION, validation_fraction=VALIDATION_FRACTION):
    ordered_dates = np.sort(features["date"].unique())
    train_cutoff = ordered_dates[int(len(ordered_dates) * train_fraction)]
    validation_cutoff = ordered_dates[int(len(ordered_dates) * (train_fraction + validation_fraction))]

    train = features[features["date"] < train_cutoff]
    validation = features[(features["date"] >= train_cutoff) & (features["date"] < validation_cutoff)]
    test = features[features["date"] >= validation_cutoff]
    return train, validation, test


def evaluate_predictions(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def flatten_metrics(validation_metrics, test_metrics):
    flattened = {f"validation_{name}": value for name, value in validation_metrics.items()}
    flattened.update({f"test_{name}": value for name, value in test_metrics.items()})
    return flattened


def build_model_pipeline(estimator):
    return Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])


def extract_feature_importance(pipeline):
    estimator = pipeline.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return None
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importance = pd.DataFrame(
        {"feature": feature_names, "importance": estimator.feature_importances_}
    )
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)


def log_training_run(run_name, params, metrics, pipeline=None, importance=None, input_example=None):
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_dict(metrics, "metrics.json")
        if pipeline is not None:
            mlflow.sklearn.log_model(pipeline, artifact_path="model", input_example=input_example)
        if importance is not None:
            with tempfile.TemporaryDirectory() as directory:
                importance_path = Path(directory) / "feature_importance.csv"
                importance.to_csv(importance_path, index=False)
                mlflow.log_artifact(str(importance_path))


def format_results_table(results):
    header = f"{'model':<24}{'MAE':>10}{'RMSE':>10}{'R2':>10}"
    lines = [header, "-" * len(header)]
    for name, metrics in results.items():
        lines.append(
            f"{name:<24}{metrics['mae']:>10.3f}{metrics['rmse']:>10.3f}{metrics['r2']:>10.3f}"
        )
    return "\n".join(lines)


def main():
    features = load_training_frame()
    train, validation, test = split_chronologically(features)
    split_sizes = {
        "train_size": len(train),
        "validation_size": len(validation),
        "test_size": len(test),
    }

    train_features = train[FEATURE_COLUMNS]
    train_target = train[TARGET_COLUMN]
    validation_features = validation[FEATURE_COLUMNS]
    validation_target = validation[TARGET_COLUMN]
    test_features = test[FEATURE_COLUMNS]
    test_target = test[TARGET_COLUMN]

    TRACKING_PATH.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_PATH.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    validation_results = {}
    test_results = {}

    baseline_validation = evaluate_predictions(
        validation_target, validation_features[BASELINE_FEATURE].clip(lower=0)
    )
    baseline_test = evaluate_predictions(test_target, test_features[BASELINE_FEATURE].clip(lower=0))
    validation_results[BASELINE_NAME] = baseline_validation
    test_results[BASELINE_NAME] = baseline_test
    log_training_run(
        BASELINE_NAME,
        {"model_type": BASELINE_NAME, "baseline_feature": BASELINE_FEATURE, **split_sizes},
        flatten_metrics(baseline_validation, baseline_test),
    )

    trained_pipelines = {}
    for model_name, estimator in MODEL_CONFIGURATIONS.items():
        pipeline = build_model_pipeline(estimator)
        pipeline.fit(train_features, train_target)

        validation_metrics = evaluate_predictions(
            validation_target, np.clip(pipeline.predict(validation_features), 0, None)
        )
        test_metrics = evaluate_predictions(
            test_target, np.clip(pipeline.predict(test_features), 0, None)
        )
        validation_results[model_name] = validation_metrics
        test_results[model_name] = test_metrics
        trained_pipelines[model_name] = pipeline

        params = {"model_type": model_name, **split_sizes}
        params.update({f"model_{key}": value for key, value in estimator.get_params().items()})
        log_training_run(
            model_name,
            params,
            flatten_metrics(validation_metrics, test_metrics),
            pipeline=pipeline,
            importance=extract_feature_importance(pipeline),
            input_example=train_features.head(3),
        )

    best_model_name = min(trained_pipelines, key=lambda name: validation_results[name]["mae"])
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(trained_pipelines[best_model_name], MODEL_PATH)

    print(f"train rows: {split_sizes['train_size']} "
          f"({train['date'].min().date()} to {train['date'].max().date()})")
    print(f"validation rows: {split_sizes['validation_size']} "
          f"({validation['date'].min().date()} to {validation['date'].max().date()})")
    print(f"test rows: {split_sizes['test_size']} "
          f"({test['date'].min().date()} to {test['date'].max().date()})")
    print()
    print("validation performance")
    print(format_results_table(validation_results))
    print()
    print("test performance")
    print(format_results_table(test_results))
    print()
    print(f"selected model: {best_model_name}")
    print(f"model artifact written to {MODEL_PATH}")
    print(f"mlflow tracking directory: {TRACKING_PATH}")


if __name__ == "__main__":
    main()
