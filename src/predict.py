import os
import sys
from enum import Enum
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from joblib import load

from src.features import FEATURE_COLUMNS, LAG_DAYS, ROLLING_WINDOWS

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
FORECAST_HORIZON_DAYS = 7
MINIMUM_HISTORY_DAYS = max(LAG_DAYS)
PRODUCT_ID_PATTERN = r"^(SI|MS)-\d{3}$"
REQUIRED_REQUEST_FIELDS = ("product_id", "category", "stock_level", "promo_active", "history")
REQUIRED_HISTORY_FIELDS = ("date", "quantity_sold")


class ProductCategory(str, Enum):
    SURGICAL_INSTRUMENTS = "Surgical Instruments"
    MEDICAL_SUPPLIES = "Medical Supplies"


VALID_CATEGORIES = tuple(category.value for category in ProductCategory)


def resolve_model_path():
    return Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))


def load_model(model_path=None):
    model_path = Path(model_path) if model_path is not None else resolve_model_path()
    if not model_path.exists():
        raise FileNotFoundError(
            f"model artifact not found at {model_path}. Run 'python src/train.py' first."
        )
    return load(model_path)


def build_history_series(history):
    if len(history) < MINIMUM_HISTORY_DAYS:
        raise ValueError(
            f"history must contain at least {MINIMUM_HISTORY_DAYS} consecutive daily observations"
        )

    observations = pd.DataFrame(list(history))
    missing_fields = [field for field in REQUIRED_HISTORY_FIELDS if field not in observations.columns]
    if missing_fields:
        raise ValueError(f"history entries are missing fields: {', '.join(missing_fields)}")

    observations["date"] = pd.to_datetime(observations["date"])
    observations = observations.sort_values("date")
    if observations["date"].duplicated().any():
        raise ValueError("history contains duplicate dates")
    if (observations["date"].diff().dropna() != pd.Timedelta(days=1)).any():
        raise ValueError("history must contain consecutive daily observations without gaps")

    return pd.Series(
        observations["quantity_sold"].astype(float).to_numpy(), index=observations["date"]
    )


def validate_request(request):
    missing_fields = [
        field for field in REQUIRED_REQUEST_FIELDS if request.get(field) is None
    ]
    if missing_fields:
        raise ValueError(f"missing required fields: {', '.join(missing_fields)}")
    if request["category"] not in VALID_CATEGORIES:
        raise ValueError(f"category must be one of: {', '.join(VALID_CATEGORIES)}")
    if int(request["stock_level"]) < 0:
        raise ValueError("stock_level must be zero or positive")
    return build_history_series(request["history"])


def build_feature_row(sales_history, forecast_date, request):
    feature_values = {}
    for lag in LAG_DAYS:
        lag_date = forecast_date - pd.Timedelta(days=lag)
        if lag_date not in sales_history.index:
            raise ValueError(f"history does not cover the lag date {lag_date.date()}")
        feature_values[f"sales_lag_{lag}"] = float(sales_history.loc[lag_date])

    for window in ROLLING_WINDOWS:
        window_start = forecast_date - pd.Timedelta(days=window)
        window_end = forecast_date - pd.Timedelta(days=1)
        window_values = sales_history.loc[window_start:window_end]
        feature_values[f"rolling_mean_{window}"] = float(window_values.mean())
        feature_values[f"rolling_std_{window}"] = float(window_values.std(ddof=1))

    feature_values["day_of_week"] = forecast_date.dayofweek
    feature_values["month"] = forecast_date.month
    feature_values["is_weekend"] = int(forecast_date.dayofweek >= 5)
    feature_values["promo_active"] = int(bool(request["promo_active"]))
    feature_values["stock_level"] = int(request["stock_level"])
    feature_values["category"] = request["category"]
    return pd.DataFrame([feature_values], columns=FEATURE_COLUMNS)


def forecast_product_demand(model, request, horizon_days=FORECAST_HORIZON_DAYS):
    sales_history = validate_request(request)
    last_observed_date = sales_history.index.max()

    forecast = []
    for step in range(1, horizon_days + 1):
        forecast_date = last_observed_date + pd.Timedelta(days=step)
        features = build_feature_row(sales_history, forecast_date, request)
        predicted_demand = round(float(np.clip(model.predict(features)[0], 0.0, None)), 1)
        sales_history.loc[forecast_date] = predicted_demand
        forecast.append(
            {"date": forecast_date.date().isoformat(), "predicted_demand": predicted_demand}
        )

    return {"product_id": request["product_id"], "forecast": forecast}


def forecast_batch_demand(model, requests, horizon_days=FORECAST_HORIZON_DAYS):
    if not requests:
        raise ValueError("batch request must contain at least one item")
    return [forecast_product_demand(model, request, horizon_days) for request in requests]
