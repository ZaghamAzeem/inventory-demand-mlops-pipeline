import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine

from src.database import SALES_COLUMNS, create_database_engine, load_sales_transactions
from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    build_feature_frame,
    build_preprocessor,
    sort_transactions,
)

SAMPLE_DAYS = 90
SAMPLE_PRODUCTS = [
    ("SI-001", "Surgical Scissors", "Surgical Instruments", 6.0),
    ("MS-001", "Surgical Gloves", "Medical Supplies", 100.0),
]


def build_sample_transactions(num_days=SAMPLE_DAYS):
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-01", periods=num_days, freq="D")
    rows = []
    for product_id, product_name, category, base_demand in SAMPLE_PRODUCTS:
        quantities = rng.poisson(base_demand, size=num_days)
        for day_index, (current_date, quantity) in enumerate(zip(dates, quantities)):
            rows.append(
                {
                    "transaction_id": len(rows) + 1,
                    "date": current_date,
                    "product_id": product_id,
                    "product_name": product_name,
                    "category": category,
                    "stock_level": int(base_demand * 4),
                    "promo_active": int(day_index % 30 == 0),
                    "quantity_sold": int(quantity),
                }
            )
    return pd.DataFrame(rows).sample(frac=1.0, random_state=3).reset_index(drop=True)


@pytest.fixture
def sample_transactions():
    return build_sample_transactions()


@pytest.fixture
def sample_features(sample_transactions):
    return build_feature_frame(sample_transactions)


def test_sort_transactions_orders_by_product_then_date(sample_transactions):
    ordered = sort_transactions(sample_transactions)

    assert list(ordered["product_id"]) == sorted(ordered["product_id"])
    for _, group in ordered.groupby("product_id"):
        assert group["date"].is_monotonic_increasing


def test_lag_features_only_use_history_of_the_same_product(sample_transactions):
    featured = add_lag_features(sort_transactions(sample_transactions))

    for _, group in featured.groupby("product_id"):
        group = group.reset_index(drop=True)
        assert group["sales_lag_7"].iloc[:7].isna().all()
        assert group["sales_lag_7"].iloc[7] == group[TARGET_COLUMN].iloc[0]
        assert group["sales_lag_14"].iloc[20] == group[TARGET_COLUMN].iloc[6]
        assert group["sales_lag_30"].iloc[35] == group[TARGET_COLUMN].iloc[5]


def test_rolling_features_exclude_the_current_observation(sample_transactions):
    featured = add_rolling_features(sort_transactions(sample_transactions))
    group = featured[featured["product_id"] == "SI-001"].reset_index(drop=True)
    history = group[TARGET_COLUMN]

    assert group["rolling_mean_7"].iloc[:7].isna().all()
    assert group["rolling_mean_7"].iloc[10] == pytest.approx(history.iloc[3:10].mean())
    assert group["rolling_std_7"].iloc[10] == pytest.approx(history.iloc[3:10].std(ddof=1))
    assert group["rolling_mean_14"].iloc[20] == pytest.approx(history.iloc[6:20].mean())
    assert group["rolling_std_14"].iloc[20] == pytest.approx(history.iloc[6:20].std(ddof=1))


def test_calendar_features_match_the_transaction_date(sample_transactions):
    featured = add_calendar_features(sort_transactions(sample_transactions))

    assert (featured["day_of_week"] == featured["date"].dt.dayofweek).all()
    assert (featured["month"] == featured["date"].dt.month).all()
    assert (featured["is_weekend"] == (featured["date"].dt.dayofweek >= 5).astype(int)).all()
    assert set(featured["is_weekend"].unique()) == {0, 1}


def test_feature_frame_returns_expected_columns(sample_features):
    assert list(sample_features.columns) == IDENTIFIER_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]


def test_feature_frame_has_no_missing_model_features(sample_features):
    assert int(sample_features[FEATURE_COLUMNS].isna().sum().sum()) == 0
    assert int(sample_features[TARGET_COLUMN].isna().sum()) == 0


def test_feature_frame_drops_the_warmup_window_per_product(sample_features):
    expected_rows_per_product = SAMPLE_DAYS - 30
    assert len(sample_features) == expected_rows_per_product * len(SAMPLE_PRODUCTS)

    for _, group in sample_features.groupby("product_id"):
        assert len(group) == expected_rows_per_product
        assert group["date"].min() == pd.Timestamp("2025-01-01") + pd.Timedelta(days=30)


def test_preprocessor_encodes_category_and_keeps_numeric_features(sample_features):
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(sample_features[FEATURE_COLUMNS])
    encoded_categories = len(sample_features[CATEGORICAL_FEATURES[0]].unique())

    assert transformed.shape == (len(sample_features), encoded_categories + len(NUMERIC_FEATURES))
    assert not np.isnan(transformed).any()

    unseen = sample_features[FEATURE_COLUMNS].head(3).copy()
    unseen[CATEGORICAL_FEATURES[0]] = "Dental Supplies"
    unseen_transformed = preprocessor.transform(unseen)

    assert unseen_transformed[:, :encoded_categories].sum() == 0


def test_load_sales_transactions_reads_and_sorts_database_rows(tmp_path, sample_transactions):
    database_path = tmp_path / "inventory.db"
    engine = create_engine(f"sqlite:///{database_path.as_posix()}")
    sample_transactions.to_sql("sales_transactions", engine, index=False)
    engine.dispose()

    loaded = load_sales_transactions(database_path=database_path)

    assert list(loaded.columns) == SALES_COLUMNS
    assert len(loaded) == len(sample_transactions)
    assert pd.api.types.is_datetime64_any_dtype(loaded["date"])
    for _, group in loaded.groupby("product_id"):
        assert group["date"].is_monotonic_increasing


def test_create_database_engine_fails_when_database_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_database_engine(database_path=tmp_path / "missing.db")
