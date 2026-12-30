import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src.database import load_sales_transactions

FEATURES_PATH = PROJECT_ROOT / "data" / "features.csv"
TARGET_COLUMN = "quantity_sold"
LAG_DAYS = (7, 14, 30)
ROLLING_WINDOWS = (7, 14)
IDENTIFIER_COLUMNS = ["date", "product_id"]
NUMERIC_FEATURES = [
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_30",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_14",
    "rolling_std_14",
    "day_of_week",
    "month",
    "is_weekend",
    "promo_active",
    "stock_level",
]
CATEGORICAL_FEATURES = ["category"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def sort_transactions(transactions):
    return transactions.sort_values(["product_id", "date"]).reset_index(drop=True)


def add_lag_features(transactions):
    featured = transactions.copy()
    sales_by_product = featured.groupby("product_id")[TARGET_COLUMN]
    for lag in LAG_DAYS:
        featured[f"sales_lag_{lag}"] = sales_by_product.shift(lag)
    return featured


def add_rolling_features(transactions):
    featured = transactions.copy()
    previous_sales = featured.groupby("product_id")[TARGET_COLUMN].shift(1)
    for window in ROLLING_WINDOWS:
        rolling_history = previous_sales.groupby(featured["product_id"]).rolling(
            window=window, min_periods=window
        )
        featured[f"rolling_mean_{window}"] = rolling_history.mean().reset_index(level=0, drop=True)
        featured[f"rolling_std_{window}"] = rolling_history.std().reset_index(level=0, drop=True)
    return featured


def add_calendar_features(transactions):
    featured = transactions.copy()
    featured["day_of_week"] = featured["date"].dt.dayofweek
    featured["month"] = featured["date"].dt.month
    featured["is_weekend"] = (featured["day_of_week"] >= 5).astype(int)
    return featured


def build_feature_frame(transactions):
    featured = sort_transactions(transactions)
    featured = add_lag_features(featured)
    featured = add_rolling_features(featured)
    featured = add_calendar_features(featured)
    featured = featured.dropna(subset=NUMERIC_FEATURES).reset_index(drop=True)
    return featured[IDENTIFIER_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]]


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )


def load_features(features_path=FEATURES_PATH):
    features_path = Path(features_path)
    if not features_path.exists():
        raise FileNotFoundError(
            f"feature file not found at {features_path}. Run 'python src/features.py' first."
        )
    return pd.read_csv(features_path, parse_dates=["date"])


def main():
    transactions = load_sales_transactions()
    features = build_feature_frame(transactions)
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURES_PATH, index=False)
    print(f"engineered {len(features)} rows from {len(transactions)} transactions")
    print(f"date range: {features['date'].min().date()} to {features['date'].max().date()}")
    print(f"features written to {FEATURES_PATH}")


if __name__ == "__main__":
    main()
