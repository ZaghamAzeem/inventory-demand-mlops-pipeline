from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "inventory.db"
SALES_TABLE = "sales_transactions"
SALES_COLUMNS = [
    "transaction_id",
    "date",
    "product_id",
    "product_name",
    "category",
    "stock_level",
    "promo_active",
    "quantity_sold",
]


def build_database_url(database_path=DEFAULT_DATABASE_PATH):
    return f"sqlite:///{Path(database_path).as_posix()}"


def create_database_engine(database_path=DEFAULT_DATABASE_PATH):
    database_path = Path(database_path)
    if not database_path.exists():
        raise FileNotFoundError(
            f"sqlite database not found at {database_path}. Run 'python data/make_dataset.py' first."
        )
    return create_engine(build_database_url(database_path))


def load_sales_transactions(engine=None, database_path=DEFAULT_DATABASE_PATH):
    created_engine = engine is None
    if created_engine:
        engine = create_database_engine(database_path)

    query = text(f"SELECT {', '.join(SALES_COLUMNS)} FROM {SALES_TABLE}")
    try:
        with engine.connect() as connection:
            transactions = pd.read_sql_query(query, connection)
    finally:
        if created_engine:
            engine.dispose()

    transactions["date"] = pd.to_datetime(transactions["date"])
    return transactions.sort_values(["product_id", "date"]).reset_index(drop=True)
