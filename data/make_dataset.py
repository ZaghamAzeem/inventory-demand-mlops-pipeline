from datetime import date, timedelta
from pathlib import Path

import numpy as np
from sqlalchemy import Column, Date, Integer, MetaData, String, Table, create_engine

RANDOM_SEED = 20240715
START_DATE = date(2024, 7, 1)
NUM_DAYS = 730
DATABASE_PATH = Path(__file__).resolve().parent / "inventory.db"

SURGICAL_INSTRUMENTS = "Surgical Instruments"
MEDICAL_SUPPLIES = "Medical Supplies"

PRODUCTS = [
    {"product_id": "SI-001", "product_name": "Surgical Scissors",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 7.0, "promo_uplift": 1.45},
    {"product_id": "SI-002", "product_name": "Mayo Scissors",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 5.0, "promo_uplift": 1.40},
    {"product_id": "SI-003", "product_name": "Metzenbaum Scissors",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 4.0, "promo_uplift": 1.35},
    {"product_id": "SI-004", "product_name": "Artery Forceps",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 9.5, "promo_uplift": 1.55},
    {"product_id": "SI-005", "product_name": "Hemostatic Forceps",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 6.0, "promo_uplift": 1.50},
    {"product_id": "SI-006", "product_name": "Tissue Forceps",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 5.5, "promo_uplift": 1.38},
    {"product_id": "SI-007", "product_name": "Dressing Forceps",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 6.5, "promo_uplift": 1.42},
    {"product_id": "SI-008", "product_name": "Needle Holders",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 4.5, "promo_uplift": 1.48},
    {"product_id": "SI-009", "product_name": "Surgical Retractors",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 3.0, "promo_uplift": 1.30},
    {"product_id": "SI-010", "product_name": "Scalpel Handles",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 8.0, "promo_uplift": 1.52},
    {"product_id": "SI-011", "product_name": "Surgical Probes",
     "category": SURGICAL_INSTRUMENTS, "base_demand": 2.5, "promo_uplift": 1.25},
    {"product_id": "MS-001", "product_name": "Surgical Gloves",
     "category": MEDICAL_SUPPLIES, "base_demand": 118.0, "promo_uplift": 1.60},
    {"product_id": "MS-002", "product_name": "Examination Gloves",
     "category": MEDICAL_SUPPLIES, "base_demand": 145.0, "promo_uplift": 1.65},
    {"product_id": "MS-003", "product_name": "Face Masks",
     "category": MEDICAL_SUPPLIES, "base_demand": 96.0, "promo_uplift": 1.70},
    {"product_id": "MS-004", "product_name": "Syringes",
     "category": MEDICAL_SUPPLIES, "base_demand": 110.0, "promo_uplift": 1.55},
    {"product_id": "MS-005", "product_name": "IV Cannulas",
     "category": MEDICAL_SUPPLIES, "base_demand": 62.0, "promo_uplift": 1.45},
    {"product_id": "MS-006", "product_name": "Gauze Packs",
     "category": MEDICAL_SUPPLIES, "base_demand": 74.0, "promo_uplift": 1.50},
    {"product_id": "MS-007", "product_name": "Surgical Drapes",
     "category": MEDICAL_SUPPLIES, "base_demand": 34.0, "promo_uplift": 1.40},
    {"product_id": "MS-008", "product_name": "Sterile Swabs",
     "category": MEDICAL_SUPPLIES, "base_demand": 56.0, "promo_uplift": 1.48},
    {"product_id": "MS-009", "product_name": "Adhesive Tape",
     "category": MEDICAL_SUPPLIES, "base_demand": 41.0, "promo_uplift": 1.35},
    {"product_id": "MS-010", "product_name": "Disposable Caps",
     "category": MEDICAL_SUPPLIES, "base_demand": 47.0, "promo_uplift": 1.42},
]

CATEGORY_PROFILES = {
    SURGICAL_INSTRUMENTS: {
        "weekday_factors": [1.18, 1.12, 1.08, 1.06, 1.00, 0.58, 0.30],
        "dispersion": 5.0,
        "annual_trend": 0.06,
    },
    MEDICAL_SUPPLIES: {
        "weekday_factors": [1.22, 1.14, 1.05, 1.04, 1.10, 0.72, 0.38],
        "dispersion": 8.0,
        "annual_trend": 0.13,
    },
}


def build_promo_calendar(rng, num_days):
    promo_flags = np.zeros(num_days, dtype=bool)
    for _ in range(int(rng.integers(9, 15))):
        start = int(rng.integers(0, num_days - 8))
        duration = int(rng.integers(3, 8))
        promo_flags[start:start + duration] = True
    return promo_flags


def build_spike_calendar(rng, num_days):
    multipliers = np.ones(num_days)
    for _ in range(int(rng.integers(3, 7))):
        start = int(rng.integers(0, num_days - 12))
        duration = int(rng.integers(4, 11))
        multipliers[start:start + duration] = float(rng.uniform(1.8, 2.6))
    return multipliers


def simulate_product(rng, product, dates):
    profile = CATEGORY_PROFILES[product["category"]]
    base_demand = product["base_demand"]
    promo_flags = build_promo_calendar(rng, len(dates))
    spike_multipliers = build_spike_calendar(rng, len(dates))

    stock_level = int(base_demand * 12)
    reorder_point = max(int(base_demand * 5), 3)
    order_quantity = max(int(base_demand * 14), 12)
    pending_arrival_day = None

    rows = []
    for day_index, current_date in enumerate(dates):
        if pending_arrival_day == day_index:
            stock_level += order_quantity
            pending_arrival_day = None

        weekday_factor = profile["weekday_factors"][current_date.weekday()]
        trend_factor = 1.0 + profile["annual_trend"] * day_index / 365.0
        promo_factor = product["promo_uplift"] if promo_flags[day_index] else 1.0
        expected_demand = (
            base_demand
            * weekday_factor
            * trend_factor
            * promo_factor
            * spike_multipliers[day_index]
        )
        dispersion = profile["dispersion"]
        latent_demand = int(rng.poisson(expected_demand * rng.gamma(dispersion, 1.0 / dispersion)))
        quantity_sold = min(latent_demand, stock_level)

        rows.append(
            {
                "date": current_date,
                "product_id": product["product_id"],
                "product_name": product["product_name"],
                "category": product["category"],
                "stock_level": stock_level,
                "promo_active": int(promo_flags[day_index]),
                "quantity_sold": quantity_sold,
            }
        )

        stock_level -= quantity_sold
        if stock_level <= reorder_point and pending_arrival_day is None:
            supply_delay = int(rng.integers(6, 10)) if rng.random() < 0.12 else int(rng.integers(2, 5))
            pending_arrival_day = day_index + supply_delay

    return rows


def build_sales_table(metadata):
    return Table(
        "sales_transactions",
        metadata,
        Column("transaction_id", Integer, primary_key=True),
        Column("date", Date, nullable=False, index=True),
        Column("product_id", String(10), nullable=False, index=True),
        Column("product_name", String(64), nullable=False),
        Column("category", String(32), nullable=False),
        Column("stock_level", Integer, nullable=False),
        Column("promo_active", Integer, nullable=False),
        Column("quantity_sold", Integer, nullable=False),
    )


def write_transactions(rows, database_path):
    database_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{database_path}")
    metadata = MetaData()
    sales_table = build_sales_table(metadata)
    metadata.drop_all(engine)
    metadata.create_all(engine)
    with engine.begin() as connection:
        for start in range(0, len(rows), 1000):
            connection.execute(sales_table.insert(), rows[start:start + 1000])
    engine.dispose()


def generate_transactions(seed=RANDOM_SEED, start_date=START_DATE, num_days=NUM_DAYS):
    rng = np.random.default_rng(seed)
    dates = [start_date + timedelta(days=offset) for offset in range(num_days)]
    rows = []
    for product in PRODUCTS:
        rows.extend(simulate_product(rng, product, dates))
    rows.sort(key=lambda row: (row["date"], row["product_id"]))
    for transaction_id, row in enumerate(rows, start=1):
        row["transaction_id"] = transaction_id
    return rows


def main():
    rows = generate_transactions()
    write_transactions(rows, DATABASE_PATH)
    zero_stock_days = sum(1 for row in rows if row["stock_level"] == 0)
    print(f"generated {len(rows)} sales rows for {len(PRODUCTS)} products")
    print(f"date range: {rows[0]['date']} to {rows[-1]['date']}")
    print(f"zero-stock days: {zero_stock_days}")
    print(f"database written to {DATABASE_PATH}")


if __name__ == "__main__":
    main()
