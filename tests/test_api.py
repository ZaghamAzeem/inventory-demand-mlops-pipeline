import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from joblib import dump
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.app import app
from src.features import FEATURE_COLUMNS, TARGET_COLUMN, build_feature_frame, build_preprocessor
from tests.test_features import build_sample_transactions

HISTORY_DAYS = 45
LAST_HISTORY_DATE = pd.Timestamp("2026-06-30")


@pytest.fixture(scope="session")
def model_artifact_path(tmp_path_factory):
    features = build_feature_frame(build_sample_transactions(num_days=240))
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=25, random_state=0)),
        ]
    )
    pipeline.fit(features[FEATURE_COLUMNS], features[TARGET_COLUMN])

    model_path = tmp_path_factory.mktemp("models") / "model.pkl"
    dump(pipeline, model_path)
    return model_path


@pytest.fixture(scope="session")
def client(model_artifact_path):
    os.environ["MODEL_PATH"] = str(model_artifact_path)
    with TestClient(app) as test_client:
        yield test_client
    os.environ.pop("MODEL_PATH", None)


def build_history(num_days=HISTORY_DAYS):
    dates = pd.date_range(end=LAST_HISTORY_DATE, periods=num_days, freq="D")
    return [
        {"date": current_date.date().isoformat(), "quantity_sold": float(6 + index % 5)}
        for index, current_date in enumerate(dates)
    ]


def build_request(**overrides):
    request = {
        "product_id": "SI-001",
        "category": "Surgical Instruments",
        "stock_level": 50,
        "promo_active": False,
        "history": build_history(),
    }
    request.update(overrides)
    return request


def test_health_endpoint_reports_a_loaded_model(client):
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["model_loaded"] is True
    assert payload["model_version"] == "1.0.0"


def test_predict_returns_a_seven_day_forecast(client):
    response = client.post("/predict", json=build_request())

    assert response.status_code == 200
    payload = response.json()
    assert payload["product_id"] == "SI-001"
    assert len(payload["forecast"]) == 7

    forecast_dates = [pd.Timestamp(entry["date"]) for entry in payload["forecast"]]
    assert forecast_dates[0] == LAST_HISTORY_DATE + pd.Timedelta(days=1)
    assert forecast_dates == sorted(forecast_dates)
    assert all(
        later - earlier == pd.Timedelta(days=1)
        for earlier, later in zip(forecast_dates, forecast_dates[1:])
    )

    for entry in payload["forecast"]:
        assert isinstance(entry["predicted_demand"], (int, float))
        assert entry["predicted_demand"] >= 0


def test_batch_predict_returns_one_forecast_per_item(client):
    payload = {
        "items": [
            build_request(),
            build_request(
                product_id="MS-001",
                category="Medical Supplies",
                stock_level=400,
                promo_active=True,
            ),
        ]
    }

    response = client.post("/batch-predict", json=payload)

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert [prediction["product_id"] for prediction in predictions] == ["SI-001", "MS-001"]
    for prediction in predictions:
        assert len(prediction["forecast"]) == 7
        assert all(entry["predicted_demand"] >= 0 for entry in prediction["forecast"])


def test_predict_rejects_a_request_without_stock_level(client):
    request = build_request()
    del request["stock_level"]

    assert client.post("/predict", json=request).status_code == 422


def test_predict_rejects_an_invalid_product_id(client):
    assert client.post("/predict", json=build_request(product_id="XX-1")).status_code == 422


def test_predict_rejects_an_unknown_category(client):
    assert client.post("/predict", json=build_request(category="Dental Supplies")).status_code == 422


def test_predict_rejects_a_negative_stock_level(client):
    assert client.post("/predict", json=build_request(stock_level=-5)).status_code == 422


def test_predict_rejects_a_non_boolean_promotion_flag(client):
    assert client.post("/predict", json=build_request(promo_active="sometimes")).status_code == 422


def test_predict_rejects_insufficient_history(client):
    assert client.post("/predict", json=build_request(history=build_history(num_days=12))).status_code == 422


def test_predict_rejects_history_with_missing_days(client):
    history = build_history()
    del history[20]

    assert client.post("/predict", json=build_request(history=history)).status_code == 422


def test_batch_predict_rejects_an_empty_item_list(client):
    assert client.post("/batch-predict", json={"items": []}).status_code == 422
