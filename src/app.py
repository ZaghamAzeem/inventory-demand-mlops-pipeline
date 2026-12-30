import datetime
import sys
from contextlib import asynccontextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.predict import (
    FORECAST_HORIZON_DAYS,
    MINIMUM_HISTORY_DAYS,
    PRODUCT_ID_PATTERN,
    ProductCategory,
    forecast_batch_demand,
    forecast_product_demand,
    load_model,
)

MODEL_VERSION = "1.0.0"
MAX_BATCH_ITEMS = 50

model_state = {"model": None}


@asynccontextmanager
async def lifespan(app):
    try:
        model_state["model"] = load_model()
    except FileNotFoundError:
        model_state["model"] = None
    yield
    model_state["model"] = None


app = FastAPI(
    title="Sadat Surgical and Medical Supplies Demand Forecasting API",
    description=(
        f"{FORECAST_HORIZON_DAYS}-day inventory demand forecasting for surgical instruments "
        "and medical supplies."
    ),
    version=MODEL_VERSION,
    lifespan=lifespan,
)


class SalesHistoryPoint(BaseModel):
    date: datetime.date
    quantity_sold: float = Field(ge=0)


class InventoryInput(BaseModel):
    product_id: str = Field(pattern=PRODUCT_ID_PATTERN)
    category: ProductCategory
    stock_level: int = Field(ge=0)
    promo_active: bool
    history: list[SalesHistoryPoint] = Field(min_length=MINIMUM_HISTORY_DAYS)


class BatchInventoryInput(BaseModel):
    items: list[InventoryInput] = Field(min_length=1, max_length=MAX_BATCH_ITEMS)


class ForecastPoint(BaseModel):
    date: datetime.date
    predicted_demand: float


class PredictionOutput(BaseModel):
    product_id: str
    forecast: list[ForecastPoint]


class BatchPredictionOutput(BaseModel):
    predictions: list[PredictionOutput]


class HealthOutput(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    model_version: str


def get_loaded_model():
    model = model_state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="model artifact is not loaded")
    return model


@app.get("/health", response_model=HealthOutput)
def health():
    model_loaded = model_state["model"] is not None
    return HealthOutput(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_version=MODEL_VERSION,
    )


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: InventoryInput):
    model = get_loaded_model()
    try:
        return forecast_product_demand(model, payload.model_dump(mode="json"))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))


@app.post("/batch-predict", response_model=BatchPredictionOutput)
def batch_predict(payload: BatchInventoryInput):
    model = get_loaded_model()
    requests = [item.model_dump(mode="json") for item in payload.items]
    try:
        predictions = forecast_batch_demand(model, requests)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    return BatchPredictionOutput(predictions=predictions)
