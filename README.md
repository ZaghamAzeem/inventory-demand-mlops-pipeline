# Inventory Demand MLOps Pipeline

**A production-oriented machine learning pipeline for seven-day demand forecasting of surgical instruments and medical supplies.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-python%3A3.11--slim-2496ED?logo=docker&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.19-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-3.59-13ADC7?logo=dvc&logoColor=white)

End-to-end demand forecasting for **Sadat Surgical and Medical Supplies**, a simulated distributor of surgical
instruments and medical consumables. The project covers the full lifecycle: synthetic business data, a SQLite
warehouse, leakage-free time-series feature engineering, a reproducible DVC pipeline, chronological model training
with MLflow tracking, model selection, a FastAPI inference service, a Docker image, and a GitHub Actions workflow.

---

## Business Problem

Sadat Surgical and Medical Supplies has to keep enough stock of frequently requested instruments and consumables
without tying up working capital in slow-moving inventory.

Too little inventory causes:

- stockouts of fast-moving items
- delayed order fulfilment
- missed sales
- expensive emergency purchasing

Too much inventory causes:

- unnecessary working capital locked in stock
- storage and handling costs
- poor inventory turnover
- write-offs on slow-moving items

A short-horizon demand forecast gives purchasing staff a data-driven basis for reorder decisions instead of manual
estimation from last week's sales.

**Scope:** this is an inventory and demand forecasting system built on synthetic business data. It does not process
patient data, and it makes no clinical, diagnostic, or treatment recommendations. The business, the products, and
every record in the database are fictional.

---

## Architecture

```text
Synthetic Sales Data
        |
        v
   SQLite Database
        |
        v
 Feature Engineering
        |
        v
       DVC
        |
        v
Temporal Train/Validation/Test Split
        |
        +----------------------+
        |                      |
        v                      v
 Random Forest        Gradient Boosting
        |                      |
        +----------+-----------+
                   |
                   v
                MLflow
                   |
                   v
             Best Model
                   |
                   v
               FastAPI
                   |
                   v
                Docker
                   |
                   v
                Client
```

---

## Repository Structure

```text
inventory-demand-mlops-pipeline/
├── .github/
│   └── workflows/
│       └── pipeline.yml        CI: tests, docker build, health smoke test
├── data/
│   └── make_dataset.py         synthetic sales generator -> data/inventory.db
├── src/
│   ├── database.py             SQLAlchemy access to sales_transactions
│   ├── features.py             time-series feature engineering (module + CLI stage)
│   ├── train.py                chronological training, MLflow tracking, model selection
│   ├── predict.py              recursive seven-day forecasting
│   └── app.py                  FastAPI service
├── tests/
│   ├── test_features.py        feature engineering and database tests
│   └── test_api.py             API contract and validation tests
├── Dockerfile
├── dvc.yaml
├── requirements.txt
└── README.md
```

---

## Data Pipeline

### Synthetic data generation

`data/make_dataset.py` simulates two years of daily, product-level sales (2024-07-01 to 2026-06-30) for 21 products
across two categories, producing **15,330 rows** in the `sales_transactions` table of `data/inventory.db`. The
generator is seeded, so the dataset is reproducible.

Demand for each product-day is built from:

| Component | Behaviour |
| --- | --- |
| Product baseline | Each product has its own average daily demand, from 2.5 units/day for surgical probes to 145 units/day for examination gloves |
| Category effects | Supplies move in higher volume and with higher dispersion than instruments |
| Weekly seasonality | Weekday demand is highest early in the week and drops sharply at the weekend |
| Long-term trend | A modest upward trend over the two years (6% per year for instruments, 13% for supplies) |
| Promotions | Multi-day promotional windows, active on ~7% of product-days, lifting demand by 25-70% |
| Demand spikes | Occasional multi-day surges of 1.8x-2.6x |
| Random variation | Gamma-Poisson (overdispersed count) noise rather than plain Gaussian noise |

### Inventory dynamics and censored demand

Stock is simulated with a reorder point, a fixed order quantity, and a variable supplier lead time that is
occasionally long. Recorded sales are capped by available stock:

```text
quantity_sold = min(latent_demand, stock_level)
```

In the generated dataset around 2% of product-days end at zero stock and about 4% of rows are stock-constrained.
This mirrors reality: **historical sales are censored demand**, so a model trained on sales learns what was sold,
not what customers would have bought. The limitation is deliberate and is called out again in
[Limitations](#limitations).

### Database schema

`sales_transactions`:

| Column | Type | Description |
| --- | --- | --- |
| transaction_id | INTEGER | Primary key |
| date | DATE | Sales date |
| product_id | TEXT | Fictional product code, e.g. `SI-001` |
| product_name | TEXT | Product description |
| category | TEXT | `Surgical Instruments` or `Medical Supplies` |
| stock_level | INTEGER | Units available at the start of the day |
| promo_active | INTEGER | 1 when the product was on promotion |
| quantity_sold | INTEGER | Units sold, capped by `stock_level` |

### Product catalogue

| Surgical Instruments | | Medical Supplies | |
| --- | --- | --- | --- |
| SI-001 | Surgical Scissors | MS-001 | Surgical Gloves |
| SI-002 | Mayo Scissors | MS-002 | Examination Gloves |
| SI-003 | Metzenbaum Scissors | MS-003 | Face Masks |
| SI-004 | Artery Forceps | MS-004 | Syringes |
| SI-005 | Hemostatic Forceps | MS-005 | IV Cannulas |
| SI-006 | Tissue Forceps | MS-006 | Gauze Packs |
| SI-007 | Dressing Forceps | MS-007 | Surgical Drapes |
| SI-008 | Needle Holders | MS-008 | Sterile Swabs |
| SI-009 | Surgical Retractors | MS-009 | Adhesive Tape |
| SI-010 | Scalpel Handles | MS-010 | Disposable Caps |
| SI-011 | Surgical Probes | | |

### Extraction and feature engineering

`src/database.py` builds the SQLite URL from a `pathlib` project-relative path, creates a SQLAlchemy engine, fails
with a clear error when the database has not been generated yet, and returns the transactions as a Pandas DataFrame
sorted by product and date.

`src/features.py` turns those transactions into a modelling table. Every time-series feature is computed **per
product** after sorting by `product_id, date`, so no lag or rolling window ever crosses a product boundary.

---

## Features

| Feature | Purpose |
| --- | --- |
| sales_lag_7 | Previous-week demand |
| sales_lag_14 | Two-week historical demand |
| sales_lag_30 | Monthly historical demand |
| rolling_mean_7 | Short-term demand trend |
| rolling_std_7 | Short-term demand variability |
| rolling_mean_14 | Medium-term demand trend |
| rolling_std_14 | Medium-term variability |
| day_of_week | Weekly seasonality |
| month | Monthly seasonality |
| is_weekend | Weekend demand effect |
| promo_active | Promotion effect |
| stock_level | Inventory availability |
| category | Category-level demand profile (one-hot encoded) |

### Leakage prevention

Temporal leakage is the easiest way to build a forecasting model that looks excellent and is useless in production.
Four rules are enforced:

1. **Only backward-looking shifts.** Lags use `groupby("product_id").shift(lag)` with positive lags. There is no
   `shift(-1)` anywhere in the codebase.
2. **Rolling windows exclude the current day.** Each rolling statistic is computed on `shift(1)` of the sales series,
   so `rolling_mean_7` on day *t* summarises days *t-7* to *t-1* and never sees the day being predicted.
3. **No shuffling, no random splits.** Train, validation, and test sets are cut on calendar date boundaries, so every
   validation and test observation is strictly later than every training observation.
4. **Preprocessing is fitted inside the pipeline.** The one-hot encoder is a step of the scikit-learn `Pipeline`, so
   it is fitted on training data only and applied identically at inference time.

### Missing values

Lag and rolling features are undefined during each product's warm-up window. Rather than imputing values that were
never observed, the first 30 days of every product's history are dropped, which is the honest time-series
equivalent of "not enough history yet". Nothing else is imputed, and `tests/test_features.py` asserts that the
resulting feature table contains no missing values in any model feature. Feature engineering reduces 15,330 raw
rows to **14,700 modelling rows**.

### Temporal split

| Split | Rows | Date range |
| --- | ---: | --- |
| Train | 10,269 | 2024-07-31 to 2025-12-01 |
| Validation | 2,226 | 2025-12-02 to 2026-03-17 |
| Test | 2,205 | 2026-03-18 to 2026-06-30 |

---

## Model Performance

Three candidates are evaluated: a previous-week baseline (`sales_lag_7`), a Random Forest, and a Gradient Boosting
regressor. Both learners run inside a `Pipeline` with the shared `ColumnTransformer` preprocessor. Model selection
uses validation MAE; the test set is scored once, after selection.

**Validation set (2025-12-02 to 2026-03-17)**

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Previous Week Baseline | 22.753 | 44.490 | 0.517 |
| Random Forest | 16.328 | 31.009 | 0.765 |
| **Gradient Boosting (selected)** | **16.145** | 31.083 | 0.764 |

**Test set (2026-03-18 to 2026-06-30)**

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Previous Week Baseline | 24.448 | 49.702 | 0.473 |
| Random Forest | 16.851 | 33.839 | 0.756 |
| **Gradient Boosting (selected)** | 17.147 | 34.490 | 0.746 |

Gradient Boosting was selected because it had the lowest validation MAE, and `models/model.pkl` therefore contains
the Gradient Boosting pipeline. On the held-out test set Random Forest is marginally better, which is worth stating
plainly: the two learners are within noise of each other, and the honest conclusion is that both beat the
previous-week baseline by roughly 30% MAE while the choice between them is close to a coin flip.

Errors are reported in units and pooled across products whose daily volumes differ by two orders of magnitude, so
the absolute values are dominated by the high-volume supplies. Per-product or percentage errors would be the next
step for an operational rollout.

Top features of the selected model, taken from the logged feature importances:

| Feature | Importance |
| --- | ---: |
| rolling_mean_14 | 0.501 |
| rolling_mean_7 | 0.140 |
| stock_level | 0.081 |
| day_of_week | 0.057 |
| sales_lag_14 | 0.057 |

Reproduce these numbers with `python src/train.py`; the run prints both tables and logs them to MLflow.

---

## MLOps Components

### DVC

`dvc.yaml` declares the three pipeline stages (`data_generation`, `feature_engineering`, `training`) with their real
commands, dependencies, and outputs. DVC tracks which stage inputs changed and re-runs only what is stale, so the
path from raw generation to `models/model.pkl` is reproducible instead of tribal knowledge.

### MLflow

`src/train.py` logs every candidate to the local `sadat-surgical-demand-forecasting` experiment: model type and
hyperparameters, split sizes, validation and test MAE/RMSE/R², a `metrics.json` artifact, the serialized scikit-learn
pipeline, and the feature importance table for tree models. Tracking is file-based in `mlruns/`; no server or cloud
account is required.

### Git

Source, pipeline definitions, tests, and infrastructure files are version controlled. Generated artifacts
(`inventory.db`, `features.csv`, `model.pkl`, `mlruns/`) are ignored, because they are reproducible outputs rather
than source.

### GitHub Actions

`.github/workflows/pipeline.yml` runs on every push and pull request: install dependencies on Python 3.11, generate
the database, engineer features, run the test suite, build the Docker image, start the container, smoke-test
`GET /health`, and stop the container. The job fails if tests fail. No secrets and no paid services are involved.

### Docker

The image installs the pinned dependencies, runs the data, feature, and training stages at build time so the
container ships with a trained model, and serves the API with uvicorn.

---

## API

The service is defined in `src/app.py`. Interactive documentation is served at `/docs` once the API is running.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Service and model-loading status |
| POST | `/predict` | Seven-day forecast for one product |
| POST | `/batch-predict` | Seven-day forecast for several products |

### Request schema

`InventoryInput` fields:

| Field | Type | Validation |
| --- | --- | --- |
| product_id | string | Must match `^(SI\|MS)-\d{3}$` |
| category | string | `Surgical Instruments` or `Medical Supplies` |
| stock_level | integer | `>= 0` |
| promo_active | boolean | true or false |
| history | array | At least 30 consecutive daily `{date, quantity_sold}` observations, no gaps or duplicates |

Invalid payloads are rejected with `422`. The forecast is generated recursively: the model predicts day 1, the
prediction is appended to the history, features are recomputed, and the process repeats through day 7. Predictions
are clipped at zero and rounded to one decimal.

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

`status` is `degraded` and `model_loaded` is `false` when the model artifact could not be loaded; prediction
endpoints then return `503`.

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "product_id": "SI-001",
    "category": "Surgical Instruments",
    "stock_level": 50,
    "promo_active": false,
    "history": [
      {"date": "2026-05-17", "quantity_sold": 9},
      {"date": "2026-05-18", "quantity_sold": 11},
      {"date": "2026-05-19", "quantity_sold": 8}
    ]
  }'
```

The `history` array above is abbreviated for readability; a valid request carries at least 30 consecutive daily
observations ending on the last observed day.

```json
{
  "product_id": "SI-001",
  "forecast": [
    {"date": "2026-07-01", "predicted_demand": 8.3},
    {"date": "2026-07-02", "predicted_demand": 7.9},
    {"date": "2026-07-03", "predicted_demand": 7.5},
    {"date": "2026-07-04", "predicted_demand": 4.5},
    {"date": "2026-07-05", "predicted_demand": 1.9},
    {"date": "2026-07-06", "predicted_demand": 9.2},
    {"date": "2026-07-07", "predicted_demand": 8.8}
  ]
}
```

The weekend dip on 4-5 July is the weekly seasonality the model learned from the sales history.

### `POST /batch-predict`

```bash
curl -X POST http://localhost:8000/batch-predict \
  -H "Content-Type: application/json" \
  -d '{"items": [{"product_id": "SI-001", "category": "Surgical Instruments", "stock_level": 50, "promo_active": false, "history": [...]}]}'
```

```json
{
  "predictions": [
    {
      "product_id": "SI-001",
      "forecast": [{"date": "2026-07-01", "predicted_demand": 8.3}]
    }
  ]
}
```

Each item is validated and forecast independently; up to 50 products can be sent in one request, and every
prediction contains all seven days.

---

## Local Setup

```bash
git clone https://github.com/ZaghamAzeem/AI-Agents.git
cd AI-Agents/inventory-demand-mlops-pipeline
python -m venv .venv
```

Activate the environment:

```bash
source .venv/bin/activate
```

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline:

```bash
python data/make_dataset.py
```

```bash
python src/features.py
```

```bash
python src/train.py
```

Run the tests:

```bash
pytest
```

Start the API:

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000
```

The service is then available at `http://localhost:8000`, with Swagger UI at `http://localhost:8000/docs` and the
health check at `http://localhost:8000/health`.

---

## Docker

```bash
docker build -t sadat-surgical-demand .
```

```bash
docker run --rm -p 8000:8000 sadat-surgical-demand
```

```bash
curl http://localhost:8000/health
```

The build runs data generation, feature engineering, and training inside the image, so the container starts with a
trained model and `/health` reports `"model_loaded": true`.

---

## DVC

The repository ships the pipeline definition; initialise DVC once in your clone and then reproduce:

```bash
dvc init
```

```bash
dvc repro
```

| Stage | Command | Depends on | Produces |
| --- | --- | --- | --- |
| data_generation | `python data/make_dataset.py` | `data/make_dataset.py` | `data/inventory.db` |
| feature_engineering | `python src/features.py` | `src/database.py`, `src/features.py`, `data/inventory.db` | `data/features.csv` |
| training | `python src/train.py` | `src/features.py`, `src/train.py`, `data/features.csv` | `models/model.pkl` |

No DVC remote is configured: versioning is local, and pushing artifacts to shared storage would be the next step.

---

## MLflow

Training writes to the local file-based store in `mlruns/`. Launch the UI from the project root:

```bash
mlflow ui --backend-store-uri mlruns
```

Open `http://localhost:5000` and select the `sadat-surgical-demand-forecasting` experiment to compare the baseline,
Random Forest, and Gradient Boosting runs, their parameters, metrics, and logged artifacts. Everything runs locally;
no MLflow server or cloud account is needed.

---

## Testing

```bash
pytest
```

`tests/test_features.py` covers database loading, sorting, per-product lag behaviour, rolling windows that exclude
the current day, calendar features, categorical encoding including unseen categories, the warm-up drop, and the
absence of missing model features. `tests/test_api.py` trains a small deterministic model into a temporary path,
points the service at it, and exercises the health, prediction, and batch endpoints along with the validation
failures. The suite needs no database server and no pre-trained artifact.

---

## Limitations

- The dataset is synthetic. Patterns were designed to be realistic, but no real sales, customer, or supplier data is
  involved, and none of the accuracy figures transfer to a real business without retraining.
- Historical sales underestimate demand during stockouts. The model is trained on censored sales, so forecasts for
  chronically understocked products are biased low. Correcting this needs censored-demand modelling or lost-sales
  capture at the point of sale.
- No external drivers are modelled: public holidays, tender cycles, supplier lead times, competitor pricing, and
  seasonality of surgical schedules are all absent.
- No purchasing system is integrated. The service returns forecasts, not purchase orders, and there is no
  reorder-point or safety-stock optimisation on top of it.
- No patient or clinical data is used anywhere in the project, and the service makes no clinical recommendations.
- The forecast holds `stock_level` and `promo_active` constant across the seven-day horizon, since future values of
  both are inputs the planner controls rather than known facts.
- Production deployment would additionally require authentication and rate limiting, secrets management, request and
  prediction logging, drift monitoring, alerting, and a model registry with a promotion process.

---

## Future Improvements

- XGBoost and LightGBM comparison against the current learners
- Probabilistic forecasting with prediction intervals for safety-stock decisions
- Holiday calendars and supplier lead-time features
- Reorder-point and safety-stock optimisation on top of the forecast
- Per-product and percentage error reporting instead of pooled unit errors
- Data drift and model drift detection with automated retraining triggers
- Prometheus and Grafana monitoring of service and prediction quality
- Cloud deployment with a hosted MLflow tracking server and model registry
- Role-based authentication for the API
