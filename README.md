# UTS 36120 Advanced Machine Learning Applications (Spring 2026)
# Assessment Task 3: Cryptocurrency Financial Intelligence Platform
## Student A: Asset Performance Analytics Microservice (FastAPI)

[![FastAPI Service CI](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api/actions/workflows/ci.yml/badge.svg)](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12.13-blue.svg)](https://www.python.org/downloads/release/python-31213/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.139.0-009688.svg)](https://fastapi.tiangolo.com/)
[![Render](https://img.shields.io/badge/Render-Deployed-46E3B7.svg)](https://three6120-26sp-at3-group06-studenta.onrender.com)
[![Docker](https://img.shields.io/badge/Docker-Verified-2496ED.svg)](https://hub.docker.com/)

---

> [!TIP]
> ### 🚀 Live Production API Quick Links (Render)
> - **Live Base URL:** [https://three6120-26sp-at3-group06-studenta.onrender.com](https://three6120-26sp-at3-group06-studenta.onrender.com)
> - **Interactive Swagger UI (API Docs):** [https://three6120-26sp-at3-group06-studenta.onrender.com/docs](https://three6120-26sp-at3-group06-studenta.onrender.com/docs)
> - **Live Health Check Probe:** [https://three6120-26sp-at3-group06-studenta.onrender.com/health](https://three6120-26sp-at3-group06-studenta.onrender.com/health)
> - **Model Architecture & Evaluation Metadata:** [https://three6120-26sp-at3-group06-studenta.onrender.com/model-metadata](https://three6120-26sp-at3-group06-studenta.onrender.com/model-metadata)
> 
> *Note: Render's free-tier containers automatically spin down after inactivity. Initial wake-up takes ~30–45 seconds; subsequent warm requests respond within 200–400 ms.*

---

## 👤 Student A Profile & Service Details
- **Student Name:** Aryan Goel
- **Student ID:** 26040826
- **Group Number:** Group 06 (UTS 36120 Advanced Machine Learning Applications, Spring 2026)
- **Assigned Role:** Student A – Asset Performance Analytics
- **Target Variable:** Asset Performance Index (API)
- **Model Type:** Numerical Regression (Continuous Score: 0.0 – 100.0)
- **Algorithm:** XGBoost Regressor (`xgboost==3.3.0`, 150 trees, max depth 2)
- **Forecast Horizon:** +7 Days Ahead ($t+7$)
- **Runtime Environment:** Python 3.12.13
- **Deployment Platform:** Render Cloud Native Web Service
- **Interactive Documentation:** [Swagger UI](https://three6120-26sp-at3-group06-studenta.onrender.com/docs) | [ReDoc](https://three6120-26sp-at3-group06-studenta.onrender.com/redoc)

---

## 📐 Mathematical Formulation & Architecture

### 1. Owned Features (Exposed via `POST /features`)
Calculated using backward-looking historical OHLCV candles up to timestamp $t$:
- **Daily Return:**
  - Formula: `DailyReturn = (Close_t - Close_{t-1}) / Close_{t-1}`
- **5-Day Cumulative Return:**
  - Formula: `Return5 = (Close_t - Close_{t-5}) / Close_{t-5}`
- **20-Day Cumulative Return:**
  - Formula: `Return20 = (Close_t - Close_{t-20}) / Close_{t-20}`
- **20-Day Price Momentum Indicator:**
  - Formula: `Momentum = Close_t - Close_{t-20}`

### 2. Cross-Service Dependency Architecture
Student A's production model consumes 4 specific features:
1. `Return20`: Owned and computed directly by **Student A** (`(Close_t - Close_{t-20}) / Close_{t-20}`)
2. `TrendStrength`: Owned by **Student B** (`(SMA_5 / SMA_20) - 1.0`)
3. `RelativeVolume`: Owned by **Student D** (`Volume_t / SMA_20(Volume)`)
4. `Volatility20`: Owned by **Student C** (20-day rolling standard deviation of `DailyReturn`)

### 3. Target Formulation (Asset Performance Index at $t+7$)
The composite Asset Performance Index (API) is scaled from 0 to 100:
- `API = 100 * (0.40 * RS + 0.30 * TS + 0.20 * RV + 0.10 * PS)`
  - **Return Strength (RS):** `MIN(MAX((Return20 + 0.20) / 0.40, 0), 1)`
  - **Trend Strength Score (TS):** `MIN(MAX((TrendStrength + 0.10) / 0.20, 0), 1)`
  - **Relative Volume Score (RV):** `MIN(MAX(RelativeVolume, 0), 2) / 2`
  - **Price Stability Score (PS):** `1.0 - Volatility20`
  - **Forecasting Target:** `target_api_t7 = API shifted 7 days into the future (t+7)`

---

## 🌐 API Overview & Endpoints Specification

### Required API Endpoints Matrix:

| Method | Endpoint | Description | Status Code |
| :--- | :--- | :--- | :---: |
| `GET` | `/` | API self-documentation, project overview, supported tokens & directory | `200 OK` |
| `GET` | `/health` | Liveness and model availability probe (`{"status": "healthy"}`) | `200 OK` |
| `POST` | `/features` | Returns Student A owned features (`DailyReturn`, `Return5`, `Return20`, `Momentum`) | `200 OK` / `400 Bad Request` |
| `POST` | `/predict` | Generates 7-day Asset Performance Index forecast for the specified cryptocurrency | `200 OK` / `400 Bad Request` |
| `GET` | `/model-metadata` | Exposes model architecture, hyperparameter specs, CV scores, and feature importances | `200 OK` |

---

### Request & Response Contracts

#### 1. Root Self-Documentation (`GET /`)
```json
{
  "project": "Asset Performance Index API",
  "description": "Predicts the Asset Performance Index (API) of cryptocurrencies 7 days into the future.",
  "algorithm": "XGBoost Regressor",
  "version": "1.0.0",
  "student": "Student A",
  "student_name": "Aryan Goel",
  "student_id": "26040826",
  "role": "Asset Performance Analytics",
  "github": "https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api",
  "supported_tokens": ["BTC", "ETH", "XRP", "SOL", "DOGE", "XMR", "XLM", "TRX"],
  "endpoints": ["/", "/health", "/features", "/predict", "/model-metadata"]
}
```

#### 2. Health Endpoint (`GET /health`)
```json
{
  "status": "healthy",
  "timestamp": "2026-10-18T01:40:37.957997+00:00",
  "model_loaded": true
}
```

#### 3. Features Endpoint (`POST /features`)
**Request:**
```json
{
  "token": "BTC"
}
```
**Response (HTTP 200):**
```json
{
  "token": "BTC",
  "date": "2026-09-28",
  "features": {
    "DailyReturn": -0.011554,
    "Return5": -0.010856,
    "Return20": 0.063976,
    "Momentum": 5018.9
  },
  "owner": "Student A"
}
```

#### 4. Prediction Endpoint (`POST /predict`)
**Request:**
```json
{
  "token": "BTC",
  "forecast_horizon": 7
}
```
**Response (HTTP 200):**
```json
{
  "prediction": 59.28,
  "forecast_horizon": 7,
  "prediction_date": "2026-09-28",
  "model_used": "XGBoost Regressor",
  "token": "BTC",
  "feature_sources": {
    "Return20": "owned_student_a",
    "TrendStrength": "fallback_local_calculation",
    "Volatility20": "fallback_local_calculation",
    "RelativeVolume": "fallback_local_calculation"
  }
}
```

#### 5. Model Metadata Endpoint (`GET /model-metadata`)
```json
{
  "project": "Asset Performance Index API",
  "description": "Predicts the Asset Performance Index (API) of cryptocurrencies 7 days into the future.",
  "student": "Student A",
  "student_name": "Aryan Goel",
  "student_id": "26040826",
  "role": "Asset Performance Analytics",
  "target": "Asset Performance Index",
  "target_type": "Regression",
  "algorithm": "XGBoost Regressor",
  "forecast_horizon": 7,
  "features": ["Return20", "TrendStrength", "RelativeVolume", "Volatility20"],
  "feature_importance": {
    "TrendStrength": 0.4574,
    "Return20": 0.3665,
    "RelativeVolume": 0.0969,
    "Volatility20": 0.0792
  },
  "best_hyperparameters": {
    "n_estimators": 150,
    "max_depth": 2,
    "learning_rate": 0.01887,
    "subsample": 0.6,
    "colsample_bytree": 0.9,
    "min_child_weight": 4,
    "reg_alpha": 0.9627,
    "reg_lambda": 0.0312
  },
  "evaluation_metrics": {
    "test_metrics": {
      "Naive Persistence (CurrentAPI)": {"RMSE": 16.4343, "MAE": 11.7507, "R2": 0.0265},
      "Structural Carry-Forward (CarryAPI)": {"RMSE": 14.9251, "MAE": 10.4458, "R2": 0.1971},
      "Ridge Regression (L2)": {"RMSE": 15.3681, "MAE": 11.1993, "R2": 0.1487},
      "Default XGBoost": {"RMSE": 16.9939, "MAE": 12.4558, "R2": -0.0409},
      "Optuna-Tuned XGBoost (Production)": {"RMSE": 14.6402, "MAE": 10.4688, "R2": 0.2274}
    }
  }
}
```

---

### Contract-Compliant Error Handling
Every error is a JSON body with a **top-level** `error` key (no FastAPI `detail` nesting), including 404 and 405.

| Situation | HTTP | Body |
| :--- | :---: | :--- |
| Unsupported token | 400 | `{"error": "Unsupported cryptocurrency", "supported_tokens": ["BTC", "ETH", ...]}` |
| Horizon other than 7 | 400 | `{"error": "forecast_horizon must be 7. Received 30.", "supported_forecast_horizons": [7]}` |
| Malformed body (missing/typed-wrong field, invalid JSON) | 422 | `{"error": "Request validation error", "details": [{"field": "token", "message": "Field required"}]}` |
| Unknown route / wrong method | 404 / 405 | `{"error": "Not Found"}` / `{"error": "Method Not Allowed"}` |
| Kraken unreachable and no cache | 503 | `{"error": "Market data feed unavailable"}` |
| Model artefact missing or inconsistent | 503 | `{"error": "Model unavailable"}` |
| Unexpected bug | 500 | `{"error": "Internal server error"}` (details are logged, never returned to the client) |

Input handling: the token is trimmed and upper-cased (`" btc "` works), `forecast_horizon` defaults to 7, and `horizon` is accepted as an alias.

---

## 🛡️ Resilience & Outage Tolerance
- **Peer fallback.** Students B, C and D are called **concurrently** with a short timeout (`PEER_API_TIMEOUT`, default 4 s), so the worst-case wait is one timeout rather than three. A peer that is asleep, slow, returns a non-200 status, malformed JSON, `null`, `NaN`, or an implausible value (for example a negative volatility) is treated as unavailable and the feature is computed locally from Kraken candles. XGBoost's native missing-value routing covers anything still missing.
- **Provenance.** `feature_sources` states, per input, whether it came from `owned_student_a`, a `peer_student_*_api`, or `fallback_local_calculation`.
- **Market-data cache hierarchy.** (1) in-memory cache with a 15-minute time-to-live, (2) CSV cache on disk while its latest closed candle is at most one day behind, (3) a stale CSV if Kraken is down. Kraken calls have a 10 s timeout and one retry; the CSV is written atomically so a concurrent reader never sees a partial file. The in-progress daily candle is always dropped so live inference matches training.
- **Readiness.** The model is loaded and validated at start-up (feature count and order must match the service contract and `metadata.json`). `/health` returns **503 `degraded`** if it cannot be loaded, so Render never routes traffic to a broken instance.
- **Safe errors and CORS.** Internal exception text is never returned to clients. CORS allows `GET`/`POST` without credentials (origins configurable).

---

## 📊 Empirical Benchmarks (Multi-Token Hold-Out Test Set: 832 Samples)

| Model Architecture | Test RMSE | Test MAE | Test $R^2$ | Outcome vs. Baseline |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline (CurrentAPI)** | **16.4343** | **11.7507** | **0.0265** | Minimum persistence benchmark |
| **Structural Carry-Forward (CarryAPI)** | **14.9251** | **10.4458** | **0.1971** | Structural baseline, no learning (65% window overlap) |
| **Ridge Regression ($L_2$)** | **15.3681** | **11.1993** | **0.1487** | Linear regularization baseline |
| **Default Untuned XGBoost** | **16.9939** | **12.4558** | **-0.0409** | Severely overfits noisy crypto series |
| **Optuna-Tuned XGBoost (Production)** | **14.6402** | **10.4688** | **0.2274** | **Best RMSE (lowest RMSE 14.64, ties carry-forward on MAE 10.45 vs 10.47, highest R² 0.227)** |

> **Platform Reproducibility Note:** When executing under identical pinned dependencies (`numpy==2.5.4`, `xgboost==3.3.0`, `optuna==4.9.0`), underlying BLAS and multi-threading differences across operating systems (e.g., macOS Darwin vs Linux) can lead Optuna's search trajectories to select different optima within the same high-performing parameter basin. For example, in a clean Linux build, Optuna selected 550 trees achieving a test RMSE of 14.32 and R² of 0.261 (compared to 150 trees, RMSE 14.64, and R² 0.227 on macOS). Teaching staff executing on different architectures may observe minor parameter variations within this basin.

---

## 🗂️ Project Structure
```
app/
  main.py              HTTP layer only: routes, error handlers, middleware, start-up
  config.py            settings from environment variables, constants, peer registry
  schemas.py           Pydantic request/response models (the public contract)
  services/
    model_store.py     loads and validates the XGBoost model and metadata
    peers.py           concurrent peer-feature client with plausibility checks
    prediction.py      market data -> features -> peers -> model -> response
src/
  data_loader.py       Kraken ingestion, caching and data-quality checks
  features.py          feature formulas and the Asset Performance Index
models/                student_a_xgboost_api.joblib, metadata.json
tests/                 conftest.py + test_api / test_peers / test_data_loader / test_features / test_model_store
.github/workflows/     ci.yml (lint, types, tests with coverage gate, Docker build and smoke test)
```

## ⚙️ Configuration (environment variables, all optional)
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `STUDENT_B_API_URL` / `STUDENT_C_API_URL` / `STUDENT_D_API_URL` | deployed Render URLs | Peer services for TrendStrength / Volatility20 / RelativeVolume |
| `PEER_API_TIMEOUT` | `4.0` | Seconds to wait for each peer (concurrently) |
| `DATA_CACHE_TTL_SECONDS` | `900` | In-memory market-data cache lifetime |
| `CORS_ALLOW_ORIGINS` | `*` | Comma-separated allowed origins |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

## 🔎 Observability
Every response carries `X-Request-ID` (echoed if the caller sends one) and `X-Process-Time-ms`; each request is logged as one line with method, path, status, latency and request id, which makes a failed call traceable across Streamlit, this service and Render's logs.

## 🧰 Troubleshooting
| Symptom | Likely cause and fix |
| :--- | :--- |
| First request takes 30–45 s | Render free tier was asleep; retry after it wakes (the Streamlit page shows a waking-up message) |
| `feature_sources` shows `fallback_local_calculation` | The peer was asleep, slow or returned an implausible value; this is intentional, and the prediction is still valid |
| `/health` returns 503 `degraded` | Model artefact missing or its features differ from `metadata.json`; check `models/` and the start-up log |
| `/predict` returns 503 `Market data feed unavailable` | Kraken unreachable and no cached CSV for that coin; retry shortly |
| `422` on `/predict` | Body must be JSON such as `{"token": "BTC", "forecast_horizon": 7}` |
| Different Optuna optimum when retraining | Platform-dependent; see the reproducibility note above |

---

## 🚀 Local Installation & Execution

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api.git
cd 36120-26SP-AT3-Group06-StudentA-26040826-api
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt   # runtime + test/lint tooling (Render installs only requirements.txt)
```

### 2. Quality Gates (the same commands run in CI)
```bash
ruff check . && ruff format --check .      # lint and formatting
mypy app src                               # static types
pytest --cov --cov-fail-under=90           # 91 hermetic tests, 95% coverage, no network needed
pytest -m integration                      # optional: one live call to the real Kraken API
```
The unit tests replace Kraken and the peer services with deterministic fakes, so they pass offline and give the same result on every machine. They cover all five endpoints, the error contract, input normalisation, peer success and every peer failure mode, the cache hierarchy, model-artefact validation and the feature formulas (including a no-look-ahead check).

### 3. Start Local Development Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger API documentation will be available at: `http://localhost:8000/docs`

### 4. Run via Docker Container
```bash
docker build -t student-a-api .
docker run -p 8000:8000 student-a-api          # runs as a non-root user; honours $PORT
curl -s http://localhost:8000/health
```

---

## ☁ Render Cloud Deployment Guide

1. Log in to [Render Dashboard](https://dashboard.render.com/).
2. Click **New +** -> **Web Service**.
3. Connect your repository: `16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api`.
4. Configure service settings:
   - **Name:** `student-a-asset-performance-api`
   - **Environment:** `Python 3`
   - **Region:** Any (e.g., Oregon or Singapore)
   - **Branch:** `main`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Plan:** Free
   - **Health Check Path:** `/health`
5. Click **Create Web Service**.
6. Test live production instance:
   ```bash
   curl -s https://three6120-26sp-at3-group06-studenta.onrender.com/health
   ```
