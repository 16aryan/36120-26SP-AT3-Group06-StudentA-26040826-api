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
All error responses strictly follow the un-nested top-level contract JSON:
* **Unsupported Cryptocurrency (HTTP 400 Bad Request):**
  ```json
  {
    "error": "Unsupported cryptocurrency",
    "supported_tokens": ["BTC", "ETH", "XRP", "SOL", "DOGE", "XMR", "XLM", "TRX"]
  }
  ```
* **Invalid Forecast Horizon (HTTP 400 Bad Request):**
  ```json
  {
    "error": "forecast_horizon must be 7. Received 30."
  }
  ```

---

## 🛡️ Resilience & Outage Tolerance
- **Distributed Microservice Fallback:** When peer services (Students B, C, D) are sleeping or unreachable on Render, the API calls `fetch_peer_feature` with a non-blocking timeout (`PEER_API_TIMEOUT`, default 4.0s). If the peer does not respond within this window, the service seamlessly calculates the feature locally from Kraken OHLCV candles without failing the request.
- **Provenance Transparency:** The response field `feature_sources` explicitly denotes whether each feature was obtained from the remote peer API or resolved via resilient local fallback.

---

## 📊 Empirical Benchmarks (Multi-Token Hold-Out Test Set: 832 Samples)

| Model Architecture | Test RMSE | Test MAE | Test $R^2$ | Outcome vs. Baseline |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline (CurrentAPI)** | **16.4343** | **11.7507** | **0.0265** | Minimum persistence benchmark |
| **Structural Carry-Forward (CarryAPI)** | **14.9251** | **10.4458** | **0.1971** | Robust linear baseline (65% window overlap) |
| **Ridge Regression ($L_2$)** | **15.3681** | **11.1993** | **0.1487** | Linear regularization baseline |
| **Default Untuned XGBoost** | **16.9939** | **12.4558** | **-0.0409** | Severely overfits noisy crypto series |
| **Optuna-Tuned XGBoost (Production)** | **14.6402** | **10.4688** | **0.2274** | **Best RMSE (lowest RMSE 14.64, ties carry-forward on MAE 10.45 vs 10.47, highest R² 0.227)** |

> **Platform Reproducibility Note:** When executing under identical pinned dependencies (`numpy==2.5.4`, `xgboost==3.3.0`, `optuna==4.9.0`), underlying BLAS and multi-threading differences across operating systems (e.g., macOS Darwin vs Linux) can lead Optuna's search trajectories to select different optima within the same high-performing parameter basin. For example, in a clean Linux build, Optuna selected 550 trees achieving a test RMSE of 14.32 and R² of 0.261 (compared to 150 trees, RMSE 14.64, and R² 0.227 on macOS). Teaching staff executing on different architectures may observe minor parameter variations within this basin.

---

## 🚀 Local Installation & Execution

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api.git
cd 36120-26SP-AT3-Group06-StudentA-26040826-api
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run Automated Unit Tests
```bash
pytest tests/ -v
```
*(All 10 automated unit tests pass verifying endpoints, error contracts, and schema validation).*

### 3. Start Local Development Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger API documentation will be available at: `http://localhost:8000/docs`

### 4. Run via Docker Container
```bash
docker build -t student-a-api .
docker run -p 8000:8000 student-a-api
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
