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
- **Algorithm:** XGBoost Regressor (`xgboost==3.3.0`, 250 trees, max depth 2)
- **Forecast Horizon:** +7 Days Ahead ($t+7$)
- **Runtime Environment:** Python 3.12.13
- **Deployment Platform:** Render Cloud Native Web Service
- **Interactive Documentation:** [Swagger UI](https://three6120-26sp-at3-group06-studenta.onrender.com/docs) | [ReDoc](https://three6120-26sp-at3-group06-studenta.onrender.com/redoc)

---

## 📐 Mathematical Formulation & Architecture

### 1. Owned Features (Exposed via `POST /features`)
Calculated using backward-looking historical OHLCV candles up to timestamp $t$:
* **Daily Return:**
  $$\text{DailyReturn}_t = \frac{\text{Close}_t - \text{Close}_{t-1}}{\text{Close}_{t-1}}$$
* **5-Day Cumulative Return:**
  $$\text{Return5}_t = \frac{\text{Close}_t - \text{Close}_{t-5}}{\text{Close}_{t-5}}$$
* **20-Day Cumulative Return:**
  $$\text{Return20}_t = \frac{\text{Close}_t - \text{Close}_{t-20}}{\text{Close}_{t-20}}$$
* **20-Day Price Momentum Indicator:**
  $$\text{Momentum}_t = \text{Close}_t - \text{Close}_{t-20}$$

### 2. Cross-Service Dependency Architecture
Student A's production model consumes 4 specific features:
1. `Return20`: Owned and computed directly by **Student A**
2. `TrendStrength`: $(\text{SMA}_5 / \text{SMA}_{20}) - 1$ — Owned by **Student B**
3. `RelativeVolume`: $\text{Volume}_t / \text{SMA}_{20}(\text{Volume})$ — Owned by **Student D**
4. `Volatility20`: 20-day rolling standard deviation of `DailyReturn` — Owned by **Student C**

### 3. Target Formulation (Asset Performance Index at $t+7$)
$$\text{API}_{t+7} = 100 \times \left(0.40 \cdot \text{RS} + 0.30 \cdot \text{TS} + 0.20 \cdot \text{RV} + 0.10 \cdot \text{PS}\right)$$
* $\text{RS} = \min\left(\max\left(\frac{\text{Return20} + 0.20}{0.40}, 0\right), 1\right)$ *(Return Strength)*
* $\text{TS} = \min\left(\max\left(\frac{\text{TrendStrength} + 0.10}{0.20}, 0\right), 1\right)$ *(Trend Alignment)*
* $\text{RV} = \min\left(\max(\text{RelativeVolume}, 0), 2\right) / 2$ *(Volume Participation)*
* $\text{PS} = 1.0 - \text{Volatility20}$ *(Price Stability Penalty)*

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
  "target": "Asset Performance Index",
  "algorithm": "XGBoost Regressor",
  "forecast_horizon": 7,
  "features": ["Return20", "TrendStrength", "RelativeVolume", "Volatility20"],
  "feature_importance": {
    "Return20": 0.4147,
    "TrendStrength": 0.3946,
    "Volatility20": 0.1231,
    "RelativeVolume": 0.0675
  },
  "best_hyperparameters": {
    "n_estimators": 250,
    "max_depth": 2,
    "learning_rate": 0.0107,
    "subsample": 0.9,
    "colsample_bytree": 0.7,
    "min_child_weight": 7,
    "reg_alpha": 0.0689,
    "reg_lambda": 1.2354
  },
  "evaluation_metrics": {
    "cross_validation_rmse_mean": 13.3889,
    "test_metrics": {
      "Naive Persistence": {"RMSE": 14.7752, "MAE": 11.4091, "R2": 0.2874},
      "Ridge Regression": {"RMSE": 13.8742, "MAE": 10.1379, "R2": 0.3716},
      "Random Forest": {"RMSE": 13.8146, "MAE": 10.3241, "R2": 0.3770},
      "Default XGBoost": {"RMSE": 15.4184, "MAE": 11.6636, "R2": 0.2240},
      "Optuna-Tuned XGBoost (Production)": {"RMSE": 13.8525, "MAE": 10.3522, "R2": 0.3736}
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

## 📊 Empirical Benchmarks (139 Held-Out Test Days)

| Model Architecture | Test RMSE | Test MAE | Test $R^2$ | Outcome vs. Baseline |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Persistence Baseline** | **14.7752** | **11.4091** | **0.2874** | Minimum benchmark |
| **Ridge Regression ($L_2$)** | **13.8742** | **10.1379** | **0.3716** | Lowest MAE |
| **Random Forest Regressor** | **13.8146** | **10.3241** | **0.3770** | Strong ensemble bagging |
| **Default Untuned XGBoost** | **15.4184** | **11.6636** | **0.2240** | Overfits on small sample |
| **Optuna-Tuned XGBoost (Production)** | **13.8525** | **10.3522** | **0.3736** | **+30.0% relative $R^2$ lift over persistence** |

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
*(All 8 automated unit tests pass verifying endpoints, error contracts, and schema validation).*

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
