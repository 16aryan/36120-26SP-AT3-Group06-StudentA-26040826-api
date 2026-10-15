# UTS 36120 Advanced Machine Learning Applications (Spring 2026)
# Assessment Task 3: Cryptocurrency Financial Intelligence Platform
## Student A: Asset Performance Analytics Microservice (FastAPI)

[![FastAPI Service CI](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api/actions/workflows/ci.yml/badge.svg)](https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12.13-blue.svg)](https://www.python.org/downloads/release/python-31213/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.139.0-009688.svg)](https://fastapi.tiangolo.com/)
[![Render](https://img.shields.io/badge/Render-Deployed-46E3B7.svg)](https://three6120-26sp-at3-group06-studenta.onrender.com)

---

> [!TIP]
> ### 🚀 Live Production API Quick Links (Render)
> - **Live Base URL:** [https://three6120-26sp-at3-group06-studenta.onrender.com](https://three6120-26sp-at3-group06-studenta.onrender.com)
> - **Interactive Swagger UI Docs:** [https://three6120-26sp-at3-group06-studenta.onrender.com/docs](https://three6120-26sp-at3-group06-studenta.onrender.com/docs)
> - **Live Health Check:** [https://three6120-26sp-at3-group06-studenta.onrender.com/health](https://three6120-26sp-at3-group06-studenta.onrender.com/health)
> - **Model Metadata:** [https://three6120-26sp-at3-group06-studenta.onrender.com/model-metadata](https://three6120-26sp-at3-group06-studenta.onrender.com/model-metadata)
> 
> *Note: On Render's free tier, inactive services may take ~30–45 seconds to spin up on initial access.*

---

## 👤 Student A Profile & Service Details
- **Student Name:** Aryan Goel
- **Student ID:** 26040826
- **Group Number:** Group 06 (UTS 36120 Advanced Machine Learning Applications, Spring 2026)
- **Assigned Role:** Student A – Asset Performance Analytics
- **Target Variable:** Asset Performance Index (API)
- **Model Type:** Numerical Regression (Range 0.0 - 100.0)
- **Algorithm:** XGBoost Regressor (`xgboost==3.3.0`)
- **Forecast Horizon:** 7 Days Ahead ($t+7$)
- **Runtime Environment:** Python 3.12.13
- **Deployment Platform:** Render (Cloud Native Web Service)
- **Production API URL:** [https://three6120-26sp-at3-group06-studenta.onrender.com](https://three6120-26sp-at3-group06-studenta.onrender.com)
- **Interactive Documentation:** [https://three6120-26sp-at3-group06-studenta.onrender.com/docs](https://three6120-26sp-at3-group06-studenta.onrender.com/docs)

---

## 🌐 API Overview & Endpoints Specification

This FastAPI microservice serves real-time predictions and engineered features for the distributed cryptocurrency financial intelligence platform.

### Required API Endpoints Matrix:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | API self-documentation, project summary, algorithm metadata, and endpoint list |
| `GET` | `/health` | Health probe confirming service and ML model availability (`{"status": "healthy"}`) |
| `POST` | `/features` | Returns Student A owned features (`DailyReturn`, `Return5`, `Return20`, `Momentum`) |
| `POST` | `/predict` | Generates 7-day Asset Performance Index forecast for the selected cryptocurrency |
| `GET` | `/model-metadata` | Exposes model architecture, forecast horizon, input features, and feature importance |

---

### Request & Response Contracts

#### 1. Root Endpoint (`GET /`)
```json
{
  "project": "Asset Performance Index API",
  "description": "Predicts the Asset Performance Index (API) of cryptocurrencies 7 days into the future.",
  "algorithm": "XGBoost Regressor",
  "version": "1.0.0",
  "student": "Student A",
  "role": "Asset Performance Analytics",
  "github": "https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api",
  "supported_tokens": ["BTC", "ETH", "XRP", "SOL", "DOGE", "XMR", "XLM", "TRX"],
  "endpoints": [
    "/",
    "/health",
    "/features",
    "/predict",
    "/model-metadata"
  ]
}
```

#### 2. Health Endpoint (`GET /health`)
```json
{
  "status": "healthy",
  "timestamp": "2026-09-28T04:45:00Z",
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
**Response:**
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
  "prediction": 58.77,
  "forecast_horizon": 7,
  "prediction_date": "2026-09-28",
  "model_used": "XGBoost Regressor",
  "token": "BTC"
}
```

*Resilience Note:* If external peer feature APIs are temporarily unavailable, the service leverages XGBoost's native missing value handling without downtime.

#### 5. Model Metadata Endpoint (`GET /model-metadata`)
```json
{
  "target": "Asset Performance Index",
  "description": "Continuous composite index (0-100) combining 20-day return momentum, trend strength, trading volume participation, and price stability forecasted 7 days into the future (t+7).",
  "target_description": "Continuous composite index (0-100) combining 20-day return momentum, trend strength, trading volume participation, and price stability forecasted 7 days into the future (t+7).",
  "target_type": "Regression",
  "algorithm": "XGBoost Regressor",
  "forecast_horizon": 7,
  "features": [
    "Return20",
    "TrendStrength",
    "RelativeVolume",
    "Volatility20"
  ],
  "feature_importance": {
    "TrendStrength": 0.4107,
    "Return20": 0.3842,
    "Volatility20": 0.1195,
    "RelativeVolume": 0.0856
  }
}
```

---

## 🚀 Local Installation & Execution

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/16aryan/36120-26SP-AT3-Group06-StudentA-26040826-api.git
cd 36120-26SP-AT3-Group06-StudentA-26040826-api
pip install -r requirements.txt
```

### 2. Run Test Suite
```bash
pytest tests/ -v
```

### 3. Start Local Development Server
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger API documentation is available at: `http://localhost:8000/docs`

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
6. Once deployed, test the live URL:
   ```bash
   curl -s https://three6120-26sp-at3-group06-studenta.onrender.com/health
   ```
