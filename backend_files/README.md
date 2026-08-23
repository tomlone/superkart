---
title: SuperKart Backend
emoji: 🛒
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# SuperKart Sales Prediction API (Flask Backend)

REST API serving a tuned Random Forest pipeline that forecasts `Product_Store_Sales_Total`.

- `GET /` - health check
- `POST /v1/predict` - online (single-record) inference, JSON payload
- `POST /v1/predictbatch` - batch inference, CSV file upload
