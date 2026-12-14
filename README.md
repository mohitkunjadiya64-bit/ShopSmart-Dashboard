# ShopSmart — Customer Shopping Behaviour Dashboard & ML Analytics

A full-stack e-commerce analytics and machine learning web application built with **FastAPI**, **scikit-learn**, **pandas**, and **Chart.js**. It runs on the real **UCI Online Retail dataset** (397,884 cleaned transactions across 4,338 customers and 18,532 orders) and also supports uploading your own retail CSV to retrain the ML models on the fly.

## Features

- **Executive Dashboard**:
  - Real-time KPI cards (**Total Customers**, **Total Orders**) with period-over-period growth and sparklines.
  - **Monthly Sales** bar chart (Revenue or Orders) with currency switching (**GBP £**, **INR ₹ Lakhs**, **USD $**) plus next-month **ML Forecast**.
  - **Customer Preferences by Product Category** doughnut chart (`Home & Living`, `Gifts & Others`, `Fashion & Accessories`, `Electronics & Clocks`).
  - **Shopping Trends** tracking **Repeat vs New Customers (%)** month-over-month.
  - **Most Popular Product Category** spotlight card with growth and top-selling item.
- **Working Machine Learning Models** (`ml_pipeline.py`):
  1. **Customer Segmentation (`KMeans`, k=4)** on log-scaled RFM + product diversity features (`Champions`, `Loyal Customers`, `Potential Loyalists`, `At-Risk / Hibernating`).
  2. **Repeat Purchase Propensity Classifier (`RandomForestClassifier`)** trained on a 60-day temporal holdout split to predict repeat-purchase probability and churn risk (`Low` / `Medium` / `High`).
  3. **Monthly Revenue Forecaster (`Ridge` Regression)** using trend, cyclical month encoding, and lag revenue to predict the next 3 months with confidence bounds.
- **Interactive ML Studio (`Customers` tab)**: Test custom RFM inputs or click any real customer row to run live predictions.
- **Sales, Products, Reports & Custom CSV Upload**: Export ML-scored CSV reports or upload your own retail CSV to automatically retrain all 3 models.

## Project Structure

```text
ShopSmart-Dashboard/
├── app.py                # FastAPI REST API & static frontend server
├── prepare_data.py       # Downloads, cleans, and categorizes UCI Online Retail data
├── ml_pipeline.py        # RFM feature engineering, KMeans, RandomForest & Ridge models
├── requirements.txt      # Python dependencies
├── data/                 # Raw & cleaned Parquet/CSV retail data
├── models/               # Saved joblib model bundle & summary JSON
├── static/
│   ├── index.html        # Multi-tab ShopSmart UI
│   ├── styles.css        # Responsive dashboard styling
│   └── app.js            # Chart.js visualizations & API integration
└── tests/
    └── test_app.py       # End-to-end API & ML inference tests
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Download/re-clean dataset & train ML models
python prepare_data.py
python ml_pipeline.py

# 3. Start the server
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000** in your browser.

## Running Tests

```bash
pytest -v
```
