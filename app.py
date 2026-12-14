"""FastAPI backend for the ShopSmart Customer Shopping Behaviour Dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any
import threading

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ml_pipeline import (
    load_or_train_models,
    predict_single_customer,
    train_and_save_models,
)
from prepare_data import clean_retail_dataframe, prepare_dataset

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

CURRENCY_RATES = {
    "GBP": {"symbol": "£", "rate": 1.0, "unitLabel": "GBP (£)", "scale": 1.0, "scaleLabel": ""},
    "INR": {"symbol": "₹", "rate": 106.5, "unitLabel": "INR (₹ Lakhs)", "scale": 100_000.0, "scaleLabel": "Lakhs"},
    "USD": {"symbol": "$", "rate": 1.27, "unitLabel": "USD ($)", "scale": 1.0, "scaleLabel": ""},
}


class PredictRequest(BaseModel):
    recency: float = Field(..., ge=0, le=1000, description="Days since last purchase")
    frequency: float = Field(..., ge=1, le=500, description="Total number of orders")
    monetary: float = Field(..., ge=1, le=1_000_000, description="Total customer spend (GBP base)")
    avg_order_value: float | None = Field(default=None, ge=0)
    distinct_products: float = Field(default=10, ge=1, le=5000)


class AppState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.df: pd.DataFrame = pd.DataFrame()
        self.first_purchase_map: pd.Series = pd.Series(dtype="datetime64[ns]")
        self.bundle: dict[str, Any] = {}
        self.dataset_source: str = "UCI Online Retail (Real E-Commerce Data)"

    def initialize(self, df: pd.DataFrame | None = None, retrain: bool = False, source_name: str | None = None) -> None:
        with self.lock:
            loaded_df = df if df is not None else prepare_dataset()
            self.df = loaded_df
            self.first_purchase_map = loaded_df.groupby("CustomerID")["YearMonth"].min()
            self.bundle = train_and_save_models(loaded_df) if retrain else load_or_train_models(loaded_df)
            if source_name:
                self.dataset_source = source_name


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.initialize()
    yield


app = FastAPI(
    title="ShopSmart Customer Behaviour & ML API",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _convert_amount(amount_gbp: float, currency: str) -> float:
    cfg = CURRENCY_RATES.get(currency.upper(), CURRENCY_RATES["GBP"])
    return round((amount_gbp * cfg["rate"]) / cfg["scale"], 2)


def _filter_dataframe(
    df: pd.DataFrame,
    period: str,
    category: str,
    country: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter dataframe by category/country and split into current vs previous period."""
    work = df
    if category and category != "All":
        work = work[work["Category"] == category]
    if country and country != "All":
        work = work[work["Country"] == country]

    if work.empty:
        return work, work

    months_sorted = sorted(work["YearMonth"].unique())
    period_map = {"3m": 3, "6m": 6, "12m": 12}
    if period in period_map and len(months_sorted) > period_map[period]:
        n = period_map[period]
        curr_months = set(months_sorted[-n:])
        prev_months = set(months_sorted[max(0, len(months_sorted) - 2 * n) : len(months_sorted) - n])
        curr_df = work[work["YearMonth"].isin(curr_months)]
        prev_df = work[work["YearMonth"].isin(prev_months)]
    else:
        mid = len(months_sorted) // 2
        curr_df = work
        prev_df = work[work["YearMonth"].isin(set(months_sorted[:mid]))] if mid > 0 else pd.DataFrame(columns=work.columns)
    return curr_df, prev_df


def _pct_growth(curr: float, prev: float) -> float:
    if prev <= 0:
        return 0.0
    return round(((curr - prev) / prev) * 100.0, 1)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    with state.lock:
        return {
            "status": "ok",
            "datasetSource": state.dataset_source,
            "transactions": int(len(state.df)),
            "customers": int(state.df["CustomerID"].nunique()) if not state.df.empty else 0,
            "orders": int(state.df["InvoiceNo"].nunique()) if not state.df.empty else 0,
            "dateRange": {
                "min": str(state.df["InvoiceDate"].min().date()) if not state.df.empty else None,
                "max": str(state.df["InvoiceDate"].max().date()) if not state.df.empty else None,
            },
            "modelsLoaded": bool(state.bundle),
        }


@app.get("/api/dashboard")
def get_dashboard(
    period: str = Query("6m", pattern="^(3m|6m|12m|all)$"),
    category: str = Query("All"),
    country: str = Query("All"),
    currency: str = Query("GBP"),
) -> dict[str, Any]:
    with state.lock:
        df = state.df
        bundle = state.bundle
        first_ym = state.first_purchase_map

    if df.empty:
        raise HTTPException(status_code=500, detail="Dataset is not loaded.")

    curr_df, prev_df = _filter_dataframe(df, period, category, country)
    curr_cfg = CURRENCY_RATES.get(currency.upper(), CURRENCY_RATES["GBP"])

    # KPI metrics
    total_customers = int(curr_df["CustomerID"].nunique())
    prev_customers = int(prev_df["CustomerID"].nunique()) if not prev_df.empty else 0
    total_orders = int(curr_df["InvoiceNo"].nunique())
    prev_orders = int(prev_df["InvoiceNo"].nunique()) if not prev_df.empty else 0
    total_rev_gbp = float(curr_df["TotalAmount"].sum())
    prev_rev_gbp = float(prev_df["TotalAmount"].sum()) if not prev_df.empty else 0.0
    avg_order_gbp = total_rev_gbp / max(total_orders, 1)

    # Monthly aggregates
    monthly = (
        curr_df.groupby("YearMonth", as_index=False)
        .agg(
            Revenue=("TotalAmount", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("YearMonth")
    )

    monthly_sales = []
    for _, row in monthly.iterrows():
        p = pd.Period(row["YearMonth"], freq="M")
        monthly_sales.append(
            {
                "yearMonth": row["YearMonth"],
                "label": p.strftime("%b %y"),
                "revenue": _convert_amount(float(row["Revenue"]), currency),
                "orders": int(row["Orders"]),
                "customers": int(row["Customers"]),
                "isForecast": False,
            }
        )

    # Append next-month ML forecast when unfiltered by category/country
    if category == "All" and country == "All" and bundle.get("forecasts"):
        last_ym = monthly_sales[-1]["yearMonth"] if monthly_sales else ""
        next_fc = next((fc for fc in bundle["forecasts"] if fc["yearMonth"] > last_ym), None)
        if next_fc:
            monthly_sales.append(
                {
                    "yearMonth": next_fc["yearMonth"],
                    "label": f"{next_fc.get('label', next_fc['yearMonth'])} (ML)",
                    "revenue": _convert_amount(float(next_fc["predictedRevenue"]), currency),
                    "orders": None,
                    "customers": None,
                    "isForecast": True,
                }
            )

    # Category preferences
    cat_agg = (
        curr_df.groupby("Category", as_index=False)
        .agg(Revenue=("TotalAmount", "sum"), Orders=("InvoiceNo", "nunique"))
        .sort_values("Revenue", ascending=False)
    )
    cat_total_rev = float(cat_agg["Revenue"].sum()) or 1.0
    category_preferences = [
        {
            "category": row["Category"],
            "revenue": _convert_amount(float(row["Revenue"]), currency),
            "orders": int(row["Orders"]),
            "sharePct": round(float(row["Revenue"]) / cat_total_rev * 100.0, 1),
        }
        for _, row in cat_agg.iterrows()
    ]

    # Repeat vs New Customers trend per month
    cust_months = curr_df[["CustomerID", "YearMonth"]].drop_duplicates().copy()
    cust_months["FirstMonth"] = cust_months["CustomerID"].map(first_ym)
    cust_months["IsNew"] = cust_months["YearMonth"] == cust_months["FirstMonth"]

    trend_agg = (
        cust_months.groupby("YearMonth", as_index=False)
        .agg(
            TotalCust=("CustomerID", "count"),
            NewCust=("IsNew", "sum"),
        )
        .sort_values("YearMonth")
    )
    shopping_trends = []
    for _, row in trend_agg.iterrows():
        tot = max(int(row["TotalCust"]), 1)
        new_c = int(row["NewCust"])
        rep_c = tot - new_c
        p = pd.Period(row["YearMonth"], freq="M")
        shopping_trends.append(
            {
                "yearMonth": row["YearMonth"],
                "label": p.strftime("%b %y"),
                "repeatPct": round(rep_c / tot * 100.0, 1),
                "newPct": round(new_c / tot * 100.0, 1),
                "repeatCustomers": rep_c,
                "newCustomers": new_c,
            }
        )

    # Most popular product category card
    if not cat_agg.empty:
        top_cat_name = str(cat_agg.iloc[0]["Category"])
        top_cat_rev = float(cat_agg.iloc[0]["Revenue"])
        top_cat_orders = int(cat_agg.iloc[0]["Orders"])
        top_cat_share = round(top_cat_rev / cat_total_rev * 100.0, 1)
        prev_cat_rev = float(prev_df[prev_df["Category"] == top_cat_name]["TotalAmount"].sum()) if not prev_df.empty else 0.0
        top_prod_series = (
            curr_df[curr_df["Category"] == top_cat_name]
            .groupby("Description")["TotalAmount"]
            .sum()
            .sort_values(ascending=False)
        )
        top_product = str(top_prod_series.index[0]).title() if not top_prod_series.empty else "Top Item"
        most_popular = {
            "category": top_cat_name,
            "sharePct": top_cat_share,
            "growthPct": _pct_growth(top_cat_rev, prev_cat_rev),
            "revenue": _convert_amount(top_cat_rev, currency),
            "orders": top_cat_orders,
            "topProduct": top_product,
        }
    else:
        most_popular = {"category": "N/A", "sharePct": 0.0, "growthPct": 0.0, "revenue": 0.0, "orders": 0, "topProduct": "N/A"}

    top_countries = (
        df.groupby("Country")["TotalAmount"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
        .index.tolist()
    )

    return {
        "datasetSource": state.dataset_source,
        "currency": curr_cfg,
        "kpis": {
            "totalCustomers": total_customers,
            "customersGrowthPct": _pct_growth(total_customers, prev_customers),
            "customerSparkline": [int(x["customers"]) for x in monthly_sales if not x["isForecast"]],
            "totalOrders": total_orders,
            "ordersGrowthPct": _pct_growth(total_orders, prev_orders),
            "orderSparkline": [int(x["orders"]) for x in monthly_sales if not x["isForecast"]],
            "totalRevenue": _convert_amount(total_rev_gbp, currency),
            "revenueGrowthPct": _pct_growth(total_rev_gbp, prev_rev_gbp),
            "avgOrderValue": _convert_amount(avg_order_gbp, currency),
        },
        "monthlySales": monthly_sales,
        "categoryPreferences": category_preferences,
        "shoppingTrends": shopping_trends,
        "mostPopularCategory": most_popular,
        "filters": {
            "categories": ["All", *sorted(df["Category"].unique().tolist())],
            "countries": ["All", *top_countries],
        },
        "mlHighlight": {
            "silhouetteScore": bundle.get("silhouette_score"),
            "classifierAuc": bundle.get("classifier_metrics", {}).get("rocAuc"),
            "classifierAccuracy": bundle.get("classifier_metrics", {}).get("accuracy"),
            "forecastR2": bundle.get("forecast_metrics", {}).get("r2"),
        },
    }


@app.get("/api/sales")
def get_sales(currency: str = Query("GBP")) -> dict[str, Any]:
    with state.lock:
        df = state.df
        bundle = state.bundle

    curr_cfg = CURRENCY_RATES.get(currency.upper(), CURRENCY_RATES["GBP"])
    country_agg = (
        df.groupby("Country", as_index=False)
        .agg(
            Revenue=("TotalAmount", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("Revenue", ascending=False)
        .head(12)
    )

    countries = [
        {
            "country": r["Country"],
            "revenue": _convert_amount(float(r["Revenue"]), currency),
            "orders": int(r["Orders"]),
            "customers": int(r["Customers"]),
        }
        for _, r in country_agg.iterrows()
    ]

    work = df.copy()
    work["Weekday"] = work["InvoiceDate"].dt.day_name()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wd_agg = (
        work.groupby("Weekday", as_index=False)
        .agg(Revenue=("TotalAmount", "sum"), Orders=("InvoiceNo", "nunique"))
    )
    wd_agg["Weekday"] = pd.Categorical(wd_agg["Weekday"], categories=weekday_order, ordered=True)
    wd_agg = wd_agg.sort_values("Weekday")
    weekdays = [
        {
            "weekday": str(r["Weekday"]),
            "revenue": _convert_amount(float(r["Revenue"]), currency),
            "orders": int(r["Orders"]),
        }
        for _, r in wd_agg.iterrows()
    ]

    forecasts = [
        {
            "yearMonth": fc["yearMonth"],
            "label": fc.get("label", fc["yearMonth"]),
            "predictedRevenue": _convert_amount(float(fc["predictedRevenue"]), currency),
            "lowerBound": _convert_amount(float(fc["lowerBound"]), currency),
            "upperBound": _convert_amount(float(fc["upperBound"]), currency),
        }
        for fc in bundle.get("forecasts", [])
    ]

    return {
        "currency": curr_cfg,
        "byCountry": countries,
        "byWeekday": weekdays,
        "forecastMetrics": bundle.get("forecast_metrics", {}),
        "forecasts": forecasts,
    }


@app.get("/api/customers")
def get_customers(
    segment: str = Query("All"),
    search: str = Query(""),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    with state.lock:
        bundle = state.bundle

    scored: pd.DataFrame = bundle["scored_customers"]
    filtered = scored
    if segment and segment != "All":
        filtered = filtered[filtered["Segment"] == segment]
    if search.strip():
        q = search.strip().lower()
        filtered = filtered[
            filtered["CustomerID"].str.lower().str.contains(q)
            | filtered["Country"].str.lower().str.contains(q)
            | filtered["FavoriteCategory"].str.lower().str.contains(q)
        ]

    total = int(len(filtered))
    page = filtered.sort_values("Monetary", ascending=False).iloc[offset : offset + limit]

    # Sample up to 350 customers for scatter visualization
    sample_df = scored.sample(n=min(350, len(scored)), random_state=42) if not scored.empty else scored
    scatter = [
        {
            "customerId": str(r["CustomerID"]),
            "recency": int(r["Recency"]),
            "frequency": int(r["Frequency"]),
            "monetary": float(r["Monetary"]),
            "segment": str(r["Segment"]),
            "repeatProbability": float(r["RepeatProbability"]),
        }
        for _, r in sample_df.iterrows()
    ]

    return {
        "total": total,
        "silhouetteScore": bundle.get("silhouette_score"),
        "profiles": bundle.get("segmentation_profiles", []),
        "classifierMetrics": bundle.get("classifier_metrics", {}),
        "scatter": scatter,
        "customers": [
            {
                "customerId": str(r["CustomerID"]),
                "country": str(r["Country"]),
                "favoriteCategory": str(r["FavoriteCategory"]),
                "recency": int(r["Recency"]),
                "frequency": int(r["Frequency"]),
                "monetary": float(r["Monetary"]),
                "avgOrderValue": float(r["AvgOrderValue"]),
                "distinctProducts": int(r["DistinctProducts"]),
                "segment": str(r["Segment"]),
                "repeatProbability": float(r["RepeatProbability"]),
                "churnRisk": str(r["ChurnRisk"]),
            }
            for _, r in page.iterrows()
        ],
    }


@app.post("/api/predict/customer")
def predict_customer(payload: PredictRequest) -> dict[str, Any]:
    with state.lock:
        bundle = state.bundle
    if not bundle:
        raise HTTPException(status_code=500, detail="Models are not trained yet.")
    return predict_single_customer(
        bundle=bundle,
        recency=payload.recency,
        frequency=payload.frequency,
        monetary=payload.monetary,
        avg_order_value=payload.avg_order_value,
        distinct_products=payload.distinct_products,
    )


@app.get("/api/products")
def get_products(
    category: str = Query("All"),
    search: str = Query(""),
    currency: str = Query("GBP"),
    limit: int = Query(50, ge=1, le=200),
) -> dict[str, Any]:
    with state.lock:
        df = state.df

    work = df
    if category and category != "All":
        work = work[work["Category"] == category]
    if search.strip():
        q = search.strip().lower()
        work = work[
            work["Description"].str.lower().str.contains(q)
            | work["StockCode"].str.lower().str.contains(q)
        ]

    prod_agg = (
        work.groupby(["StockCode", "Description", "Category"], as_index=False)
        .agg(
            UnitsSold=("Quantity", "sum"),
            Orders=("InvoiceNo", "nunique"),
            AvgPrice=("UnitPrice", "mean"),
            Revenue=("TotalAmount", "sum"),
        )
        .sort_values("Revenue", ascending=False)
        .head(limit)
    )

    return {
        "currency": CURRENCY_RATES.get(currency.upper(), CURRENCY_RATES["GBP"]),
        "totalProducts": int(work["StockCode"].nunique()),
        "products": [
            {
                "stockCode": str(r["StockCode"]),
                "description": str(r["Description"]).title(),
                "category": str(r["Category"]),
                "unitsSold": int(r["UnitsSold"]),
                "orders": int(r["Orders"]),
                "avgPrice": _convert_amount(float(r["AvgPrice"]), currency),
                "revenue": _convert_amount(float(r["Revenue"]), currency),
            }
            for _, r in prod_agg.iterrows()
        ],
    }


@app.get("/api/reports/export")
def export_report(report_type: str = Query("customers", pattern="^(customers|products|monthly)$")) -> StreamingResponse:
    with state.lock:
        df = state.df
        bundle = state.bundle

    buf = StringIO()
    if report_type == "customers":
        bundle["scored_customers"].sort_values("Monetary", ascending=False).to_csv(buf, index=False)
        filename = "shopsmart_customer_segments_ml.csv"
    elif report_type == "products":
        (
            df.groupby(["StockCode", "Description", "Category"], as_index=False)
            .agg(UnitsSold=("Quantity", "sum"), Orders=("InvoiceNo", "nunique"), Revenue=("TotalAmount", "sum"))
            .sort_values("Revenue", ascending=False)
            .to_csv(buf, index=False)
        )
        filename = "shopsmart_top_products.csv"
    else:
        (
            df.groupby("YearMonth", as_index=False)
            .agg(Revenue=("TotalAmount", "sum"), Orders=("InvoiceNo", "nunique"), Customers=("CustomerID", "nunique"))
            .sort_values("YearMonth")
            .to_csv(buf, index=False)
        )
        filename = "shopsmart_monthly_sales.csv"

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/data/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")
    content = await file.read()
    try:
        raw_df = pd.read_csv(BytesIO(content), encoding="utf-8", encoding_errors="replace")
        cleaned = clean_retail_dataframe(raw_df)
        if cleaned.empty or cleaned["CustomerID"].nunique() < 10:
            raise ValueError("Uploaded CSV must contain at least 10 valid customers after cleaning.")
        state.initialize(df=cleaned, retrain=True, source_name=f"Uploaded: {file.filename}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    return {
        "message": "Dataset uploaded and ML models retrained successfully.",
        "transactions": int(len(cleaned)),
        "customers": int(cleaned["CustomerID"].nunique()),
        "orders": int(cleaned["InvoiceNo"].nunique()),
    }


@app.post("/api/data/reset")
def reset_dataset() -> dict[str, Any]:
    raw_df = prepare_dataset()
    state.initialize(df=raw_df, retrain=True, source_name="UCI Online Retail (Real E-Commerce Data)")
    return {"message": "Restored built-in UCI Online Retail dataset and retrained ML models."}
