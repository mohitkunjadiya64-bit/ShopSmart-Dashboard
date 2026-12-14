"""Machine learning pipeline for ShopSmart: RFM Segmentation, Repeat Purchase Prediction, and Sales Forecasting."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from prepare_data import prepare_dataset

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_BUNDLE_PATH = MODEL_DIR / "shopsmart_models.joblib"
MODEL_SUMMARY_PATH = MODEL_DIR / "model_summary.json"

FEATURE_COLS = [
    "Recency",
    "Frequency",
    "Monetary",
    "AvgOrderValue",
    "DistinctProducts",
]

SEGMENT_DESCRIPTIONS = {
    "Champions": "High spenders who buy frequently and very recently.",
    "Loyal Customers": "Consistent repeat buyers with strong lifetime value.",
    "Potential Loyalists": "Recent buyers with moderate order frequency and upside.",
    "At-Risk / Hibernating": "Customers who have not ordered recently and need re-engagement.",
}

SEGMENT_ACTIONS = {
    "Champions": "Invite to VIP early-access drops and referral rewards.",
    "Loyal Customers": "Offer tiered loyalty bundles and cross-category upsells.",
    "Potential Loyalists": "Send personalized 2nd/3rd-order welcome-back discount.",
    "At-Risk / Hibernating": "Trigger automated win-back campaign with limited-time voucher.",
}


def build_customer_features(
    df: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute RFM and behavioral features per CustomerID."""
    if df.empty:
        return pd.DataFrame(columns=["CustomerID", *FEATURE_COLS, "TotalItems", "FavoriteCategory", "Country"])

    ref_date = reference_date if reference_date is not None else df["InvoiceDate"].max() + pd.Timedelta(days=1)

    agg = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            LastPurchase=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalAmount", "sum"),
            TotalItems=("Quantity", "sum"),
            DistinctProducts=("StockCode", "nunique"),
            Country=("Country", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
        )
    )
    agg["Recency"] = (ref_date - agg["LastPurchase"]).dt.days.clip(lower=0)
    agg["Monetary"] = agg["Monetary"].round(2)
    agg["AvgOrderValue"] = (agg["Monetary"] / agg["Frequency"].clip(lower=1)).round(2)

    fav_cat = (
        df.groupby(["CustomerID", "Category"], as_index=False)["TotalAmount"]
        .sum()
        .sort_values(["CustomerID", "TotalAmount"], ascending=[True, False])
        .drop_duplicates("CustomerID")
        .rename(columns={"Category": "FavoriteCategory"})[["CustomerID", "FavoriteCategory"]]
    )
    merged = agg.merge(fav_cat, on="CustomerID", how="left")
    merged["FavoriteCategory"] = merged["FavoriteCategory"].fillna("Gifts & Others")
    return merged.drop(columns=["LastPurchase"])


def _transform_cluster_matrix(features_df: pd.DataFrame) -> np.ndarray:
    """Log-transform skewed RFM features for stable clustering."""
    mat = features_df[FEATURE_COLS].to_numpy(dtype=float)
    return np.log1p(np.clip(mat, a_min=0, a_max=None))


def train_segmentation_model(customer_df: pd.DataFrame) -> dict[str, Any]:
    """Fit K-Means (k=4) RFM segmentation model and compute cluster profiles."""
    X_log = _transform_cluster_matrix(customer_df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)

    n_clusters = min(4, len(customer_df))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    raw_labels = kmeans.fit_predict(X_scaled)

    sample_n = min(3000, len(X_scaled))
    sil_score = float(silhouette_score(X_scaled, raw_labels, sample_size=sample_n, random_state=42)) if n_clusters > 1 else 0.0

    temp = customer_df.copy()
    temp["_cluster"] = raw_labels
    centroids = temp.groupby("_cluster")[["Recency", "Frequency", "Monetary"]].mean()
    # Rank clusters: higher Frequency + higher Monetary - Recency rank => better tier
    score = (
        centroids["Frequency"].rank(pct=True)
        + centroids["Monetary"].rank(pct=True)
        + (1.0 - centroids["Recency"].rank(pct=True))
    )
    ordered_clusters = score.sort_values(ascending=False).index.tolist()
    tier_names = ["Champions", "Loyal Customers", "Potential Loyalists", "At-Risk / Hibernating"]
    cluster_to_name = {cid: tier_names[idx] for idx, cid in enumerate(ordered_clusters)}

    temp["Segment"] = temp["_cluster"].map(cluster_to_name)

    profiles = []
    for seg_name in tier_names[:n_clusters]:
        sub = temp[temp["Segment"] == seg_name]
        profiles.append(
            {
                "segment": seg_name,
                "count": int(len(sub)),
                "sharePct": round(len(sub) / max(len(temp), 1) * 100, 1),
                "avgRecency": round(float(sub["Recency"].mean()), 1),
                "avgFrequency": round(float(sub["Frequency"].mean()), 1),
                "avgMonetary": round(float(sub["Monetary"].mean()), 2),
                "totalRevenue": round(float(sub["Monetary"].sum()), 2),
                "description": SEGMENT_DESCRIPTIONS.get(seg_name, ""),
                "action": SEGMENT_ACTIONS.get(seg_name, ""),
            }
        )

    return {
        "scaler": scaler,
        "kmeans": kmeans,
        "cluster_to_name": cluster_to_name,
        "silhouette_score": round(sil_score, 4),
        "profiles": profiles,
        "segmented_customers": temp.drop(columns=["_cluster"]),
    }


def train_repeat_classifier(df: pd.DataFrame) -> dict[str, Any]:
    """Train a temporal-split Random Forest model predicting repeat purchases."""
    min_date = df["InvoiceDate"].min()
    max_date = df["InvoiceDate"].max()
    total_days = max((max_date - min_date).days, 1)

    horizon_days = 60 if total_days >= 120 else max(int(total_days * 0.3), 7)
    cutoff_date = max_date - pd.Timedelta(days=horizon_days)

    obs_df = df[df["InvoiceDate"] <= cutoff_date]
    future_df = df[df["InvoiceDate"] > cutoff_date]

    if obs_df.empty or future_df.empty or obs_df["CustomerID"].nunique() < 20:
        # Fallback: predict high-frequency repeat buyer (>= 2 orders)
        all_cust = build_customer_features(df)
        y = (all_cust["Frequency"] >= 2).astype(int)
        obs_feats = all_cust
        horizon_days = 0
    else:
        obs_feats = build_customer_features(obs_df, reference_date=cutoff_date + pd.Timedelta(days=1))
        future_buyers = set(future_df["CustomerID"].unique())
        y = obs_feats["CustomerID"].isin(future_buyers).astype(int)

    X = obs_feats[FEATURE_COLS].to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1] if len(clf.classes_) > 1 else np.zeros(len(y_test))

    metrics = {
        "modelName": "Random Forest Classifier",
        "horizonDays": int(horizon_days),
        "trainSamples": int(len(X_train)),
        "testSamples": int(len(X_test)),
        "positiveRatePct": round(float(y.mean() * 100), 1),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "rocAuc": round(float(roc_auc_score(y_test, y_prob)), 4) if y_test.nunique() > 1 else 0.5,
        "featureImportances": [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in sorted(zip(FEATURE_COLS, clf.feature_importances_), key=lambda x: x[1], reverse=True)
        ],
    }

    return {"classifier": clf, "metrics": metrics}


def train_sales_forecaster(df: pd.DataFrame) -> dict[str, Any]:
    """Train a Ridge Regression monthly revenue forecaster with trend + seasonality."""
    monthly = (
        df.groupby("YearMonth", as_index=False)
        .agg(
            Revenue=("TotalAmount", "sum"),
            Orders=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("YearMonth")
        .reset_index(drop=True)
    )

    if len(monthly) < 3:
        last_rev = float(monthly["Revenue"].iloc[-1]) if not monthly.empty else 0.0
        return {
            "model": None,
            "metrics": {"modelName": "Ridge Trend + Seasonality", "r2": 0.0, "mae": 0.0, "monthsTrained": len(monthly)},
            "forecasts": [
                {"yearMonth": "Next Month", "predictedRevenue": round(last_rev, 2), "lowerBound": round(last_rev * 0.9, 2), "upperBound": round(last_rev * 1.1, 2)}
            ],
        }

    # Drop incomplete trailing month (< 15 active days) from training if enough full months exist
    month_days = df.groupby("YearMonth")["InvoiceDate"].agg(lambda s: (s.max() - s.min()).days + 1)
    full_months = monthly[monthly["YearMonth"].map(month_days) >= 15].reset_index(drop=True)
    train_df = full_months if len(full_months) >= 4 else monthly

    train_df = train_df.copy()
    train_df["t"] = np.arange(len(train_df), dtype=float)
    periods = pd.PeriodIndex(train_df["YearMonth"], freq="M")
    month_num = periods.month.to_numpy(dtype=float)
    train_df["sin_m"] = np.sin(2 * np.pi * month_num / 12.0)
    train_df["cos_m"] = np.cos(2 * np.pi * month_num / 12.0)
    train_df["lag1"] = train_df["Revenue"].shift(1).bfill()

    feat_cols = ["t", "sin_m", "cos_m", "lag1"]
    X = train_df[feat_cols].to_numpy(dtype=float)
    y = train_df["Revenue"].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    reg = Ridge(alpha=2.0)
    reg.fit(X_scaled, y)

    y_hat = reg.predict(X_scaled)
    mae = float(mean_absolute_error(y, y_hat))
    r2 = float(r2_score(y, y_hat)) if len(y) > 1 else 0.0

    # Generate 3-month ahead forecasts starting after last trained full month
    last_period = pd.Period(train_df["YearMonth"].iloc[-1], freq="M")
    last_t = float(train_df["t"].iloc[-1])
    prev_rev = float(train_df["Revenue"].iloc[-1])

    forecasts = []
    for step in range(1, 4):
        next_period = last_period + step
        m_val = float(next_period.month)
        x_next = np.array([[
            last_t + step,
            np.sin(2 * np.pi * m_val / 12.0),
            np.cos(2 * np.pi * m_val / 12.0),
            prev_rev,
        ]])
        pred_rev = max(float(reg.predict(scaler.transform(x_next))[0]), 0.0)
        forecasts.append(
            {
                "yearMonth": str(next_period),
                "label": next_period.strftime("%b %Y"),
                "predictedRevenue": round(pred_rev, 2),
                "lowerBound": round(max(pred_rev - 1.28 * mae, 0.0), 2),
                "upperBound": round(pred_rev + 1.28 * mae, 2),
            }
        )
        prev_rev = pred_rev

    return {
        "model": reg,
        "scaler": scaler,
        "metrics": {
            "modelName": "Ridge Trend + Seasonality",
            "r2": round(r2, 4),
            "mae": round(mae, 2),
            "monthsTrained": int(len(train_df)),
        },
        "forecasts": forecasts,
    }


def train_and_save_models(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Run full ML training pipeline, attach predictions to customers, and persist bundle."""
    if df is None:
        df = prepare_dataset()

    customer_df = build_customer_features(df)
    seg_res = train_segmentation_model(customer_df)
    clf_res = train_repeat_classifier(df)
    fc_res = train_sales_forecaster(df)

    # Score every real customer with the trained classifier
    scored_customers = seg_res["segmented_customers"].copy()
    X_all = scored_customers[FEATURE_COLS].to_numpy(dtype=float)
    clf = clf_res["classifier"]
    probs = clf.predict_proba(X_all)[:, 1] if len(clf.classes_) > 1 else np.zeros(len(X_all))
    scored_customers["RepeatProbability"] = (probs * 100).round(1)
    scored_customers["ChurnRisk"] = np.where(
        scored_customers["RepeatProbability"] >= 65,
        "Low",
        np.where(scored_customers["RepeatProbability"] >= 35, "Medium", "High"),
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "seg_scaler": seg_res["scaler"],
        "kmeans": seg_res["kmeans"],
        "cluster_to_name": seg_res["cluster_to_name"],
        "classifier": clf,
        "segmentation_profiles": seg_res["profiles"],
        "silhouette_score": seg_res["silhouette_score"],
        "classifier_metrics": clf_res["metrics"],
        "forecast_metrics": fc_res["metrics"],
        "forecasts": fc_res["forecasts"],
        "scored_customers": scored_customers,
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)

    summary = {
        "silhouette_score": seg_res["silhouette_score"],
        "segmentation_profiles": seg_res["profiles"],
        "classifier_metrics": clf_res["metrics"],
        "forecast_metrics": fc_res["metrics"],
        "forecasts": fc_res["forecasts"],
    }
    MODEL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return bundle


def load_or_train_models(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Load persisted ML bundle or train from scratch if absent."""
    if MODEL_BUNDLE_PATH.exists():
        return joblib.load(MODEL_BUNDLE_PATH)
    return train_and_save_models(df)


def predict_single_customer(
    bundle: dict[str, Any],
    recency: float,
    frequency: float,
    monetary: float,
    avg_order_value: float | None = None,
    distinct_products: float = 10.0,
) -> dict[str, Any]:
    """Run live ML inference for a customer profile."""
    aov = avg_order_value if avg_order_value and avg_order_value > 0 else monetary / max(frequency, 1.0)
    row = np.array([[recency, frequency, monetary, aov, distinct_products]], dtype=float)

    clf = bundle["classifier"]
    prob = float(clf.predict_proba(row)[0, 1] * 100) if len(clf.classes_) > 1 else 50.0

    row_log = np.log1p(np.clip(row, a_min=0, a_max=None))
    row_scaled = bundle["seg_scaler"].transform(row_log)
    cluster_id = int(bundle["kmeans"].predict(row_scaled)[0])
    segment = bundle["cluster_to_name"].get(cluster_id, "Potential Loyalists")

    if prob >= 65:
        churn_risk = "Low"
    elif prob >= 35:
        churn_risk = "Medium"
    else:
        churn_risk = "High"

    return {
        "repeatProbability": round(prob, 1),
        "churnRisk": churn_risk,
        "segment": segment,
        "segmentDescription": SEGMENT_DESCRIPTIONS.get(segment, ""),
        "recommendedAction": SEGMENT_ACTIONS.get(segment, ""),
        "inputs": {
            "recency": recency,
            "frequency": frequency,
            "monetary": monetary,
            "avgOrderValue": round(aov, 2),
            "distinctProducts": distinct_products,
        },
    }


if __name__ == "__main__":
    bundle = train_and_save_models()
    print("Silhouette Score:", bundle["silhouette_score"])
    print("Classifier Metrics:", json.dumps(bundle["classifier_metrics"], indent=2))
    print("Forecast Metrics:", json.dumps(bundle["forecast_metrics"], indent=2))
    print("3-Month Forecast:", json.dumps(bundle["forecasts"], indent=2))
    sample_pred = predict_single_customer(bundle, recency=14, frequency=6, monetary=1850.0, distinct_products=28)
    print("Sample Prediction:", json.dumps(sample_pred, indent=2))
