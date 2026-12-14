"""Automated API and ML pipeline tests for ShopSmart Dashboard."""

from fastapi.testclient import TestClient
from app import app


def test_health_and_dashboard():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["transactions"] > 300_000
        assert body["customers"] > 4_000
        assert body["modelsLoaded"] is True

        dash = client.get("/api/dashboard?period=6m&currency=GBP")
        assert dash.status_code == 200
        d = dash.json()
        assert d["kpis"]["totalCustomers"] > 0
        assert d["kpis"]["totalOrders"] > 0
        assert len(d["monthlySales"]) >= 6
        assert len(d["categoryPreferences"]) == 4
        assert len(d["shoppingTrends"]) >= 6
        assert d["mostPopularCategory"]["sharePct"] > 0


def test_sales_customers_products_and_prediction():
    with TestClient(app) as client:
        sales = client.get("/api/sales?currency=INR").json()
        assert len(sales["byCountry"]) > 0
        assert len(sales["forecasts"]) == 3

        cust = client.get("/api/customers?limit=10").json()
        assert cust["total"] > 4_000
        assert len(cust["profiles"]) == 4
        assert cust["classifierMetrics"]["rocAuc"] > 0.65

        pred = client.post(
            "/api/predict/customer",
            json={"recency": 12, "frequency": 8, "monetary": 2400.0, "distinct_products": 30},
        )
        assert pred.status_code == 200
        p = pred.json()
        assert 0 <= p["repeatProbability"] <= 100
        assert p["segment"] in {
            "Champions",
            "Loyal Customers",
            "Potential Loyalists",
            "At-Risk / Hibernating",
        }

        prods = client.get("/api/products?limit=10").json()
        assert len(prods["products"]) == 10

        csv_res = client.get("/api/reports/export?report_type=customers")
        assert csv_res.status_code == 200
        assert "CustomerID" in csv_res.text
