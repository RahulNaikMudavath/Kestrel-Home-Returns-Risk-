"""Integration tests for FastAPI /health, /catalog, and /predict endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_catalog() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_ready"] is True
    assert body["external_api_key_required"] is False

    c = client.get("/catalog")
    assert c.status_code == 200
    assert len(c.json()["products"]) == 21

    ui = client.get("/")
    assert ui.status_code == 200
    assert "Kestrel Home" in ui.text


def test_predict_high_risk_vs_low_risk_and_shield_guardrail() -> None:
    high_non_shield = {
        "order_id": "API-TEST-1",
        "sku": "KH-RV-03",
        "sales_channel": "marketplace",
        "payment_mode": "cod",
        "discount_pct": 25.0,
        "qty": 1,
        "promised_delivery_days": 9,
        "delivery_pincode": "440001",
        "is_gift": "Y",
        "customer_prior_orders": 2,
        "customer_prior_returns": 2,
        "city": "Aurangabad",
        "shield_member": "N",
    }
    r1 = client.post("/predict", json=high_non_shield)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["return_probability"] > 0.45
    # High-value SKU (KH-RV-03 ~Rs 22k): Rs 45 call beats losing 12% hold-cancellation margin (~Rs 668)
    assert d1["recommended_action"] == "PRE_DISPATCH_CALL"
    assert len(d1["reasons"]) >= 1

    # Lower-value extreme-risk non-Shield order triggers HOLD_AND_VERIFY
    low_val_extreme = {**high_non_shield, "order_id": "API-TEST-HOLD", "sku": "KH-RH-01", "discount_pct": 30.0}
    r_hold = client.post("/predict", json=low_val_extreme)
    assert r_hold.status_code == 200
    d_hold = r_hold.json()
    assert d_hold["return_probability"] > 0.45
    assert d_hold["recommended_action"] == "HOLD_AND_VERIFY"

    # Same high-risk profile for Shield member must NOT auto-hold
    high_shield = {**high_non_shield, "order_id": "API-TEST-2", "shield_member": "Y"}
    r2 = client.post("/predict", json=high_shield)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["shield_protected"] is True
    assert d2["recommended_action"] == "PRE_DISPATCH_CALL"

    low_risk = {
        "order_id": "API-TEST-3",
        "sku": "KH-CF-01",
        "sales_channel": "app",
        "payment_mode": "prepaid_upi",
        "discount_pct": 0.0,
        "qty": 1,
        "promised_delivery_days": 2,
        "delivery_pincode": "600001",
        "is_gift": "N",
        "customer_prior_orders": 2,
        "customer_prior_returns": 0,
        "city": "Chennai",
        "shield_member": "N",
    }
    r3 = client.post("/predict", json=low_risk)
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["return_probability"] < 0.15
    assert d3["recommended_action"] == "SHIP_NORMALLY"


def test_predict_validation_errors() -> None:
    r_bad_sku = client.post("/predict", json={"sku": "INVALID-SKU"})
    assert r_bad_sku.status_code == 422

    r_bad_hist = client.post(
        "/predict",
        json={"sku": "KH-AF-01", "customer_prior_orders": 1, "customer_prior_returns": 3},
    )
    assert r_bad_hist.status_code == 422
