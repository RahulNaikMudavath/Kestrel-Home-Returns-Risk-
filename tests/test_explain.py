"""Tests for plain-English order risk explanations."""

from __future__ import annotations

from pathlib import Path
import joblib
import pytest

from src.explain import explain_order


def test_explain_order_high_vs_low_risk() -> None:
    bundle_path = Path(__file__).resolve().parent.parent / "artifacts" / "model_bundle.joblib"
    if not bundle_path.exists():
        pytest.skip("Model bundle not trained yet")

    bundle = joblib.load(bundle_path)
    model = bundle["model"]

    risky = {
        "order_id": "TEST-HIGH",
        "order_placed_at": "2026-07-15 21:00",
        "sku": "KH-RV-03",
        "sales_channel": "marketplace",
        "payment_mode": "cod",
        "discount_pct": 28,
        "qty": 1,
        "promised_delivery_days": 9,
        "delivery_pincode": "440001",
        "is_gift": "Y",
        "customer_prior_orders": 2,
        "customer_prior_returns": 2,
        "delivery_note": "Call before delivery",
        "city": "Aurangabad",
        "state": "MH",
        "shield_member": "N",
    }
    safe = {
        "order_id": "TEST-LOW",
        "order_placed_at": "2026-07-15 11:00",
        "sku": "KH-CF-01",
        "sales_channel": "app",
        "payment_mode": "prepaid_upi",
        "discount_pct": 2,
        "qty": 1,
        "promised_delivery_days": 2,
        "delivery_pincode": "600001",
        "is_gift": "N",
        "customer_prior_orders": 3,
        "customer_prior_returns": 0,
        "delivery_note": "",
        "city": "Chennai",
        "state": "TN",
        "shield_member": "N",
    }

    res_high = explain_order(model, risky)
    res_low = explain_order(model, safe)

    assert res_high["return_probability"] > res_low["return_probability"] + 0.30
    assert len(res_high["drivers"]) > 0
    assert all("summary_text" in d for d in res_high["drivers"])
