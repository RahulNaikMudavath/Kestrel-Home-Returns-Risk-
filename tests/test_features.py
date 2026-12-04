"""Unit tests for leakage-free feature engineering and data cleaning."""

from __future__ import annotations

import pandas as pd
from src.features import ALL_MODEL_FEATURES, LEAKAGE_COLUMNS, build_features, deduplicate_orders, enrich_with_reference_tables


def test_deduplicate_prefers_crm() -> None:
    df = pd.DataFrame(
        [
            {"order_id": "KO1", "source": "partner_feed", "returned": 1},
            {"order_id": "KO1", "source": "crm", "returned": 1},
            {"order_id": "KO2", "source": "crm", "returned": 0},
        ]
    )
    out = deduplicate_orders(df)
    assert len(out) == 2
    assert out.loc[out["order_id"] == "KO1", "source"].iloc[0] == "crm"


def test_october_paise_normalization_and_no_leakage() -> None:
    row = pd.DataFrame(
        [
            {
                "order_id": "KO999",
                "order_placed_at": "2025-10-15 14:30",
                "customer_id": "KC1",
                "sku": "KH-RV-01",
                "sales_channel": "app",
                "payment_mode": "cod",
                "discount_pct": 10,
                "qty": 1,
                "order_value_inr": 1583910.0,  # 100x bug: 17599 * 0.9 = 15839.10
                "promised_delivery_days": 8,
                "delivery_pincode": "000000",
                "is_gift": "Y",
                "customer_prior_orders": 2,
                "customer_prior_returns": 1,
                "delivery_note": "Call before delivery",
                "last_service_event_type": "REVERSE_PICKUP",
                "pickup_scheduled_at": "2025-10-20 10:00",
                "source": "crm",
                "city": "Pune",
                "shield_member": "Y",
            }
        ]
    )
    enriched = enrich_with_reference_tables(row)
    feats = build_features(enriched)

    assert list(feats.columns) == ALL_MODEL_FEATURES
    for leak in LEAKAGE_COLUMNS:
        assert leak not in feats.columns
    assert abs(feats["clean_order_value_inr"].iloc[0] - 15839.10) < 1e-3
    assert feats["is_zero_pincode"].iloc[0] == 1.0
    assert feats["is_cod"].iloc[0] == 1.0
    assert feats["shield_flag"].iloc[0] == 1.0
    assert feats["note_call_before"].iloc[0] == 1.0
    assert feats.isna().sum().sum() == 0
