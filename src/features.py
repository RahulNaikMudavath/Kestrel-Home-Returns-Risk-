"""Leakage-free pre-dispatch feature engineering and temporal split utilities."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.catalog import CITY_TO_STATE, KNOWN_PIN_PREFIXES, METRO_PIN_PREFIXES, PRODUCTS_CATALOG

# Columns that represent post-dispatch outcomes or export-time leakage; NEVER use as features.
LEAKAGE_COLUMNS = ("last_service_event_type", "pickup_scheduled_at", "source")

NUMERIC_FEATURES = [
    "discount_pct",
    "qty",
    "clean_order_value_inr",
    "log_order_value",
    "discount_amount_inr",
    "unit_net_price_inr",
    "list_price_inr",
    "warranty_months",
    "days_since_launch",
    "promised_delivery_days",
    "is_gift_flag",
    "shield_flag",
    "customer_prior_orders",
    "customer_prior_returns",
    "customer_prior_kept",
    "prior_return_rate",
    "smoothed_prior_return_rate",
    "is_first_order",
    "has_prior_return",
    "customer_tenure_days",
    "signup_after_order",
    "is_zero_pincode",
    "is_metro_pin",
    "is_cod",
    "is_marketplace",
    "is_partner_outlet",
    "high_discount_flag",
    "long_delivery_flag",
    "cod_x_log_value",
    "cod_x_promised_days",
    "shield_x_cod",
    "order_hour",
    "order_dow",
    "is_weekend",
    "order_month_num",
    "has_delivery_note",
    "note_len",
    "note_call_before",
    "note_whatsapp_only",
    "note_fragile",
    "note_security",
    "note_neighbour",
    "note_office",
    "note_no_lift",
    "note_landmark",
    "note_time_slot",
]

CATEGORICAL_FEATURES = [
    "sku",
    "family",
    "sku_tier",
    "sales_channel",
    "payment_mode",
    "city",
    "state",
    "pin_prefix3",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_DISPLAY_LABELS = {
    "payment_mode": "Payment Mode",
    "is_cod": "Cash on Delivery (COD)",
    "cod_x_promised_days": "COD with Long Delivery Window",
    "cod_x_log_value": "COD on High-Value Order",
    "shield_flag": "Kestrel Shield Membership",
    "shield_x_cod": "Shield Member Paying via COD",
    "family": "Product Family",
    "sku": "Product SKU",
    "sku_tier": "Product Tier",
    "list_price_inr": "List Price (INR)",
    "clean_order_value_inr": "Order Value (INR)",
    "log_order_value": "Order Value Scale",
    "unit_net_price_inr": "Unit Net Price (INR)",
    "warranty_months": "Warranty Duration",
    "promised_delivery_days": "Promised Delivery Days",
    "long_delivery_flag": "Long Delivery Window (>=7 days)",
    "discount_pct": "Checkout Discount (%)",
    "high_discount_flag": "Heavy Discount (>=20%)",
    "discount_amount_inr": "Discount Amount (INR)",
    "customer_prior_returns": "Customer Prior Returns",
    "customer_prior_orders": "Customer Prior Orders",
    "customer_prior_kept": "Customer Prior Kept Orders",
    "prior_return_rate": "Customer Historical Return Rate",
    "smoothed_prior_return_rate": "Customer Return Propensity",
    "has_prior_return": "Has Prior Return History",
    "is_first_order": "First-Time Customer",
    "sales_channel": "Sales Channel",
    "is_marketplace": "Marketplace Channel",
    "is_partner_outlet": "Partner Outlet Channel",
    "is_gift_flag": "Gift Order",
    "city": "Customer City",
    "state": "Customer State",
    "pin_prefix3": "Delivery Pincode Region",
    "is_metro_pin": "Metro Pincode",
    "is_zero_pincode": "Walk-In / Default Pincode (000000)",
    "customer_tenure_days": "Customer Tenure",
    "days_since_launch": "Product Age Since Launch",
    "has_delivery_note": "Delivery Note Provided",
    "note_call_before": "Note: Call Before Delivery",
    "note_fragile": "Note: Fragile Handling",
}


def resolve_pack_file(root: Path, suffix: str) -> Path:
    matches = sorted(root.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"Could not find *{suffix} in {root}")
    return matches[0]


def deduplicate_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Remove partner_feed re-imports, keeping canonical crm records."""
    if "source" not in df.columns:
        return df.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)
    rank = {"crm": 0, "partner_feed": 1}
    return (
        df.assign(_src_rank=df["source"].map(rank).fillna(2))
        .sort_values(["order_id", "_src_rank"])
        .drop_duplicates(subset=["order_id"], keep="first")
        .drop(columns=["_src_rank"])
        .reset_index(drop=True)
    )


def enrich_with_reference_tables(
    orders_df: pd.DataFrame,
    customers_df: pd.DataFrame | None = None,
    products_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach customer & product attributes safely, with static catalog fallback."""
    df = orders_df.copy()

    if products_df is not None:
        prod_cols = ["sku", "family", "model_name", "list_price_inr", "warranty_months", "launch_date"]
        missing_prod = [c for c in prod_cols if c != "sku" and c not in df.columns]
        if missing_prod:
            df = df.merge(products_df[prod_cols], on="sku", how="left")
    else:
        for col in ("family", "model_name", "list_price_inr", "warranty_months", "launch_date"):
            if col not in df.columns:
                df[col] = df["sku"].map(lambda s: PRODUCTS_CATALOG.get(str(s), {}).get(col))

    if customers_df is not None:
        cust_cols = ["customer_id", "city", "state", "signup_date", "shield_member"]
        missing_cust = [c for c in cust_cols if c != "customer_id" and c not in df.columns]
        if missing_cust and "customer_id" in df.columns:
            df = df.merge(customers_df[cust_cols], on="customer_id", how="left")

    # Clean defaults when scoring single unseen API payloads
    df["family"] = df.get("family", pd.Series("Unknown", index=df.index)).fillna("Unknown")
    df["model_name"] = df.get("model_name", pd.Series("Unknown", index=df.index)).fillna("Unknown")
    df["list_price_inr"] = pd.to_numeric(df.get("list_price_inr", 5000.0), errors="coerce").fillna(5000.0)
    df["warranty_months"] = pd.to_numeric(df.get("warranty_months", 12), errors="coerce").fillna(12.0)
    df["launch_date"] = df.get("launch_date", pd.Series("2024-01-01", index=df.index)).fillna("2024-01-01")
    df["city"] = df.get("city", pd.Series("Pune", index=df.index)).fillna("Pune")
    if "state" not in df.columns or df["state"].isna().any():
        inferred_state = df["city"].map(CITY_TO_STATE).fillna("MH")
        df["state"] = df["state"].fillna(inferred_state) if "state" in df.columns else inferred_state
    df["shield_member"] = df.get("shield_member", pd.Series("N", index=df.index)).fillna("N")
    df["signup_date"] = df.get("signup_date", pd.Series("2024-01-01", index=df.index)).fillna("2024-01-01")
    return df


def build_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Transform raw/enriched order rows into strictly pre-dispatch model features."""
    df = df_in.copy()

    # Drop leakage columns if present
    for col in LEAKAGE_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Timestamps
    placed_dt = pd.to_datetime(df.get("order_placed_at", pd.Timestamp("2026-07-01 12:00")), errors="coerce")
    placed_dt = placed_dt.fillna(pd.Timestamp("2026-07-01 12:00"))
    signup_dt = pd.to_datetime(df["signup_date"], errors="coerce").fillna(placed_dt)
    launch_dt = pd.to_datetime(df["launch_date"], errors="coerce").fillna(pd.Timestamp("2024-01-01"))

    # Basic numerics
    discount_pct = pd.to_numeric(df["discount_pct"], errors="coerce").fillna(0.0).clip(0.0, 90.0)
    qty = pd.to_numeric(df["qty"], errors="coerce").fillna(1.0).clip(lower=1.0)
    list_price = pd.to_numeric(df["list_price_inr"], errors="coerce").fillna(5000.0).clip(lower=1.0)
    expected_value = list_price * qty * (1.0 - discount_pct / 100.0)

    raw_order_val = pd.to_numeric(df.get("order_value_inr", expected_value), errors="coerce").fillna(expected_value)
    # Fix October gateway paise bug (values stored at 100x rupee value)
    clean_order_val = np.where(
        raw_order_val / np.maximum(expected_value, 1.0) > 50.0,
        raw_order_val / 100.0,
        raw_order_val,
    )

    promised_days = pd.to_numeric(df["promised_delivery_days"], errors="coerce").fillna(5.0).clip(lower=1.0)
    prior_orders = pd.to_numeric(df["customer_prior_orders"], errors="coerce").fillna(0.0).clip(lower=0.0)
    prior_returns = pd.to_numeric(df["customer_prior_returns"], errors="coerce").fillna(0.0).clip(lower=0.0)
    prior_returns = np.minimum(prior_returns, prior_orders)

    pin_str = df["delivery_pincode"].fillna("000000").astype(str).str.strip().str.zfill(6)
    pin_prefix3 = pin_str.str[:3].where(pin_str.str[:3].isin(KNOWN_PIN_PREFIXES), "other")

    is_gift_flag = (df["is_gift"].astype(str).str.upper() == "Y").astype(float)
    shield_flag = (df["shield_member"].astype(str).str.upper() == "Y").astype(float)
    is_cod = (df["payment_mode"].astype(str).str.lower() == "cod").astype(float)
    is_marketplace = (df["sales_channel"].astype(str).str.lower() == "marketplace").astype(float)
    is_partner_outlet = (df["sales_channel"].astype(str).str.lower() == "partner_outlet").astype(float)

    notes = df["delivery_note"].fillna("").astype(str)
    notes_lower = notes.str.lower()

    raw_tenure = (placed_dt - signup_dt).dt.days.astype(float)

    feat = pd.DataFrame(index=df.index)
    feat["discount_pct"] = discount_pct
    feat["qty"] = qty
    feat["clean_order_value_inr"] = clean_order_val
    feat["log_order_value"] = np.log1p(np.maximum(clean_order_val, 0.0))
    feat["discount_amount_inr"] = np.maximum(list_price * qty - clean_order_val, 0.0)
    feat["unit_net_price_inr"] = clean_order_val / qty
    feat["list_price_inr"] = list_price
    feat["warranty_months"] = pd.to_numeric(df["warranty_months"], errors="coerce").fillna(12.0)
    feat["days_since_launch"] = np.maximum((placed_dt - launch_dt).dt.days.astype(float), 0.0)
    feat["promised_delivery_days"] = promised_days
    feat["is_gift_flag"] = is_gift_flag
    feat["shield_flag"] = shield_flag
    feat["customer_prior_orders"] = prior_orders
    feat["customer_prior_returns"] = prior_returns
    feat["customer_prior_kept"] = np.maximum(prior_orders - prior_returns, 0.0)
    feat["prior_return_rate"] = np.where(prior_orders > 0, prior_returns / np.maximum(prior_orders, 1.0), 0.0)
    feat["smoothed_prior_return_rate"] = (prior_returns + 0.114 * 3.0) / (prior_orders + 3.0)
    feat["is_first_order"] = (prior_orders == 0).astype(float)
    feat["has_prior_return"] = (prior_returns > 0).astype(float)
    feat["customer_tenure_days"] = np.maximum(raw_tenure, 0.0)
    feat["signup_after_order"] = (raw_tenure < 0).astype(float)
    feat["is_zero_pincode"] = (pin_str == "000000").astype(float)
    feat["is_metro_pin"] = pin_prefix3.isin(METRO_PIN_PREFIXES).astype(float)
    feat["is_cod"] = is_cod
    feat["is_marketplace"] = is_marketplace
    feat["is_partner_outlet"] = is_partner_outlet
    feat["high_discount_flag"] = (discount_pct >= 20.0).astype(float)
    feat["long_delivery_flag"] = (promised_days >= 7.0).astype(float)
    feat["cod_x_log_value"] = is_cod * feat["log_order_value"]
    feat["cod_x_promised_days"] = is_cod * promised_days
    feat["shield_x_cod"] = shield_flag * is_cod
    feat["order_hour"] = placed_dt.dt.hour.astype(float)
    feat["order_dow"] = placed_dt.dt.dayofweek.astype(float)
    feat["is_weekend"] = (placed_dt.dt.dayofweek >= 5).astype(float)
    feat["order_month_num"] = placed_dt.dt.month.astype(float)
    feat["has_delivery_note"] = (notes.str.strip().str.len() > 0).astype(float)
    feat["note_len"] = notes.str.strip().str.len().astype(float)
    feat["note_call_before"] = notes_lower.str.contains("call before", regex=False).astype(float)
    feat["note_whatsapp_only"] = notes_lower.str.contains("whatsapp", regex=False).astype(float)
    feat["note_fragile"] = notes_lower.str.contains("fragile", regex=False).astype(float)
    feat["note_security"] = notes_lower.str.contains("security", regex=False).astype(float)
    feat["note_neighbour"] = notes_lower.str.contains("neighbour", regex=False).astype(float)
    feat["note_office"] = notes_lower.str.contains("office", regex=False).astype(float)
    feat["note_no_lift"] = notes_lower.str.contains("no lift", regex=False).astype(float)
    feat["note_landmark"] = notes_lower.str.contains("landmark", regex=False).astype(float)
    feat["note_time_slot"] = (
        notes_lower.str.contains("after 6", regex=False) | notes_lower.str.contains("morning", regex=False)
    ).astype(float)

    # Categoricals
    feat["sku"] = df["sku"].astype(str)
    feat["family"] = df["family"].astype(str)
    feat["sku_tier"] = df["model_name"].astype(str).str.split().str[-1]
    feat["sales_channel"] = df["sales_channel"].astype(str)
    feat["payment_mode"] = df["payment_mode"].astype(str)
    feat["city"] = df["city"].astype(str)
    feat["state"] = df["state"].astype(str)
    feat["pin_prefix3"] = pin_prefix3

    return feat[ALL_MODEL_FEATURES]


def load_clean_datasets(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, deduplicate train, and enrich train & test with customer/product metadata."""
    train_raw = pd.read_csv(resolve_pack_file(root, "train.csv"), dtype={"delivery_pincode": str})
    test_raw = pd.read_csv(resolve_pack_file(root, "test_unlabelled.csv"), dtype={"delivery_pincode": str})
    customers = pd.read_csv(resolve_pack_file(root, "customers.csv"))
    products = pd.read_csv(resolve_pack_file(root, "products.csv"))

    train_dedup = deduplicate_orders(train_raw)
    train_enriched = enrich_with_reference_tables(train_dedup, customers, products)
    test_enriched = enrich_with_reference_tables(test_raw, customers, products)
    return train_enriched, test_enriched, customers, products


def make_temporal_split(
    train_df: pd.DataFrame, val_start: str = "2026-04-01"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological holdout mirroring the 3-month future horizon of test_unlabelled.csv."""
    dt = pd.to_datetime(train_df["order_placed_at"])
    cutoff = pd.Timestamp(val_start)
    tr = train_df[dt < cutoff].reset_index(drop=True)
    va = train_df[dt >= cutoff].reset_index(drop=True)
    return tr, va
