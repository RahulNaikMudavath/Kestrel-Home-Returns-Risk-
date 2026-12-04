"""Comprehensive EDA and data quality audit for Kestrel Home Returns Risk."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def resolve_pack_file(suffix: str) -> Path:
    """Locate a data pack file by suffix in the workspace root."""
    matches = sorted(ROOT.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"Could not find *{suffix} in {ROOT}")
    return matches[0]


def run_audit() -> dict:
    train = pd.read_csv(resolve_pack_file("train.csv"), dtype={"delivery_pincode": str})
    test = pd.read_csv(resolve_pack_file("test_unlabelled.csv"), dtype={"delivery_pincode": str})
    customers = pd.read_csv(resolve_pack_file("customers.csv"))
    products = pd.read_csv(resolve_pack_file("products.csv"))

    for df in (train, test):
        df["order_placed_dt"] = pd.to_datetime(df["order_placed_at"])
        df["order_month"] = df["order_placed_dt"].dt.to_period("M").astype(str)

    train_m = train.merge(customers, on="customer_id", how="left").merge(products, on="sku", how="left")
    test_m = test.merge(customers, on="customer_id", how="left").merge(products, on="sku", how="left")

    summary: dict = {}
    summary["shapes"] = {
        "train": list(train.shape),
        "test": list(test.shape),
        "customers": list(customers.shape),
        "products": list(products.shape),
    }
    summary["date_ranges"] = {
        "train_min": str(train["order_placed_dt"].min()),
        "train_max": str(train["order_placed_dt"].max()),
        "test_min": str(test["order_placed_dt"].min()),
        "test_max": str(test["order_placed_dt"].max()),
    }
    summary["missing_counts"] = {
        "train": train.isna().sum().to_dict(),
        "test": test.isna().sum().to_dict(),
        "customers": customers.isna().sum().to_dict(),
        "products": products.isna().sum().to_dict(),
    }
    summary["target_rate_raw"] = float(train["returned"].mean())
    summary["target_counts_raw"] = train["returned"].value_counts().to_dict()

    # 1. Duplicate audit (order_id vs business-key duplicates from partner_feed)
    dup_cols = ["order_placed_at", "customer_id", "sku", "qty", "payment_mode"]
    summary["duplicates"] = {
        "train_dup_order_id": int(train["order_id"].duplicated().sum()),
        "test_dup_order_id": int(test["order_id"].duplicated().sum()),
        "train_dup_business_key": int(train.duplicated(subset=dup_cols, keep=False).sum()),
        "test_dup_business_key": int(test.duplicated(subset=dup_cols, keep=False).sum()),
        "train_source_counts": train["source"].value_counts().to_dict(),
        "test_source_counts": test["source"].value_counts().to_dict(),
    }

    # Check if customer+sku+same-day or exact timestamp duplicates differ in target or source
    dup_groups = train[train.duplicated(subset=["customer_id", "sku", "order_placed_at"], keep=False)]
    if len(dup_groups) > 0:
        g_stats = dup_groups.groupby(["customer_id", "sku", "order_placed_at"])["returned"].nunique()
        summary["duplicates"]["train_exact_ts_dup_rows"] = int(len(dup_groups))
        summary["duplicates"]["train_exact_ts_dup_groups"] = int(len(g_stats))
        summary["duplicates"]["train_exact_ts_target_conflicts"] = int((g_stats > 1).sum())
        summary["duplicates"]["train_exact_ts_sources"] = dup_groups["source"].value_counts().to_dict()

    # Also check partner_outlet orders that appear within +/- 24 hours for same customer+sku
    po_train = train[train["sales_channel"] == "partner_outlet"].copy()
    po_dups = po_train[po_train.duplicated(subset=["customer_id", "sku"], keep=False)].sort_values(
        ["customer_id", "sku", "order_placed_dt"]
    )
    if len(po_dups) > 0:
        po_dups["dt_diff_hours"] = po_dups.groupby(["customer_id", "sku"])["order_placed_dt"].diff().dt.total_seconds() / 3600.0
        summary["duplicates"]["partner_outlet_same_cust_sku_within_1h"] = int((po_dups["dt_diff_hours"] <= 1.0).sum())
        summary["duplicates"]["partner_outlet_same_cust_sku_within_24h"] = int((po_dups["dt_diff_hours"] <= 24.0).sum())

    # 2. Leakage audit: last_service_event_type & pickup_scheduled_at
    svc_train = (
        train.groupby("last_service_event_type", dropna=False)
        .agg(count=("returned", "size"), return_rate=("returned", "mean"))
        .to_dict(orient="index")
    )
    svc_test = test["last_service_event_type"].value_counts(dropna=False).to_dict()
    summary["leakage_audit"] = {
        "train_service_event_vs_return": svc_train,
        "test_service_event_counts": svc_test,
        "train_pickup_non_null": int(train["pickup_scheduled_at"].notna().sum()),
        "train_pickup_non_null_return_rate": float(
            train.loc[train["pickup_scheduled_at"].notna(), "returned"].mean()
        )
        if train["pickup_scheduled_at"].notna().any()
        else None,
        "test_pickup_non_null": int(test["pickup_scheduled_at"].notna().sum()),
    }

    # Check pickup_scheduled_at vs order_placed_at delta (UTC vs IST check!)
    pk = train[train["pickup_scheduled_at"].notna()].copy()
    pk["pickup_dt"] = pd.to_datetime(pk["pickup_scheduled_at"])
    pk["hours_to_pickup"] = (pk["pickup_dt"] - pk["order_placed_dt"]).dt.total_seconds() / 3600.0
    pk["pre_oct_2025"] = pk["order_placed_dt"] < pd.Timestamp("2025-10-01")
    summary["leakage_audit"]["pickup_hours_stats_pre_oct"] = (
        pk.loc[pk["pre_oct_2025"], "hours_to_pickup"].describe().to_dict()
        if pk["pre_oct_2025"].any()
        else {}
    )
    summary["leakage_audit"]["pickup_hours_stats_post_oct"] = (
        pk.loc[~pk["pre_oct_2025"], "hours_to_pickup"].describe().to_dict()
        if (~pk["pre_oct_2025"]).any()
        else {}
    )

    # 3. Payment gateway / order_value_inr audit
    for name, df_m in (("train", train_m), ("test", test_m)):
        df_m["expected_value_inr"] = df_m["list_price_inr"] * df_m["qty"] * (1.0 - df_m["discount_pct"] / 100.0)
        df_m["value_ratio"] = df_m["order_value_inr"] / df_m["expected_value_inr"].replace(0, np.nan)
        ratio_by_month = (
            df_m.groupby("order_month")["value_ratio"]
            .agg(["count", "min", "median", "max"])
            .round(4)
            .to_dict(orient="index")
        )
        anomalies = df_m[(df_m["value_ratio"] < 0.98) | (df_m["value_ratio"] > 1.02)]
        summary[f"{name}_payment_audit"] = {
            "anomaly_count": int(len(anomalies)),
            "anomaly_months": anomalies["order_month"].value_counts().to_dict(),
            "anomaly_ratio_examples": anomalies[["order_month", "order_value_inr", "expected_value_inr", "value_ratio"]]
            .head(5)
            .to_dict(orient="records"),
            "ratio_by_month": ratio_by_month,
        }

    # 4. Monthly trends & segments
    monthly = (
        train_m.groupby("order_month")
        .agg(
            orders=("returned", "size"),
            return_rate=("returned", "mean"),
            shield_share=("shield_member", lambda s: (s == "Y").mean()),
        )
        .round(4)
        .to_dict(orient="index")
    )
    summary["monthly_train"] = monthly
    summary["monthly_test_counts"] = test_m["order_month"].value_counts().sort_index().to_dict()

    for col in ["sales_channel", "payment_mode", "shield_member", "family", "is_gift", "source"]:
        summary[f"segment_{col}"] = (
            train_m.groupby(col)
            .agg(orders=("returned", "size"), return_rate=("returned", "mean"))
            .round(4)
            .to_dict(orient="index")
        )

    # 5. Pincode 000000 & customer overlap
    summary["pincode_audit"] = {
        "train_zero_pincode": int((train["delivery_pincode"] == "000000").sum()),
        "train_zero_pincode_return_rate": float(train.loc[train["delivery_pincode"] == "000000", "returned"].mean()),
        "test_zero_pincode": int((test["delivery_pincode"] == "000000").sum()),
        "test_customer_overlap_with_train": int(test["customer_id"].isin(set(train["customer_id"])).sum()),
        "test_unique_customers": int(test["customer_id"].nunique()),
        "test_returning_customers_overlap": int(
            test.loc[test["customer_id"].isin(set(train["customer_id"])), "customer_id"].nunique()
        ),
    }

    # 6. Delivery note patterns
    notes = train_m["delivery_note"].fillna("<EMPTY>")
    top_notes = (
        train_m.assign(note_clean=notes)
        .groupby("note_clean")
        .agg(orders=("returned", "size"), return_rate=("returned", "mean"))
        .sort_values("orders", ascending=False)
        .head(20)
        .round(4)
        .to_dict(orient="index")
    )
    summary["top_delivery_notes"] = top_notes

    # 7. Customer prior return rate
    train_m["prior_ret_rate"] = np.where(
        train_m["customer_prior_orders"] > 0,
        train_m["customer_prior_returns"] / train_m["customer_prior_orders"],
        -1.0,
    )
    bins = [-2, -0.01, 0.0, 0.25, 0.5, 1.01]
    labels = ["no_prior_orders", "0%", "1-25%", "26-50%", ">50%"]
    train_m["prior_ret_bin"] = pd.cut(train_m["prior_ret_rate"], bins=bins, labels=labels)
    summary["prior_return_bins"] = (
        train_m.groupby("prior_ret_bin", observed=False)
        .agg(orders=("returned", "size"), return_rate=("returned", "mean"))
        .round(4)
        .to_dict(orient="index")
    )

    out_dir = ROOT / "artifacts"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    run_audit()
