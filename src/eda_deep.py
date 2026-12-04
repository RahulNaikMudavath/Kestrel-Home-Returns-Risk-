"""Deep EDA: deduplicated return drivers, numerical relationships, text & geo checks, and plots."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def resolve_pack_file(suffix: str) -> Path:
    matches = sorted(ROOT.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"Could not find *{suffix} in {ROOT}")
    return matches[0]


def main() -> None:
    train_raw = pd.read_csv(resolve_pack_file("train.csv"), dtype={"delivery_pincode": str})
    test = pd.read_csv(resolve_pack_file("test_unlabelled.csv"), dtype={"delivery_pincode": str})
    customers = pd.read_csv(resolve_pack_file("customers.csv"))
    products = pd.read_csv(resolve_pack_file("products.csv"))

    # Deduplicate train: prefer crm over partner_feed
    source_rank = {"crm": 0, "partner_feed": 1}
    train = (
        train_raw.assign(_src_rank=train_raw["source"].map(source_rank).fillna(2))
        .sort_values(["order_id", "_src_rank"])
        .drop_duplicates(subset=["order_id"], keep="first")
        .drop(columns=["_src_rank"])
        .reset_index(drop=True)
    )

    for df in (train, test):
        df["order_placed_dt"] = pd.to_datetime(df["order_placed_at"])
        df["order_hour"] = df["order_placed_dt"].dt.hour
        df["order_dow"] = df["order_placed_dt"].dt.dayofweek
        df["order_month"] = df["order_placed_dt"].dt.to_period("M").astype(str)

    train_m = train.merge(customers, on="customer_id", how="left").merge(products, on="sku", how="left")
    test_m = test.merge(customers, on="customer_id", how="left").merge(products, on="sku", how="left")

    # Fix October paise bug for analysis
    for df_m in (train_m, test_m):
        expected_val = df_m["list_price_inr"] * df_m["qty"] * (1.0 - df_m["discount_pct"] / 100.0)
        df_m["expected_value_inr"] = expected_val
        df_m["clean_order_value_inr"] = np.where(
            df_m["order_value_inr"] / expected_val.replace(0, np.nan) > 50.0,
            df_m["order_value_inr"] / 100.0,
            df_m["order_value_inr"],
        )
        df_m["signup_dt"] = pd.to_datetime(df_m["signup_date"])
        df_m["launch_dt"] = pd.to_datetime(df_m["launch_date"])
        df_m["customer_tenure_days"] = (df_m["order_placed_dt"] - df_m["signup_dt"]).dt.days
        df_m["days_since_launch"] = (df_m["order_placed_dt"] - df_m["launch_dt"]).dt.days
        df_m["sku_tier"] = df_m["model_name"].str.split().str[-1]
        df_m["pin_prefix3"] = df_m["delivery_pincode"].str[:3]
        df_m["is_zero_pin"] = (df_m["delivery_pincode"] == "000000").astype(int)

    deep: dict = {
        "dedup_train_rows": int(len(train_m)),
        "dedup_target_rate": float(train_m["returned"].mean()),
        "dedup_target_counts": train_m["returned"].value_counts().to_dict(),
    }

    # Test INSTALL_BOOKED breakdown by family
    deep["test_install_booked_by_family"] = (
        test_m.groupby("family")["last_service_event_type"]
        .value_counts()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )

    # Discount, qty, promised_delivery_days, hour, sku_tier, state, city
    train_m["discount_bin"] = pd.cut(train_m["discount_pct"], bins=[-1, 5, 15, 25, 100])
    train_m["promised_bin"] = pd.cut(train_m["promised_delivery_days"], bins=[0, 3, 5, 7, 20])
    train_m["hour_bin"] = pd.cut(train_m["order_hour"], bins=[-1, 5, 11, 17, 23], labels=["night_0_5", "morning_6_11", "afternoon_12_17", "evening_18_23"])
    train_m["tenure_bin"] = pd.cut(train_m["customer_tenure_days"], bins=[-999, 30, 180, 365, 9999])

    for col in ["discount_bin", "qty", "promised_delivery_days", "hour_bin", "order_dow", "sku_tier", "state", "city", "tenure_bin", "pin_prefix3"]:
        grp = (
            train_m.groupby(col, observed=False)
            .agg(orders=("returned", "size"), return_rate=("returned", "mean"))
            .round(4)
            .sort_values("return_rate", ascending=False)
            .head(15)
        )
        grp.index = grp.index.astype(str)
        deep[f"by_{col}"] = grp.to_dict(orient="index")

    # Check city vs pin_prefix3 mapping!
    city_pin = (
        train_m[train_m["delivery_pincode"] != "000000"]
        .groupby("city")["pin_prefix3"]
        .agg(lambda s: s.value_counts().head(3).to_dict())
        .to_dict()
    )
    deep["city_top_pin_prefixes"] = city_pin

    # Check pin mismatch rate vs return rate!
    dominant_pin = (
        train_m[train_m["delivery_pincode"] != "000000"]
        .groupby("city")["pin_prefix3"]
        .agg(lambda s: s.mode().iloc[0])
        .to_dict()
    )
    train_m["expected_pin_prefix"] = train_m["city"].map(dominant_pin)
    train_m["pin_status"] = np.where(
        train_m["delivery_pincode"] == "000000",
        "zero_pin",
        np.where(train_m["pin_prefix3"] == train_m["expected_pin_prefix"], "city_match", "city_mismatch"),
    )
    deep["by_pin_status"] = (
        train_m.groupby("pin_status")
        .agg(orders=("returned", "size"), return_rate=("returned", "mean"))
        .round(4)
        .to_dict(orient="index")
    )

    # Check customer_tenure_days < 0?
    deep["negative_tenure_train"] = int((train_m["customer_tenure_days"] < 0).sum())
    deep["negative_tenure_test"] = int((test_m["customer_tenure_days"] < 0).sum())

    # Check train vs test feature drift on key categoricals/numericals
    deep["drift_check"] = {
        "train_cod_share": float((train_m["payment_mode"] == "cod").mean()),
        "test_cod_share": float((test_m["payment_mode"] == "cod").mean()),
        "train_shield_share": float((train_m["shield_member"] == "Y").mean()),
        "test_shield_share": float((test_m["shield_member"] == "Y").mean()),
        "train_marketplace_share": float((train_m["sales_channel"] == "marketplace").mean()),
        "test_marketplace_share": float((test_m["sales_channel"] == "marketplace").mean()),
        "train_mean_discount": float(train_m["discount_pct"].mean()),
        "test_mean_discount": float(test_m["discount_pct"].mean()),
        "train_mean_promised_days": float(train_m["promised_delivery_days"].mean()),
        "test_mean_promised_days": float(test_m["promised_delivery_days"].mean()),
        "train_mean_prior_orders": float(train_m["customer_prior_orders"].mean()),
        "test_mean_prior_orders": float(test_m["customer_prior_orders"].mean()),
        "train_mean_prior_returns": float(train_m["customer_prior_returns"].mean()),
        "test_mean_prior_returns": float(test_m["customer_prior_returns"].mean()),
    }

    # Check correlation of continuous numeric features with returned
    num_cols = [
        "discount_pct", "qty", "clean_order_value_inr", "promised_delivery_days",
        "customer_prior_orders", "customer_prior_returns", "order_hour",
        "customer_tenure_days", "days_since_launch", "list_price_inr", "warranty_months",
    ]
    deep["numeric_corr_with_returned"] = (
        train_m[num_cols + ["returned"]].corr(numeric_only=True)["returned"].drop("returned").round(4).to_dict()
    )

    out_dir = ROOT / "artifacts"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eda_deep.json", "w", encoding="utf-8") as f:
        json.dump(deep, f, indent=2, default=str)

    # Generate clean EDA summary figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Kestrel Home — Pre-Dispatch Return Drivers (Deduplicated Train, N=10,504)", fontsize=13, fontweight="bold")

    # 1. Return rate by payment mode
    pm = train_m.groupby("payment_mode")["returned"].mean().sort_values()
    axes[0, 0].barh(pm.index, pm.values * 100, color="#2563eb")
    axes[0, 0].set_title("Return Rate by Payment Mode (%)")
    axes[0, 0].set_xlabel("Return Rate (%)")

    # 2. Return rate by product family
    fam = train_m.groupby("family")["returned"].mean().sort_values()
    axes[0, 1].barh(fam.index, fam.values * 100, color="#0d9488")
    axes[0, 1].set_title("Return Rate by Product Family (%)")
    axes[0, 1].set_xlabel("Return Rate (%)")

    # 3. Return rate by Shield x Payment Mode
    sp = train_m.groupby(["shield_member", "payment_mode"])["returned"].mean().unstack() * 100
    sp.plot(kind="bar", ax=axes[1, 0])
    axes[1, 0].set_title("Return Rate: Shield (N/Y) x Payment Mode")
    axes[1, 0].set_ylabel("Return Rate (%)")
    axes[1, 0].tick_params(axis="x", rotation=0)

    # 4. Monthly return rate
    mo = train_m.groupby("order_month")["returned"].mean() * 100
    axes[1, 1].plot(range(len(mo)), mo.values, marker="o", color="#dc2626")
    axes[1, 1].set_xticks(range(0, len(mo), 2))
    axes[1, 1].set_xticklabels(mo.index[::2], rotation=45, ha="right")
    axes[1, 1].set_title("Monthly Return Rate Trend (%)")
    axes[1, 1].set_ylabel("Return Rate (%)")
    axes[1, 1].set_ylim(0, 20)

    plt.tight_layout()
    plt.savefig(plots_dir / "eda_return_drivers.png", dpi=150)
    plt.close()

    print(json.dumps(deep, indent=2, default=str))


if __name__ == "__main__":
    main()
