"""Simulate rupee impact of dispatch policies on the Apr-Jun 2026 OOT validation set."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.policy import (
    CALL_COST_INR,
    CALL_PREVENTION_RATE,
    HOLD_CANCELLATION_RATE,
    RETURN_COST_INR,
    recommend_action,
)

ROOT = Path(__file__).resolve().parent.parent


def simulate_blanket_hold(df: pd.DataFrame, threshold: float, margin_pct: float, hold_prevention: float = 0.50) -> dict:
    flagged = df["pred_prob"] >= threshold
    n_flagged = int(flagged.sum())
    n_shield_flagged = int((flagged & (df["shield_member"] == "Y")).sum())

    actual_ret = df["returned"].to_numpy(float)
    order_val = df["clean_order_value_inr"].to_numpy(float)

    base_return_loss = float(actual_ret.sum() * RETURN_COST_INR)
    # On flagged orders: 12% cancel (lose margin, avoid return); remaining 88% have (1 - hold_prevention) returns
    # Wait: simplify cleanly: if hold prevents `hold_prevention` of returns on flagged orders:
    flagged_arr = flagged.to_numpy()
    prevented_returns = float((actual_ret * flagged_arr * hold_prevention).sum())
    remaining_return_loss = float((actual_ret * (1.0 - flagged_arr * hold_prevention)).sum() * RETURN_COST_INR)
    cancel_loss = float((flagged_arr * HOLD_CANCELLATION_RATE * margin_pct * order_val).sum())
    total_cost = remaining_return_loss + cancel_loss
    net_savings = base_return_loss - total_cost

    return {
        "policy": f"Blanket Hold (p >= {threshold:.2f})",
        "flagged_orders": n_flagged,
        "flagged_pct": round(n_flagged / len(df), 4),
        "shield_orders_impacted": n_shield_flagged,
        "prevented_returns_est": round(prevented_returns, 1),
        "intervention_or_cancel_cost_inr": round(cancel_loss, 0),
        "remaining_return_cost_inr": round(remaining_return_loss, 0),
        "total_cost_inr": round(total_cost, 0),
        "net_savings_3mo_inr": round(net_savings, 0),
        "annualized_net_savings_inr": round(net_savings * 4.0, 0),
    }


def simulate_call_only(df: pd.DataFrame, threshold: float) -> dict:
    flagged = df["pred_prob"] >= threshold
    n_flagged = int(flagged.sum())
    actual_ret = df["returned"].to_numpy(float)
    flagged_arr = flagged.to_numpy()

    base_return_loss = float(actual_ret.sum() * RETURN_COST_INR)
    prevented_returns = float((actual_ret * flagged_arr * CALL_PREVENTION_RATE).sum())
    remaining_return_loss = float((actual_ret * (1.0 - flagged_arr * CALL_PREVENTION_RATE)).sum() * RETURN_COST_INR)
    call_cost = float(n_flagged * CALL_COST_INR)
    total_cost = remaining_return_loss + call_cost
    net_savings = base_return_loss - total_cost

    return {
        "policy": f"Call Only (p >= {threshold:.2f})",
        "flagged_orders": n_flagged,
        "flagged_pct": round(n_flagged / len(df), 4),
        "shield_orders_impacted": 0,
        "prevented_returns_est": round(prevented_returns, 1),
        "intervention_or_cancel_cost_inr": round(call_cost, 0),
        "remaining_return_cost_inr": round(remaining_return_loss, 0),
        "total_cost_inr": round(total_cost, 0),
        "net_savings_3mo_inr": round(net_savings, 0),
        "annualized_net_savings_inr": round(net_savings * 4.0, 0),
    }


def simulate_recommended_tiered(df: pd.DataFrame, margin_pct: float, hold_prevention: float = 0.50) -> dict:
    actions = [
        recommend_action(float(r.pred_prob), float(r.clean_order_value_inr), str(r.shield_member), margin_pct).action
        for r in df.itertuples(index=False)
    ]
    act_s = pd.Series(actions, index=df.index)
    is_call = (act_s == "PRE_DISPATCH_CALL").to_numpy()
    is_hold = (act_s == "HOLD_AND_VERIFY").to_numpy()

    actual_ret = df["returned"].to_numpy(float)
    order_val = df["clean_order_value_inr"].to_numpy(float)
    base_return_loss = float(actual_ret.sum() * RETURN_COST_INR)

    prevented_returns = float((actual_ret * is_call * CALL_PREVENTION_RATE + actual_ret * is_hold * hold_prevention).sum())
    remaining_return_loss = float(
        (actual_ret * (1.0 - is_call * CALL_PREVENTION_RATE - is_hold * hold_prevention)).sum() * RETURN_COST_INR
    )
    call_cost = float(is_call.sum() * CALL_COST_INR)
    cancel_loss = float((is_hold * HOLD_CANCELLATION_RATE * margin_pct * order_val).sum())
    total_cost = remaining_return_loss + call_cost + cancel_loss
    net_savings = base_return_loss - total_cost

    return {
        "policy": "Recommended Tiered (Call >= 0.15, Hold Non-Shield >= 0.45 when margin-safe)",
        "calls_count": int(is_call.sum()),
        "holds_count": int(is_hold.sum()),
        "flagged_orders": int(is_call.sum() + is_hold.sum()),
        "flagged_pct": round((is_call.sum() + is_hold.sum()) / len(df), 4),
        "shield_orders_held": 0,
        "prevented_returns_est": round(prevented_returns, 1),
        "call_cost_inr": round(call_cost, 0),
        "cancel_loss_inr": round(cancel_loss, 0),
        "intervention_or_cancel_cost_inr": round(call_cost + cancel_loss, 0),
        "remaining_return_cost_inr": round(remaining_return_loss, 0),
        "total_cost_inr": round(total_cost, 0),
        "net_savings_3mo_inr": round(net_savings, 0),
        "annualized_net_savings_inr": round(net_savings * 4.0, 0),
    }


def main() -> None:
    df = pd.read_csv(ROOT / "artifacts" / "oot_val_predictions.csv")
    expected_val = df["list_price_inr"] * df["qty"] * (1.0 - df["discount_pct"] / 100.0)
    df["clean_order_value_inr"] = np.where(
        df["order_value_inr"] / expected_val.replace(0, np.nan) > 50.0,
        df["order_value_inr"] / 100.0,
        df["order_value_inr"],
    )

    margin_pct = 0.25
    base_cost = float(df["returned"].sum() * RETURN_COST_INR)

    results = {
        "oot_orders": int(len(df)),
        "oot_actual_returns": int(df["returned"].sum()),
        "oot_baseline_return_cost_inr": round(base_cost, 0),
        "assumed_gross_margin_pct": margin_pct,
        "blanket_hold_comparisons": [
            simulate_blanket_hold(df, thr, margin_pct) for thr in [0.18, 0.25, 0.35, 0.50]
        ],
        "call_only_comparisons": [
            simulate_call_only(df, thr) for thr in [0.12, 0.15, 0.18, 0.20, 0.25]
        ],
        "recommended_tiered": simulate_recommended_tiered(df, margin_pct),
        "sensitivity_margin_15_to_35": {
            str(m): {
                "blanket_hold_025": simulate_blanket_hold(df, 0.25, m)["net_savings_3mo_inr"],
                "recommended_tiered": simulate_recommended_tiered(df, m)["net_savings_3mo_inr"],
            }
            for m in [0.15, 0.20, 0.25, 0.30, 0.35]
        },
    }

    with open(ROOT / "artifacts" / "policy_simulation.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot net 3-month savings across thresholds for Blanket Hold vs Call-Only vs Recommended Tiered
    thrs = np.linspace(0.10, 0.50, 21)
    hold_sav = [simulate_blanket_hold(df, t, margin_pct)["net_savings_3mo_inr"] / 1000.0 for t in thrs]
    call_sav = [simulate_call_only(df, t)["net_savings_3mo_inr"] / 1000.0 for t in thrs]
    tier_sav = results["recommended_tiered"]["net_savings_3mo_inr"] / 1000.0

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(thrs, hold_sav, marker="s", markersize=4, color="#dc2626", label="Blanket Hold (>24h, 12% cancel loss)")
    ax.plot(thrs, call_sav, marker="o", markersize=4, color="#2563eb", label="Pre-Dispatch Call Only (Rs 45, 35% prevention)")
    ax.axhline(tier_sav, color="#059669", linestyle="--", linewidth=2, label=f"Recommended Tiered Policy (Rs {tier_sav:.1f}k / 3 mo)")
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_title("3-Month OOT Net Rupee Savings (Apr–Jun 2026, N=2,126, 25% Margin)")
    ax.set_xlabel("Risk Score Threshold")
    ax.set_ylabel("Net Savings vs Ship-All (Rs Thousands)")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(ROOT / "artifacts" / "plots" / "policy_rupee_simulation.png", dpi=150)
    plt.close()

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
