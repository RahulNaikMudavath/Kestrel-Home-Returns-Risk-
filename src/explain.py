"""Plain-English, zero-API-key risk driver explanations via model feature-group attribution."""

from __future__ import annotations

import pandas as pd

from src.features import build_features, enrich_with_reference_tables

# Neutral low-risk reference profile representing a typical baseline Kestrel order.
NEUTRAL_ORDER: dict = {
    "order_id": "BASELINE",
    "order_placed_at": "2026-07-01 12:00",
    "sku": "KH-MG-02",
    "sales_channel": "app",
    "payment_mode": "prepaid_upi",
    "discount_pct": 10.0,
    "qty": 1,
    "order_value_inr": 3599.10,
    "promised_delivery_days": 4,
    "delivery_pincode": "411001",
    "is_gift": "N",
    "customer_prior_orders": 1,
    "customer_prior_returns": 0,
    "delivery_note": "",
    "city": "Pune",
    "state": "MH",
    "shield_member": "N",
    "signup_date": "2024-01-01",
}


def _group_label(group_name: str, row: dict) -> tuple[str, str]:
    """Produce a clear Kestrel employee-friendly headline and detail for each risk group."""
    if group_name == "payment_mode":
        pm = str(row.get("payment_mode", "prepaid_upi")).lower()
        if pm == "cod":
            return "Cash on Delivery (COD)", "COD orders have nearly 2.5x higher return rates than prepaid UPI."
        if pm == "prepaid_upi":
            return "Prepaid UPI payment", "Prepaid UPI orders show the lowest return propensity."
        return f"Payment mode: {pm.upper()}", f"Payment mode ({pm}) shifts return propensity relative to UPI."

    if group_name == "shield":
        if str(row.get("shield_member", "N")).upper() == "Y":
            return "Kestrel Shield member", "Shield members have free 30-day returns (high return usage, high LTV — do not auto-hold)."
        return "Non-Shield customer", "Standard 12/24-month warranty terms apply."

    if group_name == "product":
        fam = row.get("family") or row.get("sku")
        return f"Product: {fam} ({row.get('sku', '')})", f"Product category and price tier ({fam}) affect installation/expectation return risk."

    if group_name == "prior_history":
        po = int(float(row.get("customer_prior_orders", 0)))
        pr = int(float(row.get("customer_prior_returns", 0)))
        if pr > 0:
            return f"Prior return history ({pr}/{po} orders)", "Customers with past returns are substantially more likely to return again."
        if po == 0:
            return "First-time Kestrel buyer", "No prior order history on file."
        return f"Clean history ({po} kept orders, 0 returns)", "Repeat customer with zero prior returns reduces return risk."

    if group_name == "delivery_window":
        days = int(float(row.get("promised_delivery_days", 4)))
        if days >= 7:
            return f"Long delivery window ({days} days)", "Longer promised delivery windows correlate strongly with buyer remorse and cancellations."
        return f"Fast delivery promise ({days} days)", "Short delivery window lowers pre-delivery buyer remorse."

    if group_name == "discount":
        disc = float(row.get("discount_pct", 0))
        if disc >= 20:
            return f"Heavy checkout discount ({disc:.0f}%)", "Steep promotional discounts drive higher impulse-buy returns."
        return f"Checkout discount ({disc:.0f}%)", "Discount level relative to typical 10% baseline."

    if group_name == "channel":
        ch = str(row.get("sales_channel", "app"))
        return f"Sales channel: {ch}", f"Orders via {ch} carry channel-specific return patterns."

    if group_name == "location":
        pin = str(row.get("delivery_pincode", ""))
        city = str(row.get("city", ""))
        if pin == "000000":
            return "Walk-in / default pincode (000000)", "No delivery address captured at checkout."
        return f"Location: {city} ({pin[:3]}xxx)", f"Regional delivery and serviceability profile for {city}."

    if group_name == "gift":
        if str(row.get("is_gift", "N")).upper() == "Y":
            return "Gift order", "Gift orders return more frequently due to recipient mismatch."
        return "Non-gift order", "Personal/household purchase."

    if group_name == "delivery_note":
        note = str(row.get("delivery_note") or "").strip()
        if note:
            return f"Delivery note: \"{note[:45]}\"", "Special delivery instructions alter first-attempt delivery risk."
        return "No special delivery note", "Standard delivery instructions."

    return group_name, ""


def explain_order(model: object, order_dict: dict, top_k: int = 4) -> dict:
    """Compute calibrated return probability and top plain-English risk drivers for one order."""
    enriched_df = enrich_with_reference_tables(pd.DataFrame([order_dict]))
    row = enriched_df.iloc[0].to_dict()
    X_order = build_features(enriched_df)
    p_order = float(model.predict_proba(X_order)[0, 1])

    # Baseline probability for neutral order
    X_base = build_features(enrich_with_reference_tables(pd.DataFrame([NEUTRAL_ORDER])))
    p_base = float(model.predict_proba(X_base)[0, 1])

    # Define logical field groups; replacing each group with NEUTRAL_ORDER isolates its exact model impact
    groups: dict[str, dict] = {
        "payment_mode": {"payment_mode": NEUTRAL_ORDER["payment_mode"]},
        "shield": {"shield_member": NEUTRAL_ORDER["shield_member"]},
        "product": {
            "sku": NEUTRAL_ORDER["sku"],
            "family": None,
            "model_name": None,
            "list_price_inr": None,
            "warranty_months": None,
            "launch_date": None,
            "order_value_inr": None,
        },
        "prior_history": {
            "customer_prior_orders": NEUTRAL_ORDER["customer_prior_orders"],
            "customer_prior_returns": NEUTRAL_ORDER["customer_prior_returns"],
        },
        "delivery_window": {"promised_delivery_days": NEUTRAL_ORDER["promised_delivery_days"]},
        "discount": {"discount_pct": NEUTRAL_ORDER["discount_pct"], "order_value_inr": None},
        "channel": {"sales_channel": NEUTRAL_ORDER["sales_channel"]},
        "location": {
            "city": NEUTRAL_ORDER["city"],
            "state": NEUTRAL_ORDER["state"],
            "delivery_pincode": NEUTRAL_ORDER["delivery_pincode"],
        },
        "gift": {"is_gift": NEUTRAL_ORDER["is_gift"]},
        "delivery_note": {"delivery_note": NEUTRAL_ORDER["delivery_note"]},
    }

    batch_rows = []
    group_names = list(groups.keys())
    for g in group_names:
        mod = dict(row)
        for k, v in groups[g].items():
            if v is None:
                mod.pop(k, None)
            else:
                mod[k] = v
        # Ensure product replacement recalculates order value proportionally to keep discount isolated
        if g == "product":
            disc = float(row.get("discount_pct", 10.0))
            qty = float(row.get("qty", 1))
            mod["order_value_inr"] = 3999.0 * qty * (1.0 - disc / 100.0)
        elif g == "discount":
            lp = float(row.get("list_price_inr", 3999.0))
            qty = float(row.get("qty", 1))
            mod["order_value_inr"] = lp * qty * (1.0 - NEUTRAL_ORDER["discount_pct"] / 100.0)
        batch_rows.append(mod)

    X_batch = build_features(enrich_with_reference_tables(pd.DataFrame(batch_rows)))
    p_without = model.predict_proba(X_batch)[:, 1]

    drivers = []
    for g, p_wo in zip(group_names, p_without):
        delta = p_order - float(p_wo)
        if abs(delta) < 0.004:
            continue
        headline, detail = _group_label(g, row)
        direction = "increases_risk" if delta > 0 else "reduces_risk"
        drivers.append(
            {
                "factor": g,
                "headline": headline,
                "detail": detail,
                "direction": direction,
                "impact_pct_pts": round(delta * 100.0, 2),
                "summary_text": f"{headline} ({'+' if delta > 0 else ''}{delta * 100:.1f} pts): {detail}",
            }
        )

    drivers.sort(key=lambda d: abs(d["impact_pct_pts"]), reverse=True)
    return {
        "return_probability": round(p_order, 4),
        "baseline_probability": round(p_base, 4),
        "drivers": drivers[:top_k],
    }
