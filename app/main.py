"""FastAPI inference service for Kestrel Home pre-dispatch return risk scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.catalog import CITY_TO_STATE, PRODUCTS_CATALOG
from src.explain import explain_order
from src.features import enrich_with_reference_tables
from src.policy import recommend_action

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = ROOT / "artifacts" / "model_bundle.joblib"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Kestrel Home — Pre-Dispatch Returns Risk API",
    description="Zero-API-cost local ML service predicting return risk and optimal dispatch action before shipping.",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_BUNDLE: dict | None = None


def get_bundle() -> dict:
    global _BUNDLE
    if _BUNDLE is None:
        if not BUNDLE_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model bundle not found. Run `python -m src.train` to generate artifacts/model_bundle.joblib.",
            )
        _BUNDLE = joblib.load(BUNDLE_PATH)
    return _BUNDLE


class OrderInput(BaseModel):
    order_id: str = Field(default="DEMO-ORDER-001", description="Order identifier")
    order_placed_at: str = Field(default="2026-07-15 14:30", description="Order timestamp (IST)")
    sku: str = Field(default="KH-RV-02", description="Product SKU from Kestrel catalog")
    sales_channel: Literal["app", "web", "marketplace", "partner_outlet"] = "app"
    payment_mode: Literal["prepaid_upi", "prepaid_card", "cod", "emi"] = "cod"
    discount_pct: float = Field(default=12.0, ge=0.0, le=90.0)
    qty: int = Field(default=1, ge=1, le=20)
    order_value_inr: float | None = Field(default=None, ge=0.0, description="Optional; computed from SKU price & discount if omitted")
    promised_delivery_days: int = Field(default=5, ge=1, le=30)
    delivery_pincode: str = Field(default="440001", min_length=3, max_length=10)
    is_gift: Literal["Y", "N"] = "N"
    customer_prior_orders: int = Field(default=1, ge=0, le=200)
    customer_prior_returns: int = Field(default=0, ge=0, le=200)
    delivery_note: str = Field(default="", max_length=500)
    city: str = Field(default="Nagpur")
    state: str | None = Field(default=None)
    shield_member: Literal["Y", "N"] = "N"
    signup_date: str = Field(default="2024-06-01")


class ReasonItem(BaseModel):
    factor: str
    headline: str
    detail: str
    direction: Literal["increases_risk", "reduces_risk"]
    impact_pct_pts: float
    summary_text: str


class PredictResponse(BaseModel):
    order_id: str
    return_probability: float
    score_pct: float
    risk_tier: str
    recommended_action: str
    action_reason: str
    expected_return_cost_ship_inr: float
    expected_intervention_cost_inr: float
    expected_net_savings_inr: float
    reasons: list[ReasonItem]
    clean_order_value_inr: float
    shield_protected: bool
    api_cost_inr: float = 0.0


@app.get("/health")
def health() -> dict:
    bundle_ready = BUNDLE_PATH.exists()
    return {
        "status": "ok" if bundle_ready else "degraded",
        "model_ready": bundle_ready,
        "external_api_key_required": False,
        "per_order_api_cost_inr": 0.0,
    }


@app.get("/catalog")
def catalog() -> dict:
    return {
        "products": [
            {"sku": sku, **meta} for sku, meta in PRODUCTS_CATALOG.items()
        ],
        "cities": sorted(CITY_TO_STATE.keys()),
        "city_to_state": CITY_TO_STATE,
    }


@app.post("/predict", response_model=PredictResponse)
def predict_order(order: OrderInput) -> PredictResponse:
    if order.sku not in PRODUCTS_CATALOG:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown SKU '{order.sku}'. Valid SKUs: {', '.join(sorted(PRODUCTS_CATALOG.keys()))}",
        )
    if order.customer_prior_returns > order.customer_prior_orders:
        raise HTTPException(
            status_code=422,
            detail="customer_prior_returns cannot exceed customer_prior_orders.",
        )

    bundle = get_bundle()
    model = bundle["model"]

    payload = order.model_dump()
    if payload["state"] is None:
        payload["state"] = CITY_TO_STATE.get(order.city, "MH")

    prod = PRODUCTS_CATALOG[order.sku]
    expected_val = prod["list_price_inr"] * order.qty * (1.0 - order.discount_pct / 100.0)
    if payload["order_value_inr"] is None:
        payload["order_value_inr"] = round(expected_val, 2)

    # Normalize 100x paise glitch if passed in raw order_value_inr
    raw_val = float(payload["order_value_inr"])
    clean_val = raw_val / 100.0 if (raw_val / max(expected_val, 1.0)) > 50.0 else raw_val

    explanation = explain_order(model, payload, top_k=4)
    prob = float(explanation["return_probability"])
    decision = recommend_action(
        return_prob=prob,
        order_value_inr=clean_val,
        shield_member=order.shield_member,
    )

    return PredictResponse(
        order_id=order.order_id,
        return_probability=prob,
        score_pct=round(prob * 100.0, 2),
        risk_tier=decision.risk_tier,
        recommended_action=decision.action,
        action_reason=decision.action_reason,
        expected_return_cost_ship_inr=decision.expected_return_cost_ship_inr,
        expected_intervention_cost_inr=decision.expected_intervention_cost_inr,
        expected_net_savings_inr=decision.expected_net_savings_inr,
        reasons=[ReasonItem(**d) for d in explanation["drivers"]],
        clean_order_value_inr=round(clean_val, 2),
        shield_protected=(order.shield_member == "Y"),
        api_cost_inr=0.0,
    )


@app.get("/")
def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not built yet.")
    return FileResponse(str(index_path))
