"""Tests for policy economics and predictions.csv contract."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.policy import recommend_action


def test_shield_member_never_auto_held() -> None:
    dec = recommend_action(return_prob=0.65, order_value_inr=20000.0, shield_member="Y")
    assert dec.action == "PRE_DISPATCH_CALL"


def test_low_risk_ships_normally() -> None:
    dec = recommend_action(return_prob=0.07, order_value_inr=5000.0, shield_member="N")
    assert dec.action == "SHIP_NORMALLY"
    assert dec.expected_intervention_cost_inr == 0.0


def test_predictions_csv_shape_and_values() -> None:
    root = Path(__file__).resolve().parent.parent
    pred_path = root / "predictions.csv"
    assert pred_path.exists(), "predictions.csv must exist at repository root"
    df = pd.read_csv(pred_path)
    assert list(df.columns) == ["order_id", "score"]
    assert len(df) == 2096
    assert df["order_id"].isna().sum() == 0
    assert df["score"].isna().sum() == 0
    assert (df["score"] >= 0.0).all() and (df["score"] <= 1.0).all()
