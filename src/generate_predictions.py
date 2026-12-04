"""Generate predictions.csv at repository root for test_unlabelled.csv."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.features import build_features, load_clean_datasets, resolve_pack_file
from src.policy import recommend_action

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    _, test_df, _, _ = load_clean_datasets(ROOT)
    sample = pd.read_csv(resolve_pack_file(ROOT, "sample_submission.csv"))
    bundle = joblib.load(ROOT / "artifacts" / "model_bundle.joblib")
    model = bundle["model"]

    # Ensure row order matches sample_submission.csv / test_unlabelled.csv identically
    assert list(test_df["order_id"]) == list(sample["order_id"]), "order_id alignment mismatch!"

    X_test = build_features(test_df)
    scores = np.clip(model.predict_proba(X_test)[:, 1], 0.0, 1.0)

    sub = pd.DataFrame({"order_id": test_df["order_id"], "score": np.round(scores, 6)})
    out_path = ROOT / "predictions.csv"
    sub.to_csv(out_path, index=False)

    # Compute summary stats (aggregate only, no PII)
    expected_val = test_df["list_price_inr"] * test_df["qty"] * (1.0 - test_df["discount_pct"] / 100.0)
    clean_val = np.where(
        test_df["order_value_inr"] / expected_val.replace(0, np.nan) > 50.0,
        test_df["order_value_inr"] / 100.0,
        test_df["order_value_inr"],
    )
    actions = [
        recommend_action(float(s), float(v), str(sh)).action
        for s, v, sh in zip(scores, clean_val, test_df["shield_member"])
    ]
    summary = {
        "rows": int(len(sub)),
        "columns": list(sub.columns),
        "nan_count": int(sub["score"].isna().sum()),
        "score_min": float(sub["score"].min()),
        "score_p25": float(np.percentile(scores, 25)),
        "score_median": float(np.median(scores)),
        "score_mean": float(scores.mean()),
        "score_p75": float(np.percentile(scores, 75)),
        "score_p90": float(np.percentile(scores, 90)),
        "score_max": float(sub["score"].max()),
        "action_counts": pd.Series(actions).value_counts().to_dict(),
        "mean_score_shield_Y": float(scores[test_df["shield_member"] == "Y"].mean()),
        "mean_score_shield_N": float(scores[test_df["shield_member"] == "N"].mean()),
        "mean_score_cod": float(scores[test_df["payment_mode"] == "cod"].mean()),
        "mean_score_upi": float(scores[test_df["payment_mode"] == "prepaid_upi"].mean()),
        "oot_expected_roc_auc": bundle["oot_metrics"]["roc_auc"],
        "oot_expected_pr_auc": bundle["oot_metrics"]["pr_auc"],
        "oot_expected_brier": bundle["oot_metrics"]["brier"],
    }
    with open(ROOT / "artifacts" / "test_predictions_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
