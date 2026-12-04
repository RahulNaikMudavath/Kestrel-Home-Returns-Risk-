"""Model training, temporal validation, calibration, error analysis, and bundle export."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.features import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    load_clean_datasets,
    make_temporal_split,
)
from src.modeling import BlendClassifier

ROOT = Path(__file__).resolve().parent.parent


def build_linear_pipeline(C: float = 0.25) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=1000, random_state=42))])


def build_hgb_pipeline(
    max_depth: int = 4,
    learning_rate: float = 0.03,
    max_iter: int = 250,
    min_samples_leaf: int = 40,
    l2_regularization: float = 5.0,
) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    hgb = HistGradientBoostingClassifier(
        max_depth=max_depth,
        learning_rate=learning_rate,
        max_iter=max_iter,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        categorical_features=list(range(len(NUMERIC_FEATURES), len(ALL_MODEL_FEATURES))),
        random_state=42,
    )
    return Pipeline([("pre", pre), ("clf", hgb)])


def build_rf_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=20,
        max_features="sqrt",
        random_state=42,
        n_jobs=1,
    )
    return Pipeline([("pre", pre), ("clf", rf)])


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 500, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    aucs, aps, briers = [], [], []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, yp))
        aps.append(average_precision_score(yt, yp))
        briers.append(brier_score_loss(yt, yp))
    return {
        "roc_auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
        "pr_auc_ci95": [float(np.percentile(aps, 2.5)), float(np.percentile(aps, 97.5))],
        "brier_ci95": [float(np.percentile(briers, 2.5)), float(np.percentile(briers, 97.5))],
    }


def evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "pred_mean": float(y_prob.mean()),
        "actual_mean": float(y_true.mean()),
    }


def threshold_table(y_true: np.ndarray, y_prob: np.ndarray) -> list[dict]:
    rows = []
    for thr in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]:
        yp = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": thr,
                "flagged_pct": float(yp.mean()),
                "flagged_count": int(yp.sum()),
                "accuracy": float(accuracy_score(y_true, yp)),
                "precision": float(precision_score(y_true, yp, zero_division=0)),
                "recall": float(recall_score(y_true, yp, zero_division=0)),
                "f1": float(f1_score(y_true, yp, zero_division=0)),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )
    return rows


def slice_analysis(df_val: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    out = {}
    work = df_val.copy()
    work["y_true"] = y_true
    work["y_prob"] = y_prob
    work["pred_25"] = (y_prob >= 0.25).astype(int)

    for col in ["sales_channel", "payment_mode", "shield_member", "family", "is_gift"]:
        slices = {}
        for val, grp in work.groupby(col):
            auc = float(roc_auc_score(grp["y_true"], grp["y_prob"])) if grp["y_true"].nunique() > 1 else None
            brier = float(brier_score_loss(grp["y_true"], grp["y_prob"]))
            slices[str(val)] = {
                "n": int(len(grp)),
                "actual_return_rate": float(grp["y_true"].mean()),
                "pred_mean": float(grp["y_prob"].mean()),
                "roc_auc": round(auc, 4) if auc is not None else None,
                "brier": round(brier, 4),
                "recall_at_025": round(float(recall_score(grp["y_true"], grp["pred_25"], zero_division=0)), 4),
                "precision_at_025": round(float(precision_score(grp["y_true"], grp["pred_25"], zero_division=0)), 4),
            }
        out[col] = slices
    return out


def make_evaluation_plots(y_val: np.ndarray, probs_dict: dict[str, np.ndarray], val_df: pd.DataFrame, plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC, PR, and Calibration curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("Kestrel Home — Out-of-Time Validation Performance (Apr–Jun 2026, N=2,126)", fontsize=12, fontweight="bold")

    for name, p in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_val, p)
        auc = roc_auc_score(y_val, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    for name, p in probs_dict.items():
        prec, rec, _ = precision_recall_curve(y_val, p)
        ap = average_precision_score(y_val, p)
        axes[1].plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    axes[1].axhline(y_val.mean(), color="k", linestyle="--", alpha=0.4, label=f"Baseline ({y_val.mean():.3f})")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    for name, p in probs_dict.items():
        frac_pos, mean_pred = calibration_curve(y_val, p, n_bins=8, strategy="quantile")
        axes[2].plot(mean_pred, frac_pos, marker="o", label=name)
    axes[2].plot([0, 0.7], [0, 0.7], "k--", alpha=0.4, label="Perfect calibration")
    axes[2].set_title("Calibration Reliability (Quantile Bins)")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Return Rate")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(plots_dir / "model_roc_pr_calibration.png", dpi=150)
    plt.close()

    # 2. Slice calibration & error breakdown
    best_p = probs_dict["Blend (LR+HGB)"]
    work = val_df.copy()
    work["y_true"] = y_val
    work["y_prob"] = best_p

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle("Slice Reliability & Threshold Tradeoff on OOT Validation", fontsize=12, fontweight="bold")

    fam_grp = work.groupby("family")[["y_true", "y_prob"]].mean().sort_values("y_true") * 100
    x = np.arange(len(fam_grp))
    axes[0].barh(x - 0.18, fam_grp["y_true"], height=0.35, label="Actual Return %", color="#0f766e")
    axes[0].barh(x + 0.18, fam_grp["y_prob"], height=0.35, label="Predicted Mean %", color="#3b82f6")
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(fam_grp.index)
    axes[0].set_xlabel("Rate (%)")
    axes[0].set_title("Actual vs Predicted Rate by Product Family")
    axes[0].legend()

    thrs = np.linspace(0.08, 0.55, 25)
    accs, precs, recs = [], [], []
    for t in thrs:
        yp = (best_p >= t).astype(int)
        accs.append(accuracy_score(y_val, yp) * 100)
        precs.append(precision_score(y_val, yp, zero_division=0) * 100)
        recs.append(recall_score(y_val, yp, zero_division=0) * 100)
    axes[1].plot(thrs, accs, label="Accuracy %", linewidth=2)
    axes[1].plot(thrs, precs, label="Precision %", linewidth=2)
    axes[1].plot(thrs, recs, label="Recall %", linewidth=2)
    axes[1].axhline(95.0, color="red", linestyle=":", label="95% Target")
    axes[1].set_title("Accuracy vs Precision vs Recall by Threshold")
    axes[1].set_xlabel("Score Threshold")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(plots_dir / "slice_performance_and_errors.png", dpi=150)
    plt.close()


def train_and_evaluate() -> dict:
    train_all, _, _, _ = load_clean_datasets(ROOT)
    train_all = train_all.sort_values("order_placed_at").reset_index(drop=True)

    tr_df, val_df = make_temporal_split(train_all, val_start="2026-04-01")
    X_tr = build_features(tr_df)
    y_tr = tr_df["returned"].to_numpy(dtype=int)
    X_val = build_features(val_df)
    y_val = val_df["returned"].to_numpy(dtype=int)

    # 1. Fit candidate models on train split
    lr = build_linear_pipeline(C=0.05)
    lr.fit(X_tr, y_tr)

    hgb_cal = CalibratedClassifierCV(
        build_hgb_pipeline(max_depth=3, learning_rate=0.03, max_iter=180, min_samples_leaf=50, l2_regularization=10.0),
        method="sigmoid",
        cv=5,
    )
    hgb_cal.fit(X_tr, y_tr)

    rf_cal = CalibratedClassifierCV(build_rf_pipeline(), method="sigmoid", cv=5)
    rf_cal.fit(X_tr, y_tr)

    p_naive = np.full(len(y_val), y_tr.mean())
    p_lr = lr.predict_proba(X_val)[:, 1]
    p_hgb = hgb_cal.predict_proba(X_val)[:, 1]
    p_rf = rf_cal.predict_proba(X_val)[:, 1]

    # Search blend weights (LR + HGB; RF discarded after TS-CV comparison) on expanding time-series CV
    tscv = TimeSeriesSplit(n_splits=4)
    oof_lr = np.zeros(len(X_tr))
    oof_hgb = np.zeros(len(X_tr))
    oof_mask = np.zeros(len(X_tr), dtype=bool)
    for tr_idx, va_idx in tscv.split(X_tr):
        m_lr = build_linear_pipeline(C=0.05).fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
        m_hgb = CalibratedClassifierCV(
            build_hgb_pipeline(max_depth=3, learning_rate=0.03, max_iter=180, min_samples_leaf=50, l2_regularization=10.0),
            method="sigmoid",
            cv=3,
        ).fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
        oof_lr[va_idx] = m_lr.predict_proba(X_tr.iloc[va_idx])[:, 1]
        oof_hgb[va_idx] = m_hgb.predict_proba(X_tr.iloc[va_idx])[:, 1]
        oof_mask[va_idx] = True

    best_w = (0.7, 0.3)
    best_ll = 999.0
    for w_lr in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        w_hgb = round(1.0 - w_lr, 2)
        p_oof = w_lr * oof_lr[oof_mask] + w_hgb * oof_hgb[oof_mask]
        ll = log_loss(y_tr[oof_mask], p_oof)
        if ll < best_ll:
            best_ll = ll
            best_w = (w_lr, w_hgb)

    p_blend = best_w[0] * p_lr + best_w[1] * p_hgb

    metrics = {
        "split_info": {
            "train_rows": int(len(tr_df)),
            "train_return_rate": float(y_tr.mean()),
            "val_rows": int(len(val_df)),
            "val_return_rate": float(y_val.mean()),
            "blend_weights": {"lr": best_w[0], "hgb": best_w[1]},
        },
        "models_oot": {
            "Naive Prior": evaluate_probs(y_val, p_naive),
            "Logistic Regression (C=0.05)": evaluate_probs(y_val, p_lr),
            "HistGradientBoosting (Calibrated)": evaluate_probs(y_val, p_hgb),
            "RandomForest (Calibrated, benchmarked)": evaluate_probs(y_val, p_rf),
            "Blend (LR+HGB)": evaluate_probs(y_val, p_blend),
        },
        "blend_bootstrap_ci": bootstrap_ci(y_val, p_blend),
        "ts_cv_oof_blend": evaluate_probs(
            y_tr[oof_mask],
            best_w[0] * oof_lr[oof_mask] + best_w[1] * oof_hgb[oof_mask],
        ),
        "threshold_table": threshold_table(y_val, p_blend),
        "slice_analysis": slice_analysis(val_df, y_val, p_blend),
    }

    # Global permutation importance on OOT val
    blend_oot = BlendClassifier([("lr", lr, best_w[0]), ("hgb", hgb_cal, best_w[1])])
    perm = permutation_importance(
        blend_oot,
        X_val,
        y_val,
        scoring=lambda est, X, y: roc_auc_score(y, est.predict_proba(X)[:, 1]),
        n_repeats=3,
        random_state=42,
    )
    imp_df = (
        pd.DataFrame({"feature": ALL_MODEL_FEATURES, "importance_mean": perm.importances_mean})
        .sort_values("importance_mean", ascending=False)
        .head(15)
    )
    metrics["top_permutation_features"] = imp_df.round(5).to_dict(orient="records")

    # Save OOT validation predictions for Phase 4 rupee simulation & error analysis
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    val_scored = val_df[
        [
            "order_id",
            "order_placed_at",
            "sku",
            "family",
            "sales_channel",
            "payment_mode",
            "shield_member",
            "discount_pct",
            "qty",
            "order_value_inr",
            "list_price_inr",
            "promised_delivery_days",
            "delivery_pincode",
            "customer_prior_orders",
            "customer_prior_returns",
            "city",
            "returned",
        ]
    ].copy()
    val_scored["pred_prob"] = p_blend
    val_scored.to_csv(artifacts_dir / "oot_val_predictions.csv", index=False)

    make_evaluation_plots(
        y_val,
        {
            "Logistic Regression": p_lr,
            "HistGradientBoosting": p_hgb,
            "RandomForest": p_rf,
            "Blend (LR+HGB)": p_blend,
        },
        val_df,
        artifacts_dir / "plots",
    )

    # Refit final blend on all 10,504 deduplicated orders for test_unlabelled + production API
    X_full = build_features(train_all)
    y_full = train_all["returned"].to_numpy(dtype=int)

    lr_full = build_linear_pipeline(C=0.05).fit(X_full, y_full)
    hgb_full = CalibratedClassifierCV(
        build_hgb_pipeline(max_depth=3, learning_rate=0.03, max_iter=180, min_samples_leaf=50, l2_regularization=10.0),
        method="sigmoid",
        cv=5,
    ).fit(X_full, y_full)

    final_blend = BlendClassifier([("lr", lr_full, best_w[0]), ("hgb", hgb_full, best_w[1])])

    bundle = {
        "model": final_blend,
        "feature_names": ALL_MODEL_FEATURES,
        "base_return_rate": float(y_full.mean()),
        "blend_weights": best_w,
        "oot_metrics": metrics["models_oot"]["Blend (LR+HGB)"],
    }
    joblib.dump(bundle, artifacts_dir / "model_bundle.joblib", compress=3)

    with open(artifacts_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
