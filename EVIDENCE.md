# Evidence Report — Kestrel Home Returns Risk Model

## 1. Executive Summary
A strictly pre-dispatch, zero-API-cost ensemble (**70% L2-Regularized Logistic Regression + 30% Sigmoid-Calibrated HistGradientBoosting**) was evaluated on a strict **3-month chronological Out-of-Time (OOT) holdout** (`2026-04-01` to `2026-06-30`, **N = 2,126**, return rate **11.52%**) matching the exact forecast horizon of `test_unlabelled.csv` (`2026-07-01` to `2026-09-30`, **N = 2,096**).

- **OOT ROC-AUC**: **0.7807** (95% bootstrap CI: `0.752 – 0.811`)
- **OOT PR-AUC**: **0.4034** (95% bootstrap CI: `0.345 – 0.466`, **3.5x** lift over `0.1152` base rate)
- **OOT Brier Score / ECE**: **0.0855** / **0.0066** (mean predicted `11.27%` vs. actual `11.52%`)
- **Net Business Impact**: Replacing blanket dispatch holds with a Shield-safe tiered call/hold policy swings 3-month net impact from **-₹33,651** (Blanket Hold at `p >= 0.25`) to **+₹35,992** (**+₹1,43,970 annualized**).

---

## 2. Data Quality Fixes & Leakage Prevention
Inspection of the data pack (`train.csv`, `email-thread.txt`, `ops-policy.pdf`) uncovered four critical traps that would break a naive model in production:

| Issue Found | Impact in Raw Data | Fix Implemented |
|---|---|---|
| **Post-dispatch target leakage** (`last_service_event_type`, `pickup_scheduled_at`) | `REVERSE_PICKUP` is **100%** returned (`789/789`); `DEMO_DONE` (`1,507`) & `INSTALL_DONE` (`1,437`) are **0%** returned; `pickup_scheduled_at` is **91.6%** returned. In `test_unlabelled.csv` (warehouse snapshot at dispatch), `pickup_scheduled_at` is 100% null and only `NONE` / `INSTALL_BOOKED` exist. | Excluded `last_service_event_type`, `pickup_scheduled_at`, and `source` completely from features (`LEAKAGE_COLUMNS`). |
| **Duplicate partner re-imports** (`partner_feed`) | `train.csv` has **651 duplicate `order_id`s** (`1,302` rows: `crm` + `partner_feed`), inflating apparent volume and risking train/val leakage. | Deduplicated `train.csv` by `order_id`, preferring `crm`, yielding **10,504 unique orders** (`11.42%` return rate). |
| **October 2025 payment gateway bug** (`order_value_inr`) | All **748** orders in `2025-10` were stored in **paise** (`100x` expected value). | Normalized any row where `order_value_inr / expected_value > 50` by `/ 100.0`. |
| **Walk-in pincode & negative signup tenure** | `848` train orders use default `delivery_pincode = 000000`; `1,999` train orders have `order_placed_at < signup_date` (CRM migration). | Added explicit `is_zero_pincode` and `signup_after_order` flags; clipped tenure at `>= 0`. |

![Pre-Dispatch Return Drivers](artifacts/plots/eda_return_drivers.png)

---

## 3. Model Comparison & Calibration (OOT Holdout: Apr–Jun 2026, N = 2,126)

| Model | ROC-AUC | PR-AUC | Log Loss | Brier Score | ECE | Status |
|---|---:|---:|---:|---:|---:|---|
| Naive Prior (`11.40%`) | 0.5000 | 0.1152 | 0.3573 | 0.1020 | 0.0013 | Baseline |
| RandomForest (Calibrated, 150 trees) | 0.7570 | 0.3664 | 0.3074 | 0.0884 | 0.0085 | **Discarded** (slower, weaker OOT) |
| HistGradientBoosting (Calibrated, depth=3) | 0.7645 | 0.3559 | 0.3045 | 0.0882 | 0.0096 | Kept in blend (`30%`) |
| Logistic Regression (`C=0.05`) | **0.7828** | **0.4113** | **0.2946** | **0.0851** | 0.0152 | Kept in blend (`70%`) |
| **Final Blend (`0.7 LR + 0.3 HGB`)** | **0.7807** | **0.4034** | **0.2959** | **0.0855** | **0.0066** | **Production Model** |

- **Expanding Time-Series CV (4 folds inside Apr 2025–Mar 2026)**: Blend achieved `ROC-AUC = 0.7663`, `PR-AUC = 0.3524`, `LogLoss = 0.2981`, confirming stable generalization prior to the OOT quarter.
- **Top Permutation Importance Drivers**: `shield_flag` (`+0.0268`), `promised_delivery_days` (`+0.0241`), `customer_prior_returns` (`+0.0147`), `discount_pct` (`+0.0105`), `is_cod` (`+0.0094`), `cod_x_log_value` (`+0.0087`).

![ROC, PR, and Calibration Curves](artifacts/plots/model_roc_pr_calibration.png)

---

## 4. How Often It Does NOT Work (Error Analysis & Limits)

### A. Why "95% Accuracy" Is Impossible Without Leakage
On an `11.52%` base return rate:
- Predicting **"never return"** already scores **`88.48%` accuracy** (`0%` recall).
- Across thresholds on our calibrated blend:
  - At `p >= 0.15` (our call trigger): **57.1% recall** (`140 TP`, `105 FN`, `323 FP`), **30.2% precision**, **79.9% accuracy**.
  - At `p >= 0.25`: **38.4% recall** (`94 TP`, `151 FN`, `138 FP`), **40.5% precision**, **86.4% accuracy**.
  - At `p >= 0.50` (maximum accuracy): **89.46% accuracy**, **73.3% precision**, but only **13.5% recall** (`215` out of `245` returns missed!).
- **Why?** Roughly **43%** of returns (`105` of `245` in OOT at `p >= 0.15`) happen on low-risk prepaid/first-time orders due to post-dispatch events (installation defects, transit damage, unexpressed buyer's remorse) that cannot be observed before shipping. Reaching 95% accuracy is only possible if post-dispatch service events are leaked into training.

### B. Where the Model Is Strongest vs. Weakest (OOT Slices)
| Segment | N | Actual Return % | Predicted Mean % | ROC-AUC | Reliability Notes |
|---|---:|---:|---:|---:|---|
| **Air Fryer** | 300 | 10.67% | 12.99% | **0.8467** | Strongest ranking |
| **Induction Cooktop** | 284 | 10.56% | 8.12% | **0.8163** | Strong ranking, slight underprediction |
| **Robot Vacuum** | 336 | 18.15% | 18.55% | **0.7124** | Weakest family AUC — high baseline complexity/install issues |
| **Water Purifier** | 269 | 12.64% | 13.52% | **0.7219** | Post-delivery installation issues reduce pre-dispatch separability |
| **Gift Orders (`is_gift=Y`)** | 133 | 12.78% | 17.76% | **0.7140** | Model over-estimates gift return risk (~5 pts high); small sample |
| **Shield Members (`Y`)** | 478 | 20.50% | 17.57% | **0.7660** | Slight ~2.9 pt underprediction due to rising Q2 Shield return usage |
| **COD Orders** | 655 | 19.85% | 18.74%* | **0.7512** | Strongest volume driver; `50.8%` recall at `p >= 0.25` |

![Slice Performance and Threshold Tradeoff](artifacts/plots/slice_performance_and_errors.png)

---

## 5. Policy Simulation & Rupee Evidence (OOT 3-Month Horizon, N = 2,126)
Using Operations Policy v4.1 (`₹1,150` return cost, `₹45` call cost with `35%` return prevention, `12%` hold cancellation rate at `25%` assumed gross margin):

| Policy | Orders Flagged | Shield Held | Est. Returns Prevented | Intervention / Cancel Cost | Net 3-Month Savings | Annualized Impact |
|---|---:|---:|---:|---:|---:|---:|
| Ship Everything (Baseline) | 0 | 0 | 0.0 | ₹0 | ₹0 | ₹0 |
| Blanket Hold (`p >= 0.25`) | 232 (10.9%) | 108 | 47.0 | ₹87,701 | **-₹33,651** | **-₹1,34,605** |
| Blanket Hold (`p >= 0.35`) | 118 (5.6%) | 59 | 33.5 | ₹45,991 | **-₹7,466** | **-₹29,863** |
| Call Only (`p >= 0.15`) | 463 (21.8%) | 0 | 49.0 | ₹20,835 | **+₹35,515** | **+₹1,42,060** |
| **Recommended Tiered Policy** (`Call >= 0.15`, `Hold Non-Shield >= 0.45` when margin-safe) | **463** (456 calls + 7 holds) | **0** | **49.7** | **₹21,220** | **+₹35,992** | **+₹1,43,970** |

Across gross margin sensitivity from **15% to 35%**, the Recommended Tiered Policy remains consistently positive (**+₹35,858 to +₹36,735 / quarter**), whereas Blanket Hold (`p >= 0.25`) swings to **-₹68,732 / quarter** at 35% margin.

![Policy Rupee Simulation](artifacts/plots/policy_rupee_simulation.png)

---

## 6. Expected Score on `predictions.csv` (`test_unlabelled.csv`, N = 2,096)
- **Expected ROC-AUC**: **~0.76 – 0.80** (point estimate **0.78**).
- **Expected PR-AUC**: **~0.38 – 0.42**.
- **Rationale**: Key feature distributions in Jul–Sep 2026 match Apr–Jun 2026 with negligible drift (COD `30.7%` vs `30.0%`, Shield `22.1%` vs `22.2%`, mean prior returns `0.195` vs `0.182`), and the mean predicted probability on `test_unlabelled.csv` is **`0.1140`** vs **`0.1152`** observed in OOT validation (`1,644` ship normally, `444` confirmation calls, `8` non-Shield holds).
