# Kestrel Home — Pre-Dispatch Returns Risk Service

A local, **zero-API-cost** machine learning service and single-screen dispatch console that scores Kestrel Home Appliances orders **before dispatch** (`0.0 – 1.0` return probability), applies a Shield-safe, rupee-optimal dispatch policy, and generates plain-English explanations for warehouse and service-desk employees.

---

## Quick Start (Clean Machine, No Paid API Keys Required)

1. **Clone & enter the repository**
   ```bash
   git clone https://github.com/RahulNaikMudavath/Kestrel-Home-Returns-Risk-.git
   cd Kestrel-Home-Returns-Risk-
   ```

2. **Install dependencies** (Python 3.11+ recommended)
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the service & web UI**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

4. **Open the dispatch console**
   - UI Screen: [http://localhost:8000](http://localhost:8000)
   - Interactive API Docs (Swagger): [http://localhost:8000/docs](http://localhost:8000/docs)
   - Health Check: [http://localhost:8000/health](http://localhost:8000/health)

> **Zero External API Keys:** Inference and plain-English reason generation use the committed local model bundle (`artifacts/model_bundle.joblib`, 304 KB) with **₹0.00 per-order API cost**. No external LLM or cloud key is required.

---

## API Usage (`POST /predict`)

Takes a single order snapshot as JSON and returns the calibrated return score, recommended dispatch action, expected rupee impact, and plain-English employee reasons:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "order_id": "KO2690101",
    "sku": "KH-RH-01",
    "payment_mode": "cod",
    "sales_channel": "marketplace",
    "city": "Aurangabad",
    "delivery_pincode": "440001",
    "discount_pct": 30,
    "qty": 1,
    "promised_delivery_days": 9,
    "shield_member": "N",
    "customer_prior_orders": 2,
    "customer_prior_returns": 2,
    "is_gift": "Y",
    "delivery_note": "Call before delivery"
  }'
```

---

## Deliverables & Repository Layout

| File | Purpose |
|---|---|
| `predictions.csv` | Scored predictions (`order_id,score`) for all **2,096** rows in `test_unlabelled.csv` |
| `MEMO.md` | One-page non-technical executive memo to Ritu Deshpande |
| `EVIDENCE.md` | Full validation metrics, calibration, slice error analysis, and rupee simulation |
| `app/main.py` | FastAPI backend (`/health`, `/catalog`, `/predict`, `/`) |
| `app/static/index.html` | Single-screen dispatch risk console calling `/predict` |
| `src/features.py` | Leakage-free pre-dispatch feature engineering & data cleaning |
| `src/train.py` | Chronological split training, calibration, OOT evaluation, and bundle export |
| `src/explain.py` | Local feature-group attribution producing plain-English reasons |
| `src/policy.py` & `src/policy_sim.py` | Policy v4.1 decision engine & 3-month rupee simulation |
| `src/generate_predictions.py` | Generates `predictions.csv` at repository root |
| `artifacts/model_bundle.joblib` | Trained `0.7 LR + 0.3 Calibrated HGB` pipeline |
| `tests/` | Automated unit & API integration tests (`python -m pytest -v`) |

> **Data Handling (§10 Policy):** Raw customer and operational CSVs (`train.csv`, `test_unlabelled.csv`, `customers.csv`, etc.) are excluded via `.gitignore` and never committed to git. If you have the local data pack in the project root, you can reproduce all training and scoring artifacts with:
> ```bash
> python -m src.eda_audit
> python -m src.train
> python -m src.policy_sim
> python -m src.generate_predictions
> python -m pytest -v
> ```

---

## What We Tried, Changed & Discarded (Summary)
- **Discarded post-dispatch leakage columns (`last_service_event_type`, `pickup_scheduled_at`)**: Using them yields fake ~95%+ accuracy on historical exports (`REVERSE_PICKUP` = 100% returned) but collapses at dispatch where they are `NONE`/`INSTALL_BOOKED` or null.
- **Fixed data traps**: Deduplicated 651 `partner_feed` re-imported orders; normalized the October 2025 payment gateway 100x paise bug; flagged `000000` walk-in pincodes and negative CRM migration tenure.
- **Discarded RandomForest from final ensemble**: Calibrated `RandomForest` scored lower on expanding Time-Series CV (`0.7570` OOT AUC) and added inference latency compared to our `0.70 LogisticRegression (C=0.05) + 0.30 Calibrated HistGradientBoosting` blend (`0.7807` OOT AUC, `0.0066` ECE).
- **Changed operational policy from Blanket Hold to Shield-Safe Tiered Calls**: Simulation on Apr–Jun 2026 showed blanket holds lose **₹33,651/quarter** due to the 12% cancellation loss, whereas targeted ₹45 confirmation calls (`p >= 0.15`) + selective non-Shield holds (`p >= 0.45`) save **+₹35,992/quarter**.
