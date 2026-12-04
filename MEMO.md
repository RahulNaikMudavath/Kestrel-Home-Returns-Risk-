# Memo: Pre-Dispatch Returns Risk & Dispatch Action Plan

**To:** Ritu Deshpande, Head of D2C Operations  
**Cc:** Farhan Sheikh (Finance), Meenal Joshi (Service Desk), Tanmay Kulkarni (Data & IT)  
**Date:** December 4, 2026  
**Subject:** Don't hold orders at 95% accuracy — replace blanket holds with targeted ₹45 confirmation calls to save **~₹1.44 lakh/year**

---

### 1. The Decision
**Do not hold flagged orders across the board, and do not chase a 95% accuracy target.**  
Instead, deploy a **3-tier pre-dispatch rule** starting next week:
1. **Ship Immediately (~78% of orders):** Low-risk orders (under 15% return risk) dispatch with zero delay.
2. **Pre-Dispatch Confirmation Call (~21% of orders, ~35 calls/week):** Place a ₹45 verification call before dispatch on medium/high-risk orders — and **all** risky **Kestrel Shield** orders.
3. **Hold & Verify Only Extreme Non-Shield Risk (<0.5% of orders, <1 order/week):** Hold only non-Shield orders above 45% risk where expected return savings exceed the 12% cancellation cost. **Never auto-hold Shield members.**

---

### 2. The Number
- **What the model actually achieves before dispatch:** Using only data visible at dispatch (payment mode, Shield status, product family, promised delivery days, discount, prior returns, and city), our model ranks risky orders at **0.78 ROC-AUC** and flags **57% of all returns** inside the riskiest **22% of orders**.
- **Why "95% accuracy" is a trap:** About **11.5%** of Kestrel orders come back. Nearly half of those returns happen on normal, prepaid orders due to post-delivery surprises (installation issues, transit damage, or unexpressed buyer's remorse) that no system can see before shipping. The only way a model looks "95% accurate" on historical exports is by accidentally reading post-delivery service events (`REVERSE_PICKUP` / `INSTALL_DONE`) that **do not exist** when the warehouse packs a box. At dispatch, pushing for maximum raw accuracy (89.5%) catches only **13%** of returns.

---

### 3. The Rupees
Evaluating three months of recent orders (2,126 orders, 245 actual returns costing **₹2,81,750** at Finance's **₹1,150/return** figure, assuming 25% gross margin):

| Dispatch Strategy | Flagged / Quarter | Shield Orders Held | Returns Prevented | Action / Cancel Cost | **Net 3-Month Impact** | **Annualized** |
|---|---:|---:|---:|---:|---:|---:|
| **Do Nothing (Ship All)** | 0 | 0 | 0 | ₹0 | ₹0 | ₹0 |
| **Blanket Hold (top ~11%)** | 232 holds | 108 | ~47 | ₹87,701 lost margin | **-₹33,651 LOSS** | **-₹1.35 lakh LOSS** |
| **Recommended Tiered Plan** | **456 calls + 7 holds** | **0** | **~50** | **₹21,220** | **+₹35,992 SAVED** | **+₹1.44 lakh SAVED** |

- **Why Blanket Hold loses money:** Every held order cancels **12%** of the time. Losing margin on cancelled ₹5,000–₹20,000 appliances costs far more than ₹1,150 returns — and holding 108 high-LTV Shield members per quarter risks losing customers who buy ~3 appliances a year.
- **Zero per-order AI bill:** The model runs 100% locally on our own infrastructure (**₹0.00 API cost per order**).

---

### 4. What You Should Do Next Week
1. **Monday (Data hygiene with Tanmay):** Ensure the live warehouse feed drops `partner_feed` duplicates and normalizes payment-gateway amounts before scoring (fixing the October 2025 paise-scaling bug).
2. **Tuesday (Go-live on dispatch screen):** Have warehouse ops and Meenal's desk start using the live dispatch console on **one daily batch**, routing `PRE_DISPATCH_CALL` orders (~5 orders/day) to the confirmation queue.
3. **Wednesday–Friday (Pilot tracking with Meenal):** Track call completion rate, address/model corrections caught, and confirm zero Shield complaints.
4. **End of Week 2 (Finance review with Farhan):** Review actual return rate on called vs. uncalled orders over the first 2 weeks before expanding thresholds or adjusting call-desk capacity.
