# Proactive Telecom Customer Churn Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)((https://colab.research.google.com/drive/1Y4Xuz9GxfWQedj5wWQCl-Ap9m8jSGR1O#)

> **Predicting 30-day subscriber cancellation risk at the start of each monthly billing cycle so retention teams can intervene proactively—and profitably—before customers call to cancel.**

---

## 1. Executive Summary & Business Question

With subscriber churn hovering near **27%**[cite: 9], acquiring new customers costs significantly more than retaining existing ones[cite: 9]. Rather than sending costly retention incentives to every customer or reacting only after a cancellation call[cite: 9], this project answers three core business questions[cite: 9]:

1. **Risk Identification:** Which subscribers are most likely to churn in the next 30 days?[cite: 9]
2. **Predictive Reliability:** How accurately—and honestly—can we identify at-risk customers without data leakage?[cite: 9, 10]
3. **Financial Return:** How can we set an expected-value probability threshold to maximize net financial return on retention offers?[cite: 9, 10]

📄 **Executive Memo:** See [`PhucHoang_memo.pdf`](PhucHoang_memo.pdf) for the full business memorandum addressed to Prof. Hasan Arslan detailing the decision framework, financial ROI assumptions, and pilot rollout plan[cite: 9, 10].

---

## 2. Dataset & Leak-Proof Pipeline

* **Dataset:** IBM Telco Customer Churn dataset (`7,043` customer records; ~26.5% churn base rate).
* **Train / Test Split:** `80%` training (`5,634` rows) and `20%` stratified hold-out test (`1,409` rows)[cite: 9].
* **Data Leakage Controls:**
  * Removed `customerID` and isolated `Churn` prior to splitting[cite: 9].
  * Fit all preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) and hyperparameter tuning (`5-fold Stratified RandomizedSearchCV`) strictly inside the training pipeline[cite: 9].

---

## 3. Model Evaluation & Financial Decision Framework

### Classification Performance (Held-Out Test Set)

| Model | Test Accuracy | Test ROC AUC | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Naive Baseline** (Predict No Churn) | 73.46% | 0.5000 | Fails to catch any churners (0% recall)[cite: 9] |
| **Logistic Regression** (L2 + Scaling) | 80.55% | 0.8419 | Strong, interpretable linear benchmark[cite: 9] |
| **Tuned Gradient Boosting** | **80.27%** | **0.8440** | Best risk-ranking separation (`ROC AUC`)[cite: 9] |

### Expected-Value Retention Economics
Instead of defaulting to a `0.50` classification cutoff, outreach thresholds are evaluated using explicit business unit economics[cite: 10]:
* **Net Value of Saved Customer:** `$450`[cite: 10]
* **Retention Offer Cost:** `$65` per contacted subscriber[cite: 10]
* **Expected Save Rate (Offer Acceptance):** `30%` among contacted at-risk subscribers[cite: 10]
* **Next Step:** Run a controlled small-scale pilot to validate actual offer acceptance rates, agent capacity, and incremental lift before full deployment[cite: 10].

---

## 4. Visualizations & Explainability (`visualizations/`)

All diagnostic plots are saved in the [`visualizations/`](visualizations/) directory:

| Visualization | File | What It Shows |
| :--- | :--- | :--- |
| **Calibration Curve** | `visualizations/01_calibration_curve.png` | Compares predicted churn probabilities against observed churn rates to verify reliability for expected-value math. |
| **SHAP — High Churn Risk** | `visualizations/02_shap_waterfall_confident_churn.png` | Feature-level breakdown showing how month-to-month contracts, short tenure, and higher monthly charges drive high risk[cite: 9]. |
| **SHAP — Confident Loyal** | `visualizations/03_shap_waterfall_confident_loyal.png` | Feature-level breakdown showing how long tenure and multi-year contracts anchor retention. |
| **SHAP — Borderline Case** | `visualizations/visualizations/04_shap_waterfall_ambiguous.png` | Illustrates mixed signals (~0.50 probability) where short tenure is offset by sticky add-on services[cite: 9]. |

*(Note: Fix typo in the 4th row path to `visualizations/04_shap_waterfall_ambiguous.png` when pasting.)*

---

## 5. Repository Structure

```text
├── README.md                        # Project overview, methodology & setup guide
├── PhucHoang_notebook.ipynb         # Main Python notebook (modeling, calibration, SHAP, slice audit)
├── PhucHoang_dryrun.pdf             # Presentation deck summarizing findings & guardrails
├── visualizations/                  # Exported calibration and SHAP waterfall charts
├── PhucHoang_memo.pdf               # Executive memorandum on business strategy & ROI[cite: 9, 10]
