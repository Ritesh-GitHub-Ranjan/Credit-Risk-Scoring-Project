# Credit Risk Scoring Project

## Project Overview

This project builds a **Credit Risk Scoring Model** to predict the probability of default (`TARGET`) for loan applicants.
We use **feature engineering, data cleaning, model training (LightGBM, RandomForest), evaluation (ROC-AUC, KS, Calibration)**, and **interpretability (Permutation Importance, SHAP)**.

The pipeline replicates a typical **real-world credit scoring workflow** used in banking/fintech.

---

## Project Workflow

### 1. **Data Cleaning & Sanity Fixes**

* Handle missing values (`fillna`, impute with median).
* Fix anomalies (e.g., `DAYS_EMPLOYED == 365243` → treated as missing).
* Standardize column names (removing special chars for LightGBM compatibility).

*Reason*: Clean data avoids bias and errors in training.
*Observation*: Several anomalies in employment days, missing external sources.

---

### 2. **Feature Engineering (FE)**

* Ratios:

  * `CREDIT_INCOME_RATIO` = Credit / Income
  * `ANNUITY_INCOME_RATIO` = Annuity / Income
  * `CREDIT_TERM` = Annuity / Credit
* Demographics:

  * `AGE_YEARS` = `-DAYS_BIRTH / 365`
  * `EMP_YEARS` = Employment length in years
  * `EMPLOYED_TO_AGE` = Ratio of employment to age
* Flags:

  * `DAYS_EMPLOYED_ANOM` = anomaly marker
  * `DOC_COUNT` = Sum of document flags

*Reason*: Ratios highlight financial stress and repayment capacity.
*Observation*: High `CREDIT_INCOME_RATIO` often correlated with default.

---

### 3. **Aggregated Features (from other tables)**

* `bureau.csv`, `previous_application.csv`, `POS_CASH_balance.csv`, `installments_payments.csv`, `credit_card_balance.csv`.
* Aggregations (mean, sum, max, min, ratios) merged with main dataset.

*Reason*: Capture credit history and behavior across different loan types.
*Observation*: Past due installments strongly predictive of default.

---

### 4. **Feature Selection & Encoding**

* Numeric vs Categorical split.
* One-hot encoding (`pd.get_dummies`) for categorical.
* Align train/test columns (reindex).

*Reason*: Ensure consistent feature space between train & test.
*Observation*: After encoding, feature space expands to 30k+ columns.

---

### 5. **Model Training & Validation**

* Models tried: **LightGBM, RandomForest**.
* Split: **80/20 train/validation**, stratified on target.
* Metrics:

  * **ROC-AUC** (discrimination)
  * **KS statistic** (max separation)
  * **PR curve** (handling imbalance)
  * **Calibration** (probability reliability)

*Reason*: Credit scoring requires both discrimination & calibration.
*Observation*: LightGBM achieved higher ROC-AUC (~0.75–0.78) vs baseline.

---

### 6. **Feature Importance & Interpretability**

* **Tree-based Feature Importance** (from LightGBM).
* **Permutation Importance** (on top features, sampled to save memory).
* **SHAP values** (global + local explanations).

*Reason*: Regulators require interpretability in credit scoring.
*Observation*: External sources (`EXT_SOURCE_1/2/3`), income ratios, and payment history are top predictors.

---

### 7. **Model Saving & Inference**

* Saved trained model (`joblib`).
* Saved feature list for consistent inference.
* Aligned test set → generated predictions → submission file.

*Reason*: Ensures reproducibility & deployment readiness.
*Observation*: Submission file includes `SK_ID_CURR` + predicted probability of default.

---

### 8. **Performance Visualization**

* **Accuracy Comparison (Train vs Validation)**
* **ROC Curve**
* **PR Curve**
* **Calibration Plot**

*Reason*: Visualization helps communicate model quality.
*Observation*: Model shows some overfitting (train > validation accuracy), but still generalizes well.

---

## Results Summary

* **Train ROC-AUC**: ~0.80+
* **Validation ROC-AUC**: ~0.75–0.78
* **KS Statistic**: ~0.35–0.40
* **Brier Score**: Low → probabilities are well-calibrated

---

## Outputs

* `final_credit_model.joblib` → trained model
* `model_features.csv` → feature list
* `submission_example.csv` → final predictions
* `accuracy_comparison.png` → bar chart
* `roc_curve.png` → ROC curve

---
