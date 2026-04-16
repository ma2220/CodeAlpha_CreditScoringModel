# CodeAlpha_CreditScoringModel

A machine learning project built as part of the **CodeAlpha Machine Learning Internship**.

## Objective

Predict an individual's **creditworthiness** using past financial data, using multiple classification algorithms and evaluating them with industry-standard metrics.

## Features Used

| Feature | Description |
|---|---|
| age | Applicant's age |
| income | Annual income ($) |
| employment_years | Years in current employment |
| num_credit_lines | Number of open credit lines |
| outstanding_debt | Total outstanding debt ($) |
| debt_to_income_ratio | Debt as a fraction of income |
| num_late_payments | Count of late payments |
| credit_history_years | Length of credit history |
| num_bankruptcies | Number of bankruptcies filed |
| loan_amount | Requested loan amount ($) |
| interest_rate | Current interest rate (%) |
| collateral_value | Value of collateral offered ($) |
| payment_burden* | loan_amount / income (engineered) |
| credit_utilisation* | outstanding_debt / collateral_value (engineered) |
| risk_score* | Composite risk score (engineered) |

\* Engineered feature

## Models

- **Logistic Regression** — baseline linear classifier
- **Decision Tree** — interpretable non-linear classifier
- **Random Forest** — ensemble method (best performance)

## Evaluation Metrics

- Precision, Recall, F1-Score
- ROC-AUC (with 5-fold cross-validation)
- Confusion Matrix

## Results

| Model | ROC-AUC |
|---|---|
| Logistic Regression | ~0.87 |
| Decision Tree | ~0.86 |
| Random Forest | ~0.95 |

## Output Files

| File | Description |
|---|---|
| `eda_plots.png` | Exploratory data analysis visualisations |
| `roc_curves.png` | ROC curves for all models |
| `confusion_matrices.png` | Confusion matrices for all models |
| `feature_importance.png` | Random Forest feature importances |

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/ma2220/CodeAlpha_CreditScoringModel.git
cd CodeAlpha_CreditScoringModel

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the model
python credit_scoring_model.py
```

## Tech Stack

- Python 3.10+
- Scikit-learn
- Pandas / NumPy
- Matplotlib / Seaborn

---

**Internship**: CodeAlpha Machine Learning Internship  
**Task**: Task 1 — Credit Scoring Model
