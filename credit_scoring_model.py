# ============================================================
# Credit Scoring Model — CodeAlpha Machine Learning Internship
# ============================================================
# Objective : Predict an individual's creditworthiness using
#             past financial data.
# Algorithms : Logistic Regression, Decision Tree, Random Forest
# Metrics    : Precision, Recall, F1-Score, ROC-AUC
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. GENERATE / LOAD DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
n_samples = 5000

data = {
    "age": np.random.randint(18, 70, n_samples),
    "income": np.random.normal(50000, 20000, n_samples).clip(10000, 200000).round(2),
    "employment_years": np.random.randint(0, 40, n_samples),
    "num_credit_lines": np.random.randint(1, 15, n_samples),
    "outstanding_debt": np.random.normal(15000, 10000, n_samples).clip(0, 100000).round(2),
    "debt_to_income_ratio": np.random.uniform(0, 1, n_samples).round(4),
    "num_late_payments": np.random.randint(0, 10, n_samples),
    "credit_history_years": np.random.randint(1, 30, n_samples),
    "num_bankruptcies": np.random.randint(0, 3, n_samples),
    "loan_amount": np.random.normal(20000, 10000, n_samples).clip(1000, 100000).round(2),
    "interest_rate": np.random.uniform(3, 25, n_samples).round(2),
    "collateral_value": np.random.normal(40000, 20000, n_samples).clip(0, 200000).round(2),
}
df = pd.DataFrame(data)

# Derive target: creditworthy (1) / not creditworthy (0)
score = (
    (df["income"] / 1000) * 0.3
    - df["outstanding_debt"] / 5000 * 0.25
    - df["num_late_payments"] * 2.5
    - df["num_bankruptcies"] * 10
    + df["credit_history_years"] * 0.5
    + df["employment_years"] * 0.4
    - df["debt_to_income_ratio"] * 20
    + np.random.normal(0, 5, n_samples)
)
df["creditworthy"] = (score > score.median()).astype(int)

print("=" * 60)
print("  CREDIT SCORING MODEL — CodeAlpha Internship")
print("=" * 60)
print(f"\nDataset shape : {df.shape}")
print(f"Class balance :\n{df['creditworthy'].value_counts()}\n")

# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
print("─" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("─" * 60)
print(df.describe().round(2))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Credit Scoring — EDA", fontsize=16, fontweight="bold")

# Income distribution by class
df.groupby("creditworthy")["income"].plot(
    kind="kde", ax=axes[0, 0], legend=True
)
axes[0, 0].set_title("Income Distribution by Creditworthiness")
axes[0, 0].set_xlabel("Income ($)")
axes[0, 0].legend(["Not Creditworthy", "Creditworthy"])

# Debt-to-Income ratio
df.groupby("creditworthy")["debt_to_income_ratio"].plot(
    kind="kde", ax=axes[0, 1], legend=True
)
axes[0, 1].set_title("Debt-to-Income Ratio by Creditworthiness")
axes[0, 1].set_xlabel("Debt-to-Income Ratio")
axes[0, 1].legend(["Not Creditworthy", "Creditworthy"])

# Late payments
df.groupby("creditworthy")["num_late_payments"].value_counts(normalize=True).unstack(
    0
).plot(kind="bar", ax=axes[1, 0])
axes[1, 0].set_title("Late Payments Distribution")
axes[1, 0].set_xlabel("Number of Late Payments")

# Correlation heatmap
corr = df.drop("creditworthy", axis=1).corr()
sns.heatmap(corr, ax=axes[1, 1], cmap="coolwarm", annot=False, linewidths=0.5)
axes[1, 1].set_title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150, bbox_inches="tight")
plt.show()
print("EDA plots saved to eda_plots.png\n")

# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING & PREPROCESSING
# ─────────────────────────────────────────────
print("─" * 60)
print("FEATURE ENGINEERING")
print("─" * 60)

# Derived features
df["payment_burden"] = df["loan_amount"] / (df["income"] + 1)
df["credit_utilisation"] = df["outstanding_debt"] / (df["collateral_value"] + 1)
df["risk_score"] = (
    df["num_late_payments"] * 2 + df["num_bankruptcies"] * 5
)

feature_cols = [
    "age", "income", "employment_years", "num_credit_lines",
    "outstanding_debt", "debt_to_income_ratio", "num_late_payments",
    "credit_history_years", "num_bankruptcies", "loan_amount",
    "interest_rate", "collateral_value",
    "payment_burden", "credit_utilisation", "risk_score",
]

X = df[feature_cols]
y = df["creditworthy"]

print(f"Features used ({len(feature_cols)}): {feature_cols}\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}\n")

# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────
print("─" * 60)
print("MODEL TRAINING")
print("─" * 60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=10,
                                                   random_state=42, n_jobs=-1),
}

results = {}
for name, model in models.items():
    X_tr = X_train_sc if name == "Logistic Regression" else X_train
    X_te = X_test_sc  if name == "Logistic Regression" else X_test

    model.fit(X_tr, y_train)
    y_pred      = model.predict(X_te)
    y_prob      = model.predict_proba(X_te)[:, 1]
    roc_auc     = roc_auc_score(y_test, y_prob)
    cv_scores   = cross_val_score(
        model,
        X_train_sc if name == "Logistic Regression" else X_train,
        y_train, cv=5, scoring="roc_auc"
    )

    results[name] = {
        "model":    model,
        "y_pred":   y_pred,
        "y_prob":   y_prob,
        "roc_auc":  roc_auc,
        "cv_mean":  cv_scores.mean(),
        "cv_std":   cv_scores.std(),
        "report":   classification_report(y_test, y_pred, output_dict=True),
    }

    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"{'─'*40}")
    print(classification_report(y_test, y_pred,
                                 target_names=["Not Creditworthy", "Creditworthy"]))
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  CV AUC   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ─────────────────────────────────────────────
# 5. MODEL COMPARISON & VISUALISATION
# ─────────────────────────────────────────────
print("\n" + "─" * 60)
print("MODEL COMPARISON SUMMARY")
print("─" * 60)
summary = pd.DataFrame({
    name: {
        "Precision (Creditworthy)": res["report"]["Creditworthy"]["precision"],
        "Recall (Creditworthy)":    res["report"]["Creditworthy"]["recall"],
        "F1-Score (Creditworthy)":  res["report"]["Creditworthy"]["f1-score"],
        "ROC-AUC":                  res["roc_auc"],
        "CV AUC (mean)":            res["cv_mean"],
    }
    for name, res in results.items()
}).T.round(4)

print(summary.to_string())

# ── Plot ROC curves ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Model Evaluation", fontsize=15, fontweight="bold")

for ax, (name, res) in zip(axes, results.items()):
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {res['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title(f"ROC Curve — {name}")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")

plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nROC curves saved to roc_curves.png")

# ── Confusion matrices ──
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Confusion Matrices", fontsize=15, fontweight="bold")

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Credit.", "Creditworthy"])
    disp.plot(ax=ax, colorbar=False)
    ax.set_title(name)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()
print("Confusion matrices saved to confusion_matrices.png")

# ── Feature importance (Random Forest) ──
rf_model = results["Random Forest"]["model"]
feat_imp = pd.Series(
    rf_model.feature_importances_, index=feature_cols
).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
feat_imp.plot(kind="bar", color="steelblue")
plt.title("Random Forest — Feature Importances", fontsize=14)
plt.ylabel("Importance")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print("Feature importance plot saved to feature_importance.png\n")

# ─────────────────────────────────────────────
# 6. BEST MODEL SELECTION
# ─────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["roc_auc"])
print("=" * 60)
print(f"  BEST MODEL  : {best_name}")
print(f"  ROC-AUC     : {results[best_name]['roc_auc']:.4f}")
print("=" * 60)
print("\nDone! All plots saved in the project directory.")
