"""Generate ml/notebooks/01_eda_dataset5.ipynb from cell definitions below.

Run once after the conda env is set up:
    conda activate denial-prediction
    python ml/src/build_eda_notebook.py
"""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ml" / "notebooks" / "01_eda_dataset5.ipynb"

cells = []

def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text))

def code(src: str) -> None:
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


md("""# Dataset5 — Exploratory Data Analysis

**Goal.** Understand the labeled healthcare claims dataset before modeling. Specifically:
1. Confirm the target (`Claim_Status`) is usable and check class balance.
2. Detect any feature that might leak the decision (set *after* the claim is judged).
3. Find which features actually move denial risk.
4. Fit a quick XGBoost baseline to confirm signal exists.

If the baseline already clears ROC-AUC ≈ 0.85, we don't need to enrich with Datasets 2/4 in v1.""")

code("""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

pd.set_option("display.max_columns", 100)
sns.set_theme(style="whitegrid", palette="deep")

DATA_DIR = Path("..").resolve().parent / "data"
print(f"Data dir: {DATA_DIR}")
""")

md("## 1. Load and inspect shape")

code("""
df = pd.read_csv(DATA_DIR / "Dataset5_Final_Healthcare_Claims_Dataset.csv")
print(f"Rows × Columns: {df.shape}")
df.head()
""")

code("""
df.info()
""")

md("## 2. Target — class balance\n\nDenials are usually the minority class. If imbalance is severe (>90/10), we'll need class weights or resampling.")

code("""
counts = df["Claim_Status"].value_counts()
pct = df["Claim_Status"].value_counts(normalize=True).mul(100).round(2)
summary = pd.DataFrame({"count": counts, "percent": pct})
print(summary)

fig, ax = plt.subplots(figsize=(6, 4))
counts.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"])
ax.set_title("Claim Status Distribution")
ax.set_ylabel("Count")
for i, v in enumerate(counts.values):
    ax.text(i, v + counts.max() * 0.01, str(v), ha="center")
plt.tight_layout()
plt.show()
""")

md("## 3. Missing values")

code("""
miss = df.isna().sum()
miss = miss[miss > 0].sort_values(ascending=False)
print(miss if len(miss) else "No missing values.")
""")

md("""## 4. Leakage check — pre- vs post-decision features

Suspect columns that *could* be set after the denial decision is made. If they're perfectly aligned with `Claim_Status`, they are leakage and must be dropped.

We treat them as pre-decision in v1 (they read like submission-time flags), but the cross-tab below will tell us if any single column predicts the label too cleanly.""")

code("""
suspect = [
    "Preauthorization_Required", "Preauthorization_Obtained",
    "Eligibility_Verified", "Documents_Submitted", "Coding_Accuracy_Flag",
]

for c in suspect:
    print(f"\\n=== {c} ===")
    ct = pd.crosstab(df[c], df["Claim_Status"], normalize="index").round(3)
    print(ct)
""")

md("## 5. Denial rate by categorical feature")

code("""
cat_cols = [
    "Department", "Patient_Gender", "Treatment_Type", "Room_Type",
    "Surgery_Performed", "Insurance_Provider", "Payment_Method",
    "Preauthorization_Required", "Preauthorization_Obtained",
    "Eligibility_Verified", "Documents_Submitted", "Coding_Accuracy_Flag",
]

fig, axes = plt.subplots(4, 3, figsize=(18, 16))
for ax, c in zip(axes.flat, cat_cols):
    rate = (
        df.groupby(c)["Claim_Status"]
        .apply(lambda s: (s == "Denied").mean())
        .sort_values(ascending=False)
    )
    rate.plot(kind="barh", ax=ax, color="#e74c3c")
    ax.set_title(f"Denial rate — {c}")
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(Denied)")
plt.tight_layout()
plt.show()
""")

md("## 6. Numerical features vs target")

code("""
num_cols = [
    "Patient_Age", "Total_Bill_LKR", "Length_of_Stay_Days",
    "Lab_Tests_Conducted", "Medication_Cost_LKR", "Doctor_Fee_LKR",
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, c in zip(axes.flat, num_cols):
    sns.boxplot(data=df, x="Claim_Status", y=c, ax=ax,
                palette={"Approved": "#2ecc71", "Denied": "#e74c3c"})
    ax.set_title(c)
plt.tight_layout()
plt.show()
""")

md("""## 7. Baseline XGBoost model

Minimal preprocessing (label-encode strings, drop identifiers), 80/20 split, XGBoost with reasonable defaults. We care about ROC-AUC and PR-AUC because the classes are imbalanced.""")

code("""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report, confusion_matrix
)
import xgboost as xgb

drop_cols = [
    "Admission_ID", "Admission_Date", "Discharge_Date",
    "Hospital_Name", "Doctor_ID", "Hospital_ID",
]
work = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

y = (work.pop("Claim_Status") == "Denied").astype(int)
for c in work.select_dtypes(include="object").columns:
    work[c] = LabelEncoder().fit_transform(work[c].astype(str))

X_tr, X_te, y_tr, y_te = train_test_split(
    work, y, test_size=0.2, random_state=42, stratify=y
)

model = xgb.XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.1,
    eval_metric="logloss", random_state=42, n_jobs=-1,
)
model.fit(X_tr, y_tr)

proba = model.predict_proba(X_te)[:, 1]
preds = (proba >= 0.5).astype(int)

print(f"ROC-AUC: {roc_auc_score(y_te, proba):.4f}")
print(f"PR-AUC:  {average_precision_score(y_te, proba):.4f}")
print()
print(classification_report(y_te, preds, target_names=["Approved", "Denied"]))
print("Confusion matrix [[TN FP] [FN TP]]:")
print(confusion_matrix(y_te, preds))
""")

code("""
imp = (
    pd.Series(model.feature_importances_, index=work.columns)
    .sort_values(ascending=False)
    .head(15)
)
fig, ax = plt.subplots(figsize=(8, 6))
imp.plot(kind="barh", ax=ax, color="#3498db")
ax.invert_yaxis()
ax.set_title("Top 15 features by XGBoost importance")
plt.tight_layout()
plt.show()
""")

md("""## 8. Takeaways

*(Filled in after running the notebook — see the executed version.)*

- Class balance:
- Leakage risk:
- Strongest predictors:
- Baseline ROC-AUC / PR-AUC:
- Decision on Dataset2/4 enrichment:""")


nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "name": "denial-prediction",
        "display_name": "Denial-Prediction",
        "language": "python",
    },
    "language_info": {"name": "python"},
}

OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"Wrote {OUT}")
