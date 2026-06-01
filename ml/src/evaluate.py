"""Model-comparison harness: is denial prediction actually hard, or near-trivial?

Trains four classifiers (DummyClassifier, LogisticRegression, RandomForest,
XGBoost) under two encodings (label vs one-hot) and reports a head-to-head
metrics table. The point is to *quantify* the finding that the denial boundary
is near-linearly separable from a handful of submission-quality flags — so a
simple, interpretable model nearly matches gradient boosting.

Run:
    conda run -n denial-prediction python ml/src/evaluate.py

Saves:
    ml/artifacts/model_comparison.json   — full metrics matrix
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

# Allow `from features import ...` whether run as module or script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import DROP_COLS, POSITIVE_LABEL, TARGET, load_raw  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "artifacts"

RANDOM_STATE = 42
TEST_SIZE = 0.2


def _split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) for the modeling frame."""
    cat = list(df.select_dtypes(include=["object", "string"]).columns)
    num = [c for c in df.columns if c not in cat]
    return num, cat


def _load_modeling_frame() -> tuple[pd.DataFrame, pd.Series]:
    """Raw Dataset5 minus dropped cols; no encoding applied yet."""
    df = load_raw()
    df["Insurance_Provider"] = df["Insurance_Provider"].fillna("Unknown")
    y = (df.pop(TARGET) == POSITIVE_LABEL).astype(int)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    return df, y


def _label_encode(df: pd.DataFrame) -> pd.DataFrame:
    """Integer-code every string column (the production encoding — fine for trees)."""
    out = df.copy()
    for c in out.select_dtypes(include=["object", "string"]).columns:
        out[c] = out[c].astype("category").cat.codes
    return out


def _evaluate(model, X, y, *, do_cv: bool = True) -> dict:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    preds = (proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_te, proba)),
        "pr_auc": float(average_precision_score(y_te, proba)),
        "accuracy": float(accuracy_score(y_te, preds)),
        "f1": float(f1_score(y_te, preds)),
    }
    if do_cv:
        cv = cross_val_score(model, X, y, cv=5, scoring="roc_auc", n_jobs=-1)
        metrics["roc_auc_cv_mean"] = float(cv.mean())
        metrics["roc_auc_cv_std"] = float(cv.std())
    return metrics


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    df, y = _load_modeling_frame()
    num_cols, cat_cols = _split_columns(df)
    print(f"Frame: {df.shape[0]} rows, {len(num_cols)} numeric + {len(cat_cols)} categorical features")
    print(f"Class balance (Denied): {y.mean():.3f}\n")

    X_label = _label_encode(df)

    # One-hot path: scale numerics, one-hot categoricals. Proper for linear models.
    onehot = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    results: dict[str, dict] = {}

    # 1. Dummy baseline — what does "always guess the majority pattern" get you?
    print("→ DummyClassifier (most_frequent)")
    results["dummy_most_frequent"] = _evaluate(
        DummyClassifier(strategy="most_frequent"), X_label, y, do_cv=False
    )

    print("→ DummyClassifier (stratified)")
    results["dummy_stratified"] = _evaluate(
        DummyClassifier(strategy="stratified", random_state=RANDOM_STATE), X_label, y, do_cv=False
    )

    # 2. Logistic Regression on one-hot+scaled features — the interpretable contender.
    print("→ LogisticRegression (one-hot + scaled)")
    logreg = Pipeline([
        ("prep", onehot),
        ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])
    results["logreg_onehot"] = _evaluate(logreg, df, y)

    # 3. Random Forest on label-encoded features.
    print("→ RandomForest (label-encoded)")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE
    )
    results["random_forest_label"] = _evaluate(rf, X_label, y)

    # 4a. XGBoost on label-encoded features — matches the production artifact.
    print("→ XGBoost (label-encoded, production config)")
    xgb_params = dict(
        n_estimators=400, max_depth=5, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    results["xgboost_label"] = _evaluate(xgb.XGBClassifier(**xgb_params), X_label, y)

    # 4b. XGBoost on one-hot features — does proper encoding change anything?
    print("→ XGBoost (one-hot)")
    xgb_onehot = Pipeline([
        ("prep", onehot),
        ("clf", xgb.XGBClassifier(**xgb_params)),
    ])
    results["xgboost_onehot"] = _evaluate(xgb_onehot, df, y)

    # Pretty table
    print("\n" + "=" * 78)
    print(f"{'model':<26}{'roc_auc':>9}{'pr_auc':>9}{'acc':>8}{'f1':>8}{'cv_auc':>14}")
    print("-" * 78)
    for name, m in results.items():
        cv = f"{m['roc_auc_cv_mean']:.4f}±{m['roc_auc_cv_std']:.3f}" if "roc_auc_cv_mean" in m else "—"
        print(f"{name:<26}{m['roc_auc']:>9.4f}{m['pr_auc']:>9.4f}"
              f"{m['accuracy']:>8.3f}{m['f1']:>8.3f}{cv:>14}")
    print("=" * 78)

    best = max(results, key=lambda k: results[k]["roc_auc"])
    logreg_auc = results["logreg_onehot"]["roc_auc"]
    xgb_auc = results["xgboost_label"]["roc_auc"]
    gap = xgb_auc - logreg_auc
    print(f"\nBest model: {best} (ROC-AUC {results[best]['roc_auc']:.4f})")
    print(f"XGBoost − LogisticRegression gap: {gap:+.4f} ROC-AUC")
    print("Interpretation: a small gap confirms the denial boundary is near-linearly")
    print("separable — gradient boosting earns only marginal lift over a simple model.")

    payload = {
        "config": {
            "n_rows": int(df.shape[0]),
            "n_numeric": len(num_cols),
            "n_categorical": len(cat_cols),
            "denied_rate": float(y.mean()),
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
        },
        "results": results,
        "summary": {
            "best_model": best,
            "xgboost_minus_logreg_roc_auc": gap,
        },
    }
    out = ARTIFACTS / "model_comparison.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
