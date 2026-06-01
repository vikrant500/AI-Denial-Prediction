"""Train XGBoost on Dataset5 (+ optional CMS enrichment), compare to baseline, save artifacts.

Run:
    conda run -n denial-prediction python ml/src/train.py

Saves:
    ml/artifacts/model.joblib        — trained classifier
    ml/artifacts/encoders.joblib     — per-column LabelEncoders
    ml/artifacts/feature_names.json  — feature order
    ml/artifacts/metrics.json        — metrics from both runs
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    roc_auc_score, average_precision_score, classification_report, confusion_matrix
)
import xgboost as xgb

from features import build_dataset

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "artifacts"

RANDOM_STATE = 42
TEST_SIZE = 0.2

MODEL_PARAMS = dict(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)


def _train_eval(X, y, label: str) -> dict:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    model = xgb.XGBClassifier(**MODEL_PARAMS)
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    preds = (proba >= 0.5).astype(int)

    cv = cross_val_score(
        xgb.XGBClassifier(**MODEL_PARAMS), X, y,
        cv=5, scoring="roc_auc", n_jobs=-1,
    )

    metrics = {
        "label": label,
        "n_features": X.shape[1],
        "roc_auc_test": float(roc_auc_score(y_te, proba)),
        "pr_auc_test":  float(average_precision_score(y_te, proba)),
        "roc_auc_cv_mean": float(cv.mean()),
        "roc_auc_cv_std":  float(cv.std()),
        "confusion_matrix": confusion_matrix(y_te, preds).tolist(),
    }

    print(f"\n=== {label} ({X.shape[1]} features) ===")
    print(f"ROC-AUC (test 20%):    {metrics['roc_auc_test']:.4f}")
    print(f"PR-AUC  (test 20%):    {metrics['pr_auc_test']:.4f}")
    print(f"ROC-AUC (5-fold CV):   {metrics['roc_auc_cv_mean']:.4f} ± {metrics['roc_auc_cv_std']:.4f}")
    print(classification_report(y_te, preds, target_names=["Approved", "Denied"]))

    return metrics, model


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    print("Loading baseline (Dataset5 only)...")
    base = build_dataset(enrich=False)
    base_metrics, _ = _train_eval(base.X, base.y, "baseline")

    print("\nLoading enriched (Dataset5 + CMS aggregates)...")
    enriched = build_dataset(enrich=True)
    enr_metrics, model = _train_eval(enriched.X, enriched.y, "enriched")

    lift_test = enr_metrics["roc_auc_test"] - base_metrics["roc_auc_test"]
    lift_cv   = enr_metrics["roc_auc_cv_mean"] - base_metrics["roc_auc_cv_mean"]
    print(f"\nLift (enriched − baseline):")
    print(f"  ROC-AUC test:  {lift_test:+.4f}")
    print(f"  ROC-AUC 5fcv:  {lift_cv:+.4f}")

    # Persist the enriched model as the production artifact
    joblib.dump(model, ARTIFACTS / "model.joblib")
    joblib.dump(enriched.encoders, ARTIFACTS / "encoders.joblib")
    (ARTIFACTS / "feature_names.json").write_text(
        json.dumps(enriched.feature_names, indent=2)
    )
    (ARTIFACTS / "metrics.json").write_text(json.dumps({
        "baseline": base_metrics,
        "enriched": enr_metrics,
        "lift": {"roc_auc_test": lift_test, "roc_auc_cv_mean": lift_cv},
    }, indent=2))

    print(f"\nArtifacts written to {ARTIFACTS}")

    # Top 15 features by importance
    imp = pd.Series(model.feature_importances_, index=enriched.feature_names) \
            .sort_values(ascending=False).head(15)
    print("\nTop 15 features by XGBoost importance:")
    print(imp.round(4).to_string())


if __name__ == "__main__":
    main()
