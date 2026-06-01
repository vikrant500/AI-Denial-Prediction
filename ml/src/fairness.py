"""Fairness / bias audit of the denial-prediction model.

Insurance denial is a high-stakes decision, so we audit whether the model treats
protected and quasi-protected groups equitably. For each sensitive attribute we
report, per group:

    - selection_rate : model's predicted denial rate (demographic parity basis)
    - actual_rate    : ground-truth denial rate
    - fpr / fnr      : error rates (equalized-odds basis)
    - tpr            : recall on denials

and the max−min gap across groups. A large selection-rate gap with a small
error-rate gap means the model mirrors a real base-rate difference rather than
introducing its own bias — an important distinction for the report.

Run:
    conda run -n denial-prediction python ml/src/fairness.py

Saves:
    ml/artifacts/fairness_report.json
    ml/artifacts/fairness_<attr>.png   (one bar chart per sensitive attribute)
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import DROP_COLS, POSITIVE_LABEL, TARGET, load_raw  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "artifacts"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_GROUP = 30  # don't report groups smaller than this — noisy

XGB_PARAMS = dict(
    n_estimators=400, max_depth=5, learning_rate=0.08,
    subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
    random_state=RANDOM_STATE, n_jobs=-1,
)

SENSITIVE = ["Patient_Gender", "Age_Band", "Insurance_Provider", "Province"]


def _age_band(age: float) -> str:
    if age < 18:
        return "0-17"
    if age < 35:
        return "18-34"
    if age < 50:
        return "35-49"
    if age < 65:
        return "50-64"
    return "65+"


def _group_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n = len(y_true)
    pos = y_true == 1
    neg = ~pos
    tp = int(((y_pred == 1) & pos).sum())
    fp = int(((y_pred == 1) & neg).sum())
    fn = int(((y_pred == 0) & pos).sum())
    return {
        "n": int(n),
        "selection_rate": float((y_pred == 1).mean()),
        "actual_rate": float(pos.mean()),
        "tpr": float(tp / pos.sum()) if pos.sum() else None,
        "fpr": float(fp / neg.sum()) if neg.sum() else None,
        "fnr": float(fn / pos.sum()) if pos.sum() else None,
    }


def _gap(groups: dict, key: str) -> float | None:
    vals = [g[key] for g in groups.values() if g[key] is not None]
    return float(max(vals) - min(vals)) if len(vals) >= 2 else None


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    raw["Insurance_Provider"] = raw["Insurance_Provider"].fillna("Unknown")
    raw["Age_Band"] = raw["Patient_Age"].apply(_age_band)

    y = (raw[TARGET] == POSITIVE_LABEL).astype(int)

    # Label-encode for the model (mirrors production tree input).
    feat = raw.drop(columns=[c for c in DROP_COLS if c in raw.columns] + [TARGET, "Age_Band"])
    X = feat.copy()
    for c in X.select_dtypes(include=["object", "string"]).columns:
        X[c] = X[c].astype("category").cat.codes

    idx = np.arange(len(X))
    idx_tr, idx_te = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    model = xgb.XGBClassifier(**XGB_PARAMS)
    model.fit(X.iloc[idx_tr], y.iloc[idx_tr])
    proba = model.predict_proba(X.iloc[idx_te])[:, 1]
    y_pred = (proba >= 0.5).astype(int)
    y_true = y.iloc[idx_te].to_numpy()

    test_df = raw.iloc[idx_te].reset_index(drop=True)
    test_df = test_df.assign(_pred=y_pred, _true=y_true)

    report: dict = {
        "config": {
            "random_state": RANDOM_STATE, "test_size": TEST_SIZE,
            "min_group_size": MIN_GROUP, "n_test": int(len(y_true)),
        },
        "attributes": {},
    }

    for attr in SENSITIVE:
        groups: dict[str, dict] = {}
        for value, sub in test_df.groupby(attr):
            if len(sub) < MIN_GROUP:
                continue
            groups[str(value)] = _group_metrics(
                sub["_true"].to_numpy(), sub["_pred"].to_numpy()
            )
        if not groups:
            continue

        attr_report = {
            "groups": groups,
            "gaps": {
                "demographic_parity": _gap(groups, "selection_rate"),
                "equalized_odds_fpr": _gap(groups, "fpr"),
                "equalized_odds_tpr": _gap(groups, "tpr"),
            },
        }
        report["attributes"][attr] = attr_report

        # Chart: selection vs actual rate per group
        names = list(groups.keys())
        sel = [groups[n]["selection_rate"] for n in names]
        act = [groups[n]["actual_rate"] for n in names]
        xpos = np.arange(len(names))
        w = 0.4
        fig, ax = plt.subplots(figsize=(max(6, len(names) * 1.1), 4.5))
        ax.bar(xpos - w / 2, act, w, label="Actual denial rate", color="#94a3b8")
        ax.bar(xpos + w / 2, sel, w, label="Predicted denial rate", color="#6366f1")
        ax.set_xticks(xpos)
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_ylabel("Denial rate")
        ax.set_title(f"Denial rate by {attr} (DP gap {attr_report['gaps']['demographic_parity']:.3f})")
        ax.legend()
        fig.tight_layout()
        png = ARTIFACTS / f"fairness_{attr}.png"
        fig.savefig(png, dpi=120)
        plt.close(fig)

        print(f"\n=== {attr} ===")
        print(f"{'group':<22}{'n':>7}{'actual':>9}{'pred':>9}{'fpr':>8}{'fnr':>8}")
        for name, g in groups.items():
            fpr = f"{g['fpr']:.3f}" if g['fpr'] is not None else "—"
            fnr = f"{g['fnr']:.3f}" if g['fnr'] is not None else "—"
            print(f"{name[:21]:<22}{g['n']:>7}{g['actual_rate']:>9.3f}"
                  f"{g['selection_rate']:>9.3f}{fpr:>8}{fnr:>8}")
        gaps = attr_report["gaps"]
        print(f"  gaps → demographic-parity {gaps['demographic_parity']:.3f}"
              f" | FPR {gaps['equalized_odds_fpr']:.3f}"
              f" | TPR {gaps['equalized_odds_tpr']:.3f}")

    out = ARTIFACTS / "fairness_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out}")
    print(f"Wrote {len(report['attributes'])} fairness charts to {ARTIFACTS}")


if __name__ == "__main__":
    main()
