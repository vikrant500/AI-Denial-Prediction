"""Probability calibration of the production XGBoost model.

The raw XGBoost scores are already close to calibrated (the seeded predicted vs
actual denial-rate gap is ~1.6 pp). This quantifies that, then fits isotonic and
Platt (sigmoid) calibrators and reports whether either improves Brier score / ECE.

Run:
    conda run -n denial-prediction python ml/src/calibrate.py

Saves:
    ml/artifacts/calibration.json          — Brier + ECE, raw vs isotonic vs sigmoid
    ml/artifacts/reliability_diagram.png    — reliability curves for the report
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless — no display on the dev box
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "ml" / "artifacts"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_BINS = 10

XGB_PARAMS = dict(
    n_estimators=400, max_depth=5, learning_rate=0.08,
    subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
    random_state=RANDOM_STATE, n_jobs=-1,
)


def expected_calibration_error(y_true, proba, n_bins: int = N_BINS) -> float:
    """ECE: bin-size-weighted gap between confidence and accuracy."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(proba, bins[1:-1])
    ece = 0.0
    n = len(proba)
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        conf = proba[mask].mean()
        acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(conf - acc)
    return float(ece)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    bundle = build_dataset(enrich=True)
    X, y = bundle.X, bundle.y

    # Three-way split: train fits the model, calib fits the calibrator, test scores all.
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.4, random_state=RANDOM_STATE, stratify=y
    )
    X_cal, X_te, y_cal, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_tmp
    )
    y_te_arr = y_te.to_numpy()

    base = xgb.XGBClassifier(**XGB_PARAMS)
    base.fit(X_tr, y_tr)

    # sklearn 1.6+ removed cv="prefit"; wrap the fitted model in FrozenEstimator instead.
    from sklearn.frozen import FrozenEstimator

    methods = {"raw": base.predict_proba(X_te)[:, 1]}
    for method in ("isotonic", "sigmoid"):
        cal = CalibratedClassifierCV(FrozenEstimator(base), method=method)
        cal.fit(X_cal, y_cal)
        methods[method] = cal.predict_proba(X_te)[:, 1]

    metrics = {}
    for name, proba in methods.items():
        metrics[name] = {
            "brier": float(brier_score_loss(y_te_arr, proba)),
            "ece": expected_calibration_error(y_te_arr, proba),
            "mean_pred_denial_rate": float(proba.mean()),
        }
    actual_rate = float(y_te_arr.mean())

    print(f"Actual denial rate (test): {actual_rate:.4f}\n")
    print(f"{'method':<10}{'brier':>10}{'ece':>10}{'mean_pred':>12}")
    print("-" * 42)
    for name, m in metrics.items():
        print(f"{name:<10}{m['brier']:>10.4f}{m['ece']:>10.4f}{m['mean_pred_denial_rate']:>12.4f}")

    best = min(metrics, key=lambda k: metrics[k]["brier"])
    print(f"\nLowest Brier: {best}")
    if best == "raw":
        print("Raw XGBoost is already best-calibrated — explicit calibration is unnecessary.")
    else:
        improv = metrics["raw"]["brier"] - metrics[best]["brier"]
        print(f"{best} improves Brier by {improv:.4f} over raw scores.")

    # Reliability diagram (and capture the curve points so the UI can redraw natively)
    curves: dict[str, list[dict]] = {}
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfectly calibrated")
    for name in methods:
        frac_pos, mean_pred = calibration_curve(y_te_arr, methods[name], n_bins=N_BINS)
        curves[name] = [
            {"mean_pred": float(mp), "frac_pos": float(fp)}
            for mp, fp in zip(mean_pred, frac_pos)
        ]
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.5,
                label=f"{name} (Brier {metrics[name]['brier']:.3f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed denial frequency")
    ax.set_title("Reliability diagram — denial probability")
    ax.legend(loc="upper left")
    ax.set_aspect("equal")
    fig.tight_layout()
    png = ARTIFACTS / "reliability_diagram.png"
    fig.savefig(png, dpi=120)
    print(f"\nWrote {png}")

    payload = {
        "config": {"n_bins": N_BINS, "random_state": RANDOM_STATE,
                   "split": "60/20/20 train/calib/test"},
        "actual_denial_rate_test": actual_rate,
        "methods": metrics,
        "best_by_brier": best,
        "reliability_curves": curves,
    }
    out = ARTIFACTS / "calibration.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
