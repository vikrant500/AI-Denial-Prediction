# Denial-Prediction

An end-to-end AI system for predicting **health insurance claim denials**, built as a
university major project. It pairs an XGBoost + SHAP training pipeline with a FastAPI
inference service and a React reviewer dashboard.

## Architecture

```
ml/    Training pipeline, EDA, model comparison, calibration, fairness audit (Python, XGBoost, SHAP)
api/   FastAPI service: /predict, /explain, /claims, /dashboard (drift + feedback) — SQLite-backed
web/   React + Vite + Tailwind + shadcn frontend (insurance-reviewer persona)
data/  Source CSVs (Dataset5 is the labeled training set; Dataset4 = CMS for enrichment)
docs/  Academic project report (docs/REPORT.md)
```

## Highlights

- **0.94 ROC-AUC** XGBoost denial classifier on 50,000 labeled hospital admissions.
- **Model comparison** showing the problem is near-linearly separable — Logistic Regression
  reaches 0.9375 vs XGBoost 0.9399, so the gradient-boosted model earns only marginal lift.
- **Calibration** analysis (isotonic / Platt) with a reliability diagram; the raw model is
  already well-calibrated (ECE 0.014).
- **Fairness audit** across gender, age, insurer, and province — disparities are small under
  both demographic parity and equalized odds.
- **SHAP explanations** with deterministic, auditable reviewer guidance.
- **Nine-screen reviewer UI** with light/dark theming: Dashboard, **Score a Claim** (live
  what-if), **Batch Scoring** (CSV), Claims Queue, Claim Detail (with a reviewer feedback
  loop), **Analytics Explorer**, **Model Insights**, **Threshold Studio**, and **Monitoring**.

## Status

- [x] EDA on Dataset5 (class balance, leakage check, denial-rate analysis)
- [x] CMS Medicare per-diagnosis enrichment pipeline
- [x] XGBoost training (baseline + enriched), 5-fold CV, persisted artifacts
- [x] Model-comparison harness (Dummy / LogReg / RandomForest / XGBoost)
- [x] Probability calibration + reliability diagram
- [x] Fairness / bias audit
- [x] FastAPI service (14 endpoints) + auto-generated OpenAPI docs
- [x] SQLite seeded with 50,000 claims + one prediction each
- [x] React frontend (9 screens) + light/dark theme system
- [x] Batch CSV scoring, Analytics Explorer, Model Insights, Threshold Studio
- [x] Reviewer feedback loop + calibration-drift monitoring
- [x] 20/20 end-to-end smoke tests passing

See `docs/REPORT.md` for the full write-up and `CLAUDE.md` for developer quick-start,
locked-in decisions, and gotchas.

## Quick start

Two terminals — API then web.

```powershell
# Terminal 1 — API
conda activate denial-prediction
uvicorn api.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — web
cd web
pnpm dev
```

Open <http://localhost:5173>. The Vite dev server proxies `/api/*` to the FastAPI service.

## Setup from scratch

```powershell
# 1. Conda env + Jupyter kernel
conda env create -f ml/environment.yml
conda activate denial-prediction
python -m ipykernel install --user --name denial-prediction --display-name "Denial-Prediction"

# 2. Train + analyze (if ml/artifacts/ is empty)
python ml/src/cms_features.py     # CMS per-diagnosis lookup
python ml/src/train.py            # fits + saves model.joblib + encoders.joblib
python ml/src/evaluate.py         # model comparison
python ml/src/calibrate.py        # calibration + reliability diagram
python ml/src/fairness.py         # fairness audit

# 3. Web deps
cd web; pnpm install; cd ..
```

## Verify

```powershell
conda activate denial-prediction
python api/smoke_test.py          # expect: PASSED: 20    FAILED: 0
```
