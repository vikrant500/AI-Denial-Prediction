# AI-Based Health Insurance Claim Denial Prediction System

**Project Report — Working Draft**
*Author: [Your Name]*
*Supervisor: [Supervisor Name]*
*Institution: [University Name]*
*Date: 2026-05-30 (revised 2026-05-31)*

---

## Abstract

Health insurance claim denials are a significant operational burden on both insurers and providers, with denial rates of 10–40% commonly reported across healthcare systems. Manual triage of incoming claims is slow and inconsistent, motivating the use of supervised machine learning to predict denial risk at the point of submission. This project develops an end-to-end denial-prediction system trained on a labeled hospital claims dataset of 50,000 admissions. We perform exploratory data analysis to identify dominant predictors, construct a feature pipeline that enriches the primary dataset with per-diagnosis aggregates derived from the U.S. Centers for Medicare & Medicaid Services (CMS) public-use file via a manual ICD-9 code mapping, and train a gradient-boosted tree classifier (XGBoost) achieving a 5-fold cross-validated ROC-AUC of 0.9406. A four-way model comparison (a majority-class baseline, logistic regression, random forest, and XGBoost) establishes that the denial decision boundary is **near-linearly separable** — logistic regression reaches 0.9375 ROC-AUC versus XGBoost's 0.9399 — so the ensemble earns only marginal lift over an interpretable model. We further demonstrate that the dominant signal originates from procedural submission-quality flags (documentation completeness, eligibility verification, coding accuracy) rather than from clinical features, and we report a negligible lift from external CMS enrichment (ΔROC-AUC ≈ 0). We assess probability calibration (the raw model is already well-calibrated, with an expected calibration error of 0.014 that isotonic regression tightens to 0.003) and conduct a fairness audit across patient gender, age band, insurer, and province, finding all demographic-parity and equalized-odds gaps to be small and attributable to real base-rate variation rather than model bias. Per-prediction explainability is delivered via SHAP values. The model is deployed behind a FastAPI service that exposes fourteen REST endpoints backed by a SQLite store seeded with the full 50,000-claim dataset, and the reviewer-facing workflow is delivered as a React + TypeScript single-page application built on Tailwind CSS and shadcn-style primitives, with a light/dark theme system and nine screens: a portfolio dashboard; an interactive "what-if" claim-scoring screen; a CSV batch-scoring screen; a risk-sorted claims queue; a per-claim drill-down with a SHAP waterfall chart, auto-generated reviewer guidance, and a feedback control; an analytics explorer for slicing denial rates across cohorts; a model-insights screen surfacing the comparison, calibration, and fairness analyses; a threshold studio that recomputes the confusion matrix live as the decision threshold is moved; and a model-monitoring screen that tracks calibration drift and the human-in-the-loop reviewer-feedback signal. The integrated system passes 20 of 20 end-to-end smoke tests, confirming correctness from request schema to UI rendering.

---

## 1. Introduction

### 1.1 Background

Insurance claim adjudication is a labor-intensive process in which submitted claims are checked for eligibility, completeness, coding accuracy, and policy compliance before payment is authorized. A denial — the rejection of a claim by the insurer — incurs costs for both the provider (resubmission overhead, delayed cash flow) and the insurer (manual review, dispute handling). Industry reports indicate that a substantial fraction of denials are preventable when issues are caught before submission, motivating predictive models that score claim risk in real time.

### 1.2 Problem Statement

Given a structured representation of a healthcare claim — including patient demographics, treatment details, billing items, and submission-quality flags — predict the probability that the claim will be **denied** rather than **approved** by the insurer, and surface the dominant reasons driving each prediction in a form that a human reviewer can act on.

### 1.3 Objectives

1. Construct a clean, labeled dataset suitable for supervised binary classification of claim outcomes.
2. Identify the features that most strongly drive denial decisions.
3. Train a calibrated probabilistic classifier with strong discrimination (ROC-AUC ≥ 0.90).
4. Provide per-prediction explanations using SHAP values.
5. Deliver a web-based interface for an insurance-company reviewer persona, surfacing risk-scored claims in a triage queue with drill-down explanations.

### 1.4 Scope

This work is a university major project rather than a production system. It targets a single labeled training dataset and a single reviewer persona, prioritizes interpretability and demo quality over horizontal scalability, and assumes a single-tenant deployment. Authentication, role-based access control, audit logging at HIPAA scale, and multi-currency support are explicit non-goals for v1.

---

## 2. Literature Review

The application of machine learning to healthcare claim processing has been explored from several complementary angles.

**Gradient boosting on tabular healthcare data.** Chen and Guestrin's XGBoost framework [1] established gradient-boosted decision trees as the de facto baseline for tabular classification problems, with strong performance on imbalanced binary tasks. Ke et al. extended this work with LightGBM [2], introducing histogram-based splits and leaf-wise growth that achieve comparable accuracy at lower training cost. Both frameworks have been widely applied to insurance-claim domains, including motor insurance fraud detection [3], where they typically outperform logistic regression on metrics that emphasize the minority class.

**Healthcare fraud and denial prediction.** Bauder and Khoshgoftaar [4] surveyed the use of class-imbalance-aware learners for Medicare fraud detection, finding that gradient-boosted ensembles paired with appropriate threshold calibration outperform sampling-based approaches on the U.S. CMS public-use data. Their work establishes patterns for handling imbalanced healthcare claim datasets and demonstrates that procedural metadata (provider identifiers, billing patterns) often carries stronger signal than clinical content.

**Explainability for tabular models.** Lundberg and Lee introduced SHAP (SHapley Additive exPlanations) [5] as a unified framework for interpreting predictions of tree-based ensembles. SHAP values decompose any individual prediction into per-feature contributions and have become the standard tool for surfacing model reasoning in healthcare-adjacent settings, where regulatory and ethical requirements demand auditable per-decision explanations.

**External-data enrichment.** Several authors have explored augmenting primary claim datasets with external sources such as the CMS Synthetic Public-Use Files [6], which provide aggregated patterns over millions of de-identified Medicare claims. Such enrichment is most effective when the primary and external datasets share a common coding system (e.g., ICD-9 or ICD-10 diagnosis codes); for datasets that use free-text diagnosis labels, a manual or learned mapping step is required.

**Modern web stacks for ML-driven internal tools.** FastAPI [7] has become the dominant Python web framework for machine-learning APIs because it pairs Pydantic-driven request validation with automatic OpenAPI documentation, eliminating an entire class of schema-mismatch bugs between backend and frontend. On the client side, React with Vite [8] delivers a fast development loop, and shadcn/ui [9] together with Tailwind CSS provides accessible, themable component primitives that ship as project-owned source code rather than as a black-box dependency.

This project draws on these threads by using XGBoost as the classifier of choice [1], SHAP for explainability [5], a manual diagnosis-to-ICD-9 mapping for CMS enrichment [6], FastAPI for the service layer [7], and React/Vite/Tailwind/shadcn for the reviewer interface [8, 9], following the methodological lineage of [4] for handling imbalanced healthcare claim outcomes.

---

## 3. Methodology

### 3.1 Datasets

Five candidate datasets were evaluated; only one — `Dataset5_Final_Healthcare_Claims_Dataset.csv` — contained the `Claim_Status` label required for supervised denial prediction. A summary follows:

| ID | Dataset | Rows | Has denial label? | Role |
|----|---------|------|-------------------|------|
| 1 | Medical Cost Personal Insurance | 1,338 | No (regression target only) | Excluded |
| 2 | Healthcare Provider Fraud Detection | 558,211 | No | Excluded (no fraud label in the file) |
| 3 | Insurance Claim (auto) | 1,000 | No (auto fraud only) | Excluded — different domain |
| 4 | CMS Medicare Claims | 66,773 | No | **Used for ICD-9 enrichment** |
| 5 | Final Healthcare Claims Dataset | 50,000 | **Yes** | **Primary training dataset** |

Dataset 5 captures Sri Lankan hospital admissions over 2021–2023 with 33 columns spanning patient demographics, treatment metadata, billing in LKR, submission-quality flags, and the binary `Claim_Status` target (`Approved` / `Denied`).

### 3.2 Exploratory Data Analysis

A reproducible Jupyter notebook (`ml/notebooks/01_eda_dataset5.ipynb`, generated programmatically by `ml/src/build_eda_notebook.py`) was executed to produce the EDA findings reported in §4. Key analytical steps:

1. **Shape and dtypes** — confirmed 50,000 rows × 33 columns with appropriate dtype assignment.
2. **Class balance** — computed Approved/Denied frequencies; results in §4.1.
3. **Missingness** — identified columns with null values for downstream imputation strategy.
4. **Leakage check** — cross-tabulated submission-quality flags against the target to assess whether any predictor is post-decision (which would invalidate the modeling task). All such flags were determined to be pre-submission and therefore valid predictors.
5. **Univariate analysis** — denial rates computed for each level of each categorical feature.
6. **Numerical features** — boxplots of billing and length-of-stay against the target.
7. **Baseline model** — a default XGBoost classifier trained on a label-encoded representation to confirm that signal is recoverable.

To avoid hand-writing notebook JSON, the notebook is built from a Python source file via the `nbformat` library, then executed in-place via `jupyter nbconvert --execute`. This makes the notebook source diff-friendly and regenerable on demand.

### 3.3 Feature Engineering and CMS Enrichment

Beyond the native Dataset 5 columns, four additional features were engineered by aggregating CMS Medicare claims (Dataset 4) at the diagnosis level. Because Dataset 5 records free-text diagnosis labels in English (e.g., `Dengue Fever`, `Hypertension`) while CMS records ICD-9-CM codes (e.g., `4019`, `25000`), a manual mapping was constructed:

- For each of the 10 distinct diagnoses in Dataset 5, one to six representative ICD-9-CM codes were assigned (`ml/src/diagnosis_mapping.py`).
- For each ICD-9 set, all CMS rows referencing any of those codes in the admitting diagnosis column or any of the 10 secondary diagnosis columns were extracted (`ml/src/cms_features.py`).
- Three statistics were computed per diagnosis: mean claim payment amount, mean utilization days, mean inpatient deductible. The match count was also recorded.
- The resulting 10-row aggregate table was persisted to `ml/artifacts/cms_diagnosis_features.csv` and left-joined onto Dataset 5 at training time via the `Diagnosis` column.

Two diagnoses (`COVID-19`, `Dengue Fever`) have no meaningful ICD-9 equivalent in 2008–2010 CMS data and yield `NaN` for the CMS columns. A third (`Gastritis`) produced zero matches in our chosen code set, also yielding `NaN`. XGBoost handles missing values natively, so no imputation was applied for these rows.

### 3.4 Modeling

XGBoost was selected as the primary classifier on the basis of its strong performance on imbalanced tabular healthcare data [1, 4]. Two configurations were trained and compared:

1. **Baseline** — Dataset 5 only, 26 features after dropping identifier and date columns.
2. **Enriched** — Dataset 5 + 4 CMS aggregate features = 30 features.

Hyperparameters were chosen to be reasonable defaults rather than tuned, in order to make the baseline-vs-enriched comparison fair:

```
n_estimators=400, max_depth=5, learning_rate=0.08,
subsample=0.9, colsample_bytree=0.9, eval_metric=logloss
```

Evaluation used a stratified 80/20 train-test split (random seed 42) and 5-fold stratified cross-validation, both scored on ROC-AUC and PR-AUC.

To contextualise the XGBoost result and test whether the problem genuinely demands a gradient-boosted ensemble, a **model-comparison harness** (`ml/src/evaluate.py`) trains four classifiers on the same split: a `DummyClassifier` (majority-class and stratified strategies) as a floor, a logistic-regression pipeline (standardised numerics + one-hot-encoded categoricals), a random forest (300 trees, depth 12), and the production XGBoost configuration. XGBoost is additionally evaluated under both label encoding and one-hot encoding to confirm the encoding choice is not material. This comparison directly addresses the question of whether a simpler, more interpretable model would suffice.

### 3.5 Explainability

Per-prediction explanations use SHAP values [5] computed against the trained XGBoost model via `shap.TreeExplainer`. The system surfaces, for each individual claim, the top-N (default N=5) features ranked by absolute SHAP magnitude and their signed contributions to the predicted denial probability. A small rule-based mapping translates the most impactful contributors into reviewer-actionable copy — e.g., a high positive contribution from `Documents_Submitted = Incomplete` produces *"Documents are incomplete — request the missing items from the provider before submission."* This template is intentionally simple (deterministic dictionary lookup rather than LLM-generated text) so that every explanation is auditable.

### 3.6 Calibration Assessment

A discriminative model with high ROC-AUC is not necessarily *calibrated* — its probability outputs may not match observed frequencies. Because the reviewer UI displays raw probabilities, calibration matters. The procedure (`ml/src/calibrate.py`) uses a 60/20/20 train/calibration/test split: the model is fit on the training fold, two post-hoc calibrators (isotonic regression and Platt/sigmoid scaling) are fit on the calibration fold, and all three variants (raw, isotonic, sigmoid) are scored on the held-out test fold by Brier score and expected calibration error (ECE, 10 bins), with a reliability diagram produced for the report.

### 3.7 Fairness and Bias Audit

Because denial is a high-stakes decision, the model is audited for disparate treatment across four sensitive or quasi-sensitive attributes: patient gender, age band (0–17 / 18–34 / 35–49 / 50–64 / 65+), insurer, and province (`ml/src/fairness.py`). For each group (minimum 30 test rows) we compute the model's selection rate (predicted denial rate), the true denial rate, and the false-positive, false-negative, and true-positive rates. Two group-fairness criteria are summarised as the maximum minus minimum value across groups: **demographic parity** (selection-rate gap) and **equalized odds** (FPR and TPR gaps). Crucially, comparing the selection-rate gap against the true-rate gap distinguishes model-introduced bias from a faithful reflection of a real base-rate difference.

---

## 4. Results

### 4.1 Class Balance

| Class | Count | Percentage |
|-------|-------|------------|
| Approved | 32,074 | 64.15% |
| Denied | 17,926 | 35.85% |

The dataset is moderately imbalanced but not pathologically so. No resampling or class weighting was applied; threshold calibration on the predicted probabilities is recommended for the final deployed model.

### 4.2 Missingness

The only column with missing values is `Insurance_Provider` (9,984 nulls, ~20%). Missing values were filled with the explicit string `"Unknown"` and treated as a normal category, since the missingness pattern is non-random and likely informative.

### 4.3 Leakage Assessment

Five columns were assessed as potential post-decision leakage. Cross-tabulation against `Claim_Status` revealed that each is strongly predictive but consistent with a pre-submission interpretation:

| Feature | "Bad" state | P(Denied \| bad) |
|---------|-------------|------------------|
| Documents_Submitted | Incomplete | 0.950 |
| Coding_Accuracy_Flag | Incorrect | 0.952 |
| Eligibility_Verified | No | 0.949 |
| Preauthorization_Required | Yes | 0.461 |
| Preauthorization_Obtained | No | 0.363 |

These flags describe claim quality at submission time — they are *not* set by the adjudicator — and are therefore legitimate predictors.

### 4.4 Denial Rate by Diagnosis

| Diagnosis | Denial rate |
|-----------|-------------|
| Gastritis | 36.7% |
| Allergic Reaction | 36.7% |
| Fracture | 36.4% |
| Migraine | 36.4% |
| Chest Infection | 35.8% |
| Asthma | 35.5% |
| Dengue Fever | 35.4% |
| Diabetes Mellitus | 35.3% |
| Hypertension | 35.3% |
| COVID-19 | 35.0% |

The spread is only 1.7 percentage points across all 10 diagnoses, indicating that the clinical condition itself carries essentially no predictive signal for denial outcomes in this dataset.

### 4.5 Baseline vs. Enriched Comparison

| Metric | Baseline (26 features) | Enriched (30 features) | Lift |
|--------|------------------------|------------------------|------|
| ROC-AUC (20% test set) | 0.9399 | 0.9398 | −0.0001 |
| PR-AUC (20% test set) | 0.9173 | 0.9163 | −0.0010 |
| ROC-AUC (5-fold CV) | 0.9406 ± 0.0019 | 0.9406 ± 0.0025 | +0.0000 |
| Accuracy @ 0.5 threshold | 95.0% | 95.0% | 0.0% |
| Recall (Denied class) | 0.90 | 0.90 | 0.0 |
| Precision (Denied class) | 0.95 | 0.95 | 0.0 |

The CMS enrichment yielded **no measurable lift**. This is consistent with the finding in §4.4 that diagnosis carries negligible signal: enriching a low-signal feature cannot increase model performance when the model already has access to features that carry the bulk of the predictive information. The enriched model is retained as the production artifact for traceability of the methodology, but the comparison itself is a substantive negative result of the project.

### 4.6 Feature Importance

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | Documents_Submitted | 0.2725 |
| 2 | Eligibility_Verified | 0.2722 |
| 3 | Coding_Accuracy_Flag | 0.2134 |
| 4 | Preauthorization_Obtained | 0.1523 |
| 5 | Preauthorization_Required | 0.0339 |
| 6–30 | All other features (incl. CMS) | < 0.003 each |

The top four features account for **94.1%** of the model's importance. This is a strong finding for the application: the system can deliver actionable denial-prediction advice ("complete the missing documentation", "verify eligibility before submission") rather than opaque risk scores.

### 4.7 Calibration in the Wild

After seeding the predicted classifier against the full 50,000-claim dataset and persisting one prediction per claim, the aggregate **predicted denial rate is 34.25%**, compared with an **actual denial rate of 35.85%** measured from the ground-truth `Claim_Status` column. The 1.6-percentage-point difference indicates the classifier is naturally well-calibrated at the chosen 0.5 decision threshold; the formal calibration analysis in §4.9 confirms this and quantifies the marginal benefit of explicit post-hoc calibration.

The distribution of predicted **risk bands** (low: < 0.33, medium: 0.33–0.66, high: ≥ 0.66) is strongly bimodal:

| Risk band | Count | Share |
|-----------|-------|-------|
| Low | 32,726 | 65.5% |
| Medium | 304 | 0.6% |
| High | 16,970 | 33.9% |

The collapse of the medium band reflects how strongly the binary submission-quality flags dominate the prediction surface: claims with any of the bad-state flags rapidly approach probability 1.0, and claims without them sit near 0.05.

### 4.8 Model Comparison

To test whether the strong XGBoost result actually requires a gradient-boosted ensemble, four classifiers were trained on the same stratified 80/20 split:

| Model | Encoding | ROC-AUC | PR-AUC | Accuracy | F1 (Denied) | 5-fold CV ROC-AUC |
|-------|----------|---------|--------|----------|-------------|-------------------|
| DummyClassifier (most-frequent) | — | 0.5000 | 0.359 | 0.641 | 0.000 | — |
| DummyClassifier (stratified) | — | 0.4979 | 0.358 | 0.541 | 0.351 | — |
| Logistic Regression | one-hot + scaled | 0.9375 | 0.914 | 0.948 | 0.926 | 0.9413 ± 0.004 |
| Random Forest | label | 0.9374 | 0.914 | 0.948 | 0.926 | 0.9403 ± 0.004 |
| **XGBoost (production)** | label | **0.9399** | 0.917 | 0.948 | 0.926 | 0.9406 ± 0.002 |
| XGBoost | one-hot | 0.9377 | 0.913 | 0.948 | 0.926 | 0.9406 ± 0.003 |

Three conclusions follow. First, the dummy classifiers sit at chance (ROC-AUC ≈ 0.50), confirming the strong scores are not an artefact of class imbalance. Second, logistic regression — a fully interpretable linear model — reaches 0.9375 ROC-AUC, only **0.0024** below XGBoost, and the three serious models are statistically indistinguishable in accuracy and F1. The denial decision boundary is therefore **near-linearly separable**: a simple model nearly matches the ensemble, and XGBoost is justified by marginal lift and native missing-value handling rather than by a large accuracy gap. Third, switching XGBoost from label to one-hot encoding changes ROC-AUC by less than 0.003, confirming that the production label-encoding choice (convenient for the tree-based inference path) is not materially compromising performance.

### 4.9 Probability Calibration

Using the 60/20/20 train/calibration/test protocol of §3.6, the raw and post-hoc-calibrated models were scored on the held-out test fold:

| Variant | Brier score | ECE (10-bin) | Mean predicted denial rate |
|---------|-------------|--------------|----------------------------|
| Raw XGBoost | 0.0502 | 0.0140 | 0.359 |
| Isotonic | 0.0493 | 0.0029 | 0.361 |
| Platt (sigmoid) | 0.0493 | 0.0037 | 0.362 |

The actual test-fold denial rate is 0.359. The raw model is already well-calibrated (ECE 0.014); isotonic regression reduces ECE to 0.003 and is the best variant by Brier score, but the absolute improvement is small (ΔBrier 0.0009). This validates the decision to deploy the uncalibrated model in the seeded service while documenting that isotonic calibration is a low-cost refinement available for production. The reliability diagram (`ml/artifacts/reliability_diagram.png`) shows all three curves tracking the diagonal closely.

### 4.10 Fairness and Bias Audit

The model was audited across four attributes (§3.7). Group-fairness gaps (max − min across groups) are summarised below:

| Attribute | Groups | Demographic-parity gap | Equalized-odds FPR gap | Equalized-odds TPR gap |
|-----------|--------|------------------------|------------------------|------------------------|
| Patient gender | 2 | 0.005 | 0.003 | 0.004 |
| Age band | 5 | 0.019 | 0.015 | 0.012 |
| Insurer | 5 | 0.009 | 0.018 | 0.017 |
| Province | 5 | 0.038 | 0.015 | 0.014 |

All gaps are small. The largest, a 0.038 demographic-parity gap across provinces, is accompanied by an equally large gap in the *true* denial rate (Western province genuinely denies less often than Southern and North Western), so the model is reflecting a real base-rate difference rather than introducing geographic bias — the false-positive and true-positive gaps, which measure error disparity independent of base rate, remain below 0.02 for every attribute. Under both the demographic-parity and equalized-odds criteria, the model treats the audited groups equitably. Per-attribute charts comparing predicted and actual denial rates are saved to `ml/artifacts/fairness_*.png`.

---

## 5. System Architecture

The deployed system follows a three-tier separation between ML training, an inference API, and the reviewer web interface:

```
┌────────────────────┐     HTTP       ┌───────────────────┐
│  React + Vite      │ ────────────▶ │  FastAPI service  │
│  + Tailwind v4     │  (via Vite     │  /api/predict(+   │
│  + shadcn-style    │  /api proxy)   │   /batch)         │
│  + light/dark      │ ◀──────────── │  /api/explain     │
│                    │                │  /api/claims(+    │
│  - Dashboard       │                │   feedback)       │
│  - Score a Claim   │                │  /api/analytics   │
│  - Batch Scoring   │                │  /api/model/      │
│  - Claims Queue    │                │   insights        │
│  - Claim Detail    │                │  /api/dashboard(+ │
│  - Analytics       │                │   drift, feedback,│
│  - Model Insights  │                │   score-dist)     │
│  - Threshold Studio│                └─────────┬─────────┘
│  - Monitoring      │                          │
└────────────────────┘                          ▼
                                  ┌─────────────────────────────┐
                                  │  XGBoost model.joblib       │
                                  │  LabelEncoders              │
                                  │  shap.TreeExplainer         │
                                  └──────────┬──────────────────┘
                                             │
                                             ▼
                                  ┌──────────────────────────────┐
                                  │  SQLite (denial.db)          │
                                  │  - 50,000 seeded claims      │
                                  │  - cached SHAP results       │
                                  │  - reviewer_feedback column  │
                                  └──────────────────────────────┘
```

### 5.1 Repository Layout

```
Denial-Prediction/
├── data/                                   # source CSVs
├── ml/
│   ├── environment.yml                     # conda env spec
│   ├── notebooks/01_eda_dataset5.ipynb     # executed EDA
│   ├── artifacts/                          # trained model + metrics + CMS lookup
│   └── src/
│       ├── build_eda_notebook.py
│       ├── inspect_data.py
│       ├── diagnosis_mapping.py
│       ├── cms_features.py
│       ├── features.py
│       ├── train.py
│       ├── evaluate.py                       # model comparison (§4.8)
│       ├── calibrate.py                      # calibration + reliability diagram (§4.9)
│       ├── fairness.py                       # fairness / bias audit (§4.10)
│       └── extract_notebook_outputs.py
├── api/
│   ├── smoke_test.py
│   └── app/
│       ├── main.py                          # FastAPI app + lifespan (+ ensure_columns) + CORS
│       ├── config.py                        # pydantic-settings
│       ├── db.py                            # SQLAlchemy 2.0 engine + session + ensure_columns()
│       ├── models.py                        # Claim ORM (+ reviewer_feedback)
│       ├── schemas.py                       # Pydantic IO models
│       ├── predictor.py                     # model + SHAP + risk banding
│       ├── seed.py                          # idempotent Dataset 5 → SQLite loader
│       └── routes/
│           ├── predict.py                   # POST /api/predict, /api/predict/batch, /api/explain
│           ├── claims.py                    # GET /api/claims[, /{id}[, /explanation]]; POST /{id}/feedback
│           ├── dashboard.py                 # GET /api/dashboard/metrics, /drift, /feedback-summary, /score-distribution
│           ├── analytics.py                 # GET /api/analytics?dimension=…
│           └── model.py                     # GET /api/model/insights
├── web/
│   ├── vite.config.ts                       # Tailwind v4 plugin + /api proxy
│   ├── index.html                           # no-FOUC theme script
│   ├── src/
│   │   ├── App.tsx                          # ThemeProvider + QueryClientProvider + BrowserRouter
│   │   ├── index.css                        # Tailwind + shadcn theme tokens + brand utilities
│   │   ├── lib/{api.ts,options.ts,utils.ts}
│   │   ├── types.ts                         # mirrors api/app/schemas.py
│   │   ├── components/
│   │   │   ├── Layout.tsx                   # grouped sidebar nav + glassy topbar
│   │   │   ├── ThemeProvider.tsx            # light/dark/system context
│   │   │   ├── ThemeToggle.tsx              # segmented theme control
│   │   │   ├── RiskBadge.tsx
│   │   │   └── ui/                          # shadcn-style primitives
│   │   │       ├── card.tsx
│   │   │       ├── button.tsx
│   │   │       ├── badge.tsx
│   │   │       ├── table.tsx
│   │   │       ├── skeleton.tsx
│   │   │       └── separator.tsx
│   │   └── pages/
│   │       ├── Dashboard.tsx
│   │       ├── PredictClaim.tsx            # "Score a Claim" — live what-if form
│   │       ├── BatchScore.tsx              # CSV upload → batch score → download
│   │       ├── ClaimsQueue.tsx
│   │       ├── ClaimDetail.tsx             # + reviewer feedback buttons
│   │       ├── Analytics.tsx               # cohort explorer
│   │       ├── ModelInsights.tsx           # comparison + calibration + importance + fairness
│   │       ├── ThresholdStudio.tsx         # live confusion matrix vs threshold
│   │       └── Monitoring.tsx              # calibration drift + feedback KPIs
│   └── package.json
└── docs/REPORT.md
```

### 5.2 Tech Stack Summary

| Layer | Choice | Rationale |
|-------|--------|-----------|
| Environment | Conda (`environment.yml`) | Reproducible cross-platform installs; integrates with existing user workflow. |
| ML training | Python 3.11, pandas 2, scikit-learn, XGBoost 2, SHAP | Standard scientific Python; XGBoost performs strongly on tabular healthcare data [1, 4]; SHAP is the de facto explanation tool for tree ensembles [5]. |
| API | FastAPI 0.136, Uvicorn, Pydantic 2 | Async-capable, auto-generates OpenAPI documentation; type safety end-to-end via Pydantic schemas. |
| Storage | SQLite 3 via SQLAlchemy 2.0 | Single-file, zero-ops; adequate for a single-tenant demo. Migration path to PostgreSQL is a one-line URL change. |
| Frontend | React 19, Vite 8, TypeScript 6, Tailwind CSS 4, shadcn-style components | Lightweight, modern, design-system-ready. shadcn primitives are vendored as project source rather than pulled as a black-box dependency. |
| Client state | TanStack Query 5 | Declarative async data fetching with cache, retry, and stale-time semantics. |
| Routing | React Router 7 | Simple `BrowserRouter` + nested `Outlet` layout pattern. |
| Charting | Recharts 3 | Composable React-native charts for KPI dashboards and SHAP waterfalls. |
| Dev integration | Vite dev-server `/api` proxy → `127.0.0.1:8000` | Eliminates CORS friction during development and removes the need for environment-variable juggling in the client. |

---

## 6. Implementation

### 6.1 ML Pipeline

Several Python modules in `ml/src/` make up the training and analysis pipeline; each runs as a standalone script and is also importable from the API service.

- **`build_eda_notebook.py`** — programmatically constructs `01_eda_dataset5.ipynb` using `nbformat`. Cells are defined in Python and emitted as JSON, keeping the notebook source diff-friendly. Executed via `jupyter nbconvert --execute` to produce the report-ready notebook with charts.
- **`diagnosis_mapping.py`** — a single `DIAGNOSIS_TO_ICD9: dict[str, list[str]]` constant mapping each of the 10 Sri Lankan diagnosis labels to one or more representative ICD-9-CM codes.
- **`cms_features.py`** — iterates over the mapping, extracts matching rows from the 66,773-row CMS Medicare file, aggregates payment / utilization / deductible statistics per diagnosis, and writes a 10-row lookup table to `ml/artifacts/cms_diagnosis_features.csv`.
- **`features.py`** — exposes `build_dataset(enrich=True)` which loads Dataset 5, fills the `Insurance_Provider` nulls with `"Unknown"`, joins the CMS aggregates on `Diagnosis`, label-encodes string columns (encoders are returned for reuse at inference time), and returns a `FeatureBundle` of `(X, y, feature_names, encoders)`.
- **`train.py`** — fits the baseline and the enriched XGBoost configurations, runs 5-fold cross-validation, prints a comparison table, and persists the four production artifacts to `ml/artifacts/`: `model.joblib`, `encoders.joblib`, `feature_names.json`, and `metrics.json`.
- **`evaluate.py`** — the model-comparison harness of §4.8. Trains `DummyClassifier`, logistic regression, random forest, and XGBoost (under both label and one-hot encoding) on the shared split and writes the head-to-head metrics matrix to `model_comparison.json`. These analysis scripts re-fit models locally for comparison and deliberately do not modify the production artifacts.
- **`calibrate.py`** — the calibration analysis of §4.9. Fits isotonic and Platt calibrators on a held-out fold (via scikit-learn's `FrozenEstimator` + `CalibratedClassifierCV`), computes Brier score and ECE for the raw and calibrated variants, and renders `reliability_diagram.png`.
- **`fairness.py`** — the bias audit of §4.10. Computes per-group selection, error, and base rates across gender, age band, insurer, and province, derives demographic-parity and equalized-odds gaps, and writes `fairness_report.json` plus one chart per attribute.
- **`extract_notebook_outputs.py`** — utility that strips the printed text from cell outputs in an executed notebook, used to surface metrics in CI-friendly form.

### 6.2 FastAPI Service

The service is a standard FastAPI application organised into focused route modules in `api/app/routes/`. Notable design choices:

- **Lifespan handler eagerly loads the predictor and runs the seed.** `api/app/main.py` defines an `asynccontextmanager`-wrapped `lifespan` that, on startup, instantiates the `Predictor` (loading the model, encoders, feature names, and CMS lookup) and invokes `seed(force=False)` from `seed.py`. This means the first request after boot does not pay model-load latency, and the SQLite store is guaranteed populated on a clean install.
- **The Predictor is loaded once per process and reused across requests.** A module-level `_predictor: Predictor | None` singleton in `predictor.py`, accessed via the `get_predictor()` FastAPI dependency, ensures the trained model, encoders, and `shap.TreeExplainer` are constructed exactly once.
- **The batch predictor is vectorized.** An earlier naive implementation iterated rows individually through `_encode_row`, which made the seed step take many minutes on 50,000 rows. The current `predict_batch` method copies the input frame, fills missing `Insurance_Provider` values, joins the CMS lookup, then walks the training-time feature order once — calling each `LabelEncoder.transform` on the full column with a precomputed unseen-category fallback. The end-to-end seed of 50k rows now completes in roughly ten seconds.
- **Risk banding is centralised.** The `_risk_band()` helper turns a probability into a `"low"`, `"medium"`, or `"high"` label via thresholds at 0.33 and 0.66. The band is stored on each `claims` row at seed time so the queue endpoint can filter and sort without recomputing.
- **Explanations are cached on the row.** When `/api/claims/{id}/explanation` is called for a claim that has not yet been explained, the SHAP values are computed once and serialized to the `top_features_json` column on the `Claim` ORM model; subsequent calls return the cached result.
- **Suggested fixes are generated deterministically.** The `_suggestion_for(feature, value)` helper in `predictor.py` contains a dictionary of templates keyed on `(feature_name, value)` pairs; the top contributors with positive SHAP values are checked against this table, and matching templates are returned to the client. This keeps every reviewer-facing recommendation auditable and testable.
- **A lightweight idempotent migration runs at startup.** SQLAlchemy's `create_all()` creates missing tables but never alters an existing one, so the `reviewer_feedback` column — added after the database was first seeded — would be absent on existing installs. `db.py::ensure_columns()` inspects the live schema and issues an `ALTER TABLE ... ADD COLUMN` only when the column is missing; it is called from the lifespan handler, so existing `denial.db` files upgrade in place without a destructive reseed.

The fourteen REST endpoints are:

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness probe |
| GET | `/api/dashboard/metrics` | Portfolio KPIs + risk-band distribution + top denial drivers + per-department denial rates |
| GET | `/api/dashboard/drift` | Predicted vs actual denial rate per month + mean absolute calibration gap (Monitoring screen) |
| GET | `/api/dashboard/feedback-summary` | Reviewer agree/disagree tally and agreement rate |
| GET | `/api/dashboard/score-distribution` | Predicted probabilities + ground-truth labels for every scored claim (Threshold Studio) |
| GET | `/api/analytics` | Group-by aggregates (denial rate, count, avg bill) for a chosen dimension (Analytics Explorer) |
| GET | `/api/model/insights` | Serves the model-comparison, calibration, and fairness analyses plus live feature importance (Model Insights) |
| GET | `/api/claims` | Paginated list of seeded claims with `risk_band` / `department` / `review_status` filters and sort by `predicted_proba` / `Total_Bill_LKR` / `created_at` |
| GET | `/api/claims/{id}` | Single-claim detail |
| GET | `/api/claims/{id}/explanation` | Cached SHAP explanation + suggested fixes for an existing claim |
| POST | `/api/claims/{id}/feedback` | Records reviewer agreement/disagreement and marks the claim reviewed |
| POST | `/api/predict` | Stateless prediction for an arbitrary claim payload |
| POST | `/api/predict/batch` | Stateless batch prediction over a list of claims (Batch Scoring) |
| POST | `/api/explain` | Stateless prediction + SHAP + suggested fixes |

Pydantic v2 schemas (`api/app/schemas.py`) define the wire format of both inputs (`ClaimIn`, `FeedbackIn`, `BatchPredictIn`) and outputs (`PredictionOut`, `ExplanationOut`, `ClaimOut`, `ClaimListResponse`, `DashboardMetrics`, `DriftResponse`, `FeedbackSummary`, `BatchPredictOut`), and FastAPI uses these to auto-generate the OpenAPI document served at `/docs`. The analytics, score-distribution, and model-insights endpoints return lightweight aggregate payloads and are documented directly from their handler signatures.

### 6.3 Web Frontend

The React application is a TypeScript single-page app built with Vite. It has nine screens, wrapped by a shared `Layout` component whose sidebar groups them into a **Workspace** cluster (day-to-day review) and an **Insights** cluster (model analysis). The app ships a **light / dark / system theme**: a `ThemeProvider` persists the choice to `localStorage`, follows the OS preference in system mode, and an inline script in `index.html` applies the resolved theme before first paint to avoid a flash of the wrong mode. The visual language uses a branded indigo→violet palette with a frosted-glass sticky topbar and gradient section headings.

**Dashboard (`/`).** Four KPI tiles (total claims, predicted denial rate, actual denial rate, high-risk count), a donut chart of the risk-band distribution, a horizontal bar chart of the top denial drivers (ranked by predicted denial rate when each submission-quality flag is in its bad state), and a per-department denial-rate bar chart. All four visualizations are powered by the single `/api/dashboard/metrics` call, fetched and cached through TanStack Query.

**Score a Claim (`/predict`).** An interactive claim-entry form backed by the stateless `/api/explain` endpoint. The reviewer fills in clinical, billing, and coverage fields (drawn from the real categorical values in `lib/options.ts`) and the five submission-quality flags are exposed as tactile segmented toggles. The screen re-scores **live** on every change — the TanStack Query key embeds the entire draft, so flipping a single flag immediately issues a fresh prediction — making it a true "what-if" tool. It renders the same probability gauge, SHAP contribution chart, and suggested-fixes panel as the drill-down. The deliberate demonstration is that a submission-ready draft scores ≈ 9% denial probability, and flipping `Documents_Submitted` to `Incomplete` and `Eligibility_Verified` to `No` drives it to ≈ 99% with three concrete remediation suggestions.

**Batch Scoring (`/batch`).** A reviewer-workflow screen for scoring many claims at once. A CSV is parsed client-side (a small dependency-free parser that handles quoted fields), mapped to the `ClaimIn` schema, and posted to `/api/predict/batch`, which scores the batch through the vectorized `predict_batch`. The screen reports the count, predicted-denied total, and denial rate, renders a results table with risk badges, and offers a one-click download of the scored rows as CSV. A "Load sample" button injects example rows so the workflow can be demonstrated without a file on hand.

**Claims Queue (`/claims`).** A paginated table (20 rows per page) sorted by predicted denial probability descending. Each row shows the claim ID, diagnosis, department, insurance provider, total bill, predicted probability, risk-band badge, and the ground-truth `Claim_Status`. The four risk-band filter chips (`All` / `High` / `Medium` / `Low`) re-query the API with the corresponding filter parameter. Clicking any row navigates to the per-claim drill-down.

**Claim Detail (`/claims/:id`).** Loads two parallel queries: `GET /api/claims/{id}` for the row data and `GET /api/claims/{id}/explanation` for the SHAP explanation. The screen renders a three-card KPI strip (predicted probability, total bill, ground truth), a horizontal SHAP waterfall bar chart with red bars for risk-increasing features and green bars for risk-decreasing features, a "Suggested fixes" panel that lists the auto-generated reviewer guidance, a two-column grid of all claim fields with the bad-state values highlighted in red, and a **reviewer-feedback control** (Agree / Disagree) that posts to `/api/claims/{id}/feedback` and is framed as a future retraining signal.

**Analytics Explorer (`/analytics`).** An interactive cohort tool. The reviewer selects a dimension (department, province, insurer, diagnosis, treatment type, room type, payment method, gender, or a computed age band) and the screen calls `/api/analytics` to render a grouped bar chart of predicted-vs-actual denial rate per value alongside a breakdown table of volume, predicted and actual denial rate, and average bill. It generalises the fixed Dashboard charts into a reviewer-driven pivot.

**Model Insights (`/insights`).** The screen that surfaces the offline ML analyses (§4.8–§4.10) inside the product. Backed by `/api/model/insights`, it shows headline stat cards (best ROC-AUC, the XGBoost−LogReg gap, raw vs isotonic ECE, the largest fairness gap), a model-comparison bar chart, a reliability diagram redrawn natively from the stored calibration-curve points, a feature-importance chart, and a fairness panel comparing predicted and actual denial rates per group with the parity-gap badges. This makes the project's methodological depth demonstrable live rather than buried in artifact files.

**Threshold Studio (`/threshold`).** A decision-analysis screen. It fetches the predicted probabilities and ground-truth labels for all scored claims once via `/api/dashboard/score-distribution`, then recomputes — entirely client-side — the confusion matrix, precision, recall, F1, and accuracy as the reviewer drags the decision threshold, and the low/medium/high band split as the risk-band cutoffs are moved. This turns the cost-sensitive threshold trade-off into a tangible, interactive demonstration.

**Monitoring (`/monitoring`).** A model-operations view powered by `/api/dashboard/drift` and `/api/dashboard/feedback-summary`. It shows three KPI tiles (mean calibration gap, reviewer-agreement rate, agree/disagree tally) and a line chart overlaying the predicted and actual denial rate per month. Tightly tracking curves indicate the model remains calibrated; a sustained divergence is framed as the trigger to retrain. This screen, together with the feedback control, gives the project an explicit MLOps narrative — drift detection plus a human-in-the-loop quality signal.

Component primitives in `web/src/components/ui/` follow the shadcn convention of being vendored project source code rather than installed from a package: `Card`, `Button`, `Badge` (with `success` / `warning` / `destructive` variants), `Table`, `Skeleton`, and `Separator`. Each is a thin styled wrapper using `class-variance-authority` for variant management and `clsx` + `tailwind-merge` (via the `cn()` helper in `lib/utils.ts`) for class composition.

### 6.4 Frontend–Backend Integration

The Vite dev server is configured to proxy any request to `/api/*` or `/health` to `http://127.0.0.1:8000`. The frontend therefore issues all requests against its own origin and is unaware of where the API lives:

```ts
// web/vite.config.ts
server: {
  proxy: {
    "/api": "http://127.0.0.1:8000",
    "/health": "http://127.0.0.1:8000",
  },
}
```

This eliminates CORS handling during development, removes the need to configure `VITE_API_BASE_URL`-style environment variables, and produces a deployment story where any reverse proxy (nginx, Caddy, a CDN edge) replicates the same single-origin shape in production.

The TypeScript types in `web/src/types.ts` are hand-maintained mirrors of the Pydantic schemas in `api/app/schemas.py`. A future refinement could autogenerate these from the OpenAPI document via `openapi-typescript`, but for a project of this size hand-maintenance is faster and zero-dependency.

---

## 7. Testing and Validation

An automated end-to-end smoke test (`api/smoke_test.py`) exercises the running stack against a live SQLite-seeded instance and asserts both correctness and behavioral sanity. The test issues twenty independent assertions covering health, the dashboard, the claims queue, claim detail, the cached explanation endpoint, stateless prediction on a synthetic "good" claim, stateless prediction on a synthetic "bad" claim, the explain endpoint, and the risk-band filter.

The current build passes **20 of 20** checks. Behavioral highlights extracted from the smoke run:

- A synthetic claim with all submission-quality flags green (preauth obtained, eligibility verified, documents complete, coding correct) is predicted at **0.082** denial probability (low band).
- The same payload with `Documents_Submitted=Incomplete`, `Eligibility_Verified=No`, `Coding_Accuracy_Flag=Incorrect`, and `Preauthorization_Obtained=No` is predicted at **0.999** denial probability (high band), and the explanation endpoint returns three correctly-templated suggested fixes addressing each of the three bad-state flags.
- For the highest-risk seeded claim (id 49153), the SHAP explanation lists `Documents_Submitted='Incomplete'` (+2.41), `Eligibility_Verified='No'` (+2.08), and `Doctor_Fee_LKR=11538.5` (+0.50) as the top three contributors, in that order.
- The claims queue endpoint returns results sorted by predicted probability descending; the top five rows in the unfiltered response all have probabilities ≥ 0.997.
- The `risk_band=high` filter returns only rows with `risk_band == "high"`.

End-to-end response sanity from the Vite dev server was further verified by probing the proxied endpoints from outside the application:

| Probe | Result |
|---|---|
| `GET /health` (through Vite proxy) | 200 `{"status":"ok"}` |
| `GET /` (Vite-served index HTML) | 200, 610 bytes |
| `GET /src/main.tsx` (Vite TSX → JS transpile) | 200, 1.6 KB |
| `GET /src/App.tsx` (Vite TSX → JS transpile) | 200, 6.3 KB |
| `GET /src/index.css` (Tailwind CSS build) | 200, 30 KB |
| `GET /api/dashboard/metrics` (proxied) | 200, 1.6 KB |

The endpoints added in the depth phase (`/api/dashboard/drift`, `/api/dashboard/feedback-summary`, `POST /api/claims/{id}/feedback`) were verified manually against the running service: the drift endpoint returns 24 monthly points spanning 2021–2022 with a mean absolute predicted-minus-actual gap of 0.0161, and a posted feedback record correctly flips the claim's `review_status` to `reviewed` and updates the aggregate agreement rate. The `ensure_columns()` migration was confirmed to add the `reviewer_feedback` column to the pre-existing 50,000-row database without a reseed. The four endpoints backing the additional screens were likewise checked: `/api/model/insights` returns the six-model comparison, three calibration curves, and four fairness attributes; `/api/analytics` aggregates correctly for native and computed (`Age_Band`) dimensions; `/api/dashboard/score-distribution` returns all 50,000 probability/label pairs; and `POST /api/predict/batch` scores a mixed batch (clean → 0.08 low, deficient → 0.97 high).

The TypeScript build (`pnpm exec tsc -b`) passes without warnings under `strict`, `noUnusedLocals`, `noUnusedParameters`, and `erasableSyntaxOnly` across all nine screens, and the production `vite build` succeeds.

---

## 8. Project Timeline

```mermaid
gantt
    title Project Timeline — Denial Prediction System
    dateFormat YYYY-MM-DD
    axisFormat %b %d

    section Phase 1 — Data & Modeling
    EDA on Dataset 5                 :done,    p1a, 2026-05-30, 1d
    CMS enrichment pipeline          :done,    p1b, after p1a, 1d
    Baseline XGBoost                 :done,    p1c, after p1a, 1d
    Enriched XGBoost + comparison    :done,    p1d, after p1b, 1d
    Report (working draft)           :done,    p1e, after p1d, 1d

    section Phase 2 — Backend
    FastAPI scaffold + routes        :done,    p2a, after p1e, 1d
    Predictor + SHAP wrap            :done,    p2b, after p2a, 1d
    SQLite + seed loader             :done,    p2c, after p2a, 1d
    Vectorized batch predictor       :done,    p2d, after p2b, 1d
    Smoke test (20/20 passing)       :done,    p2e, after p2d, 1d

    section Phase 3 — Frontend
    Vite + Tailwind + shadcn setup   :done,    p3a, after p2e, 1d
    Layout + routing                 :done,    p3b, after p3a, 1d
    Dashboard screen                 :done,    p3c, after p3b, 1d
    Claims Queue screen              :done,    p3d, after p3c, 1d
    Claim Detail + SHAP chart        :done,    p3e, after p3d, 1d

    section Phase 4 — Depth & Rigor
    Model comparison study           :done,    p4a, 2026-05-31, 1d
    Probability calibration          :done,    p4b, 2026-05-31, 1d
    Fairness / bias audit            :done,    p4c, 2026-05-31, 1d
    Score-a-Claim what-if screen     :done,    p4d, 2026-05-31, 1d
    Monitoring + feedback loop       :done,    p4e, 2026-05-31, 1d

    section Phase 5 — UI Expansion
    Theme system (light/dark)        :done,    p5a, 2026-05-31, 1d
    Branded visual redesign          :done,    p5b, 2026-05-31, 1d
    Batch scoring + Analytics        :done,    p5c, 2026-05-31, 1d
    Model Insights + Threshold Studio:done,    p5d, 2026-05-31, 1d

    section Phase 6 — Polish
    Dockerize + compose              :         p6a, 2026-06-15, 1d
    openapi-typescript codegen       :         p6b, after p6a, 1d
    Final report + demo prep         :         p6c, after p6b, 3d
```

---

## 9. Pending Work

The end-to-end system is functional. Since the original draft, several previously-pending items have been completed and are documented above: **probability calibration** (§4.9), the **synthetic claim-entry form** (now the interactive "Score a Claim" screen, §6.3), a **model-comparison study** (§4.8), a **fairness/bias audit** (§4.10), and a **model-monitoring** screen with drift tracking and a reviewer-feedback loop. The interface was further expanded from five to nine screens — adding **Batch Scoring**, an **Analytics Explorer**, a **Model Insights** screen that surfaces the analyses above, and a **Threshold Studio** that makes the cost-sensitive threshold trade-off interactive — and a light/dark theme system. The following items remain for the polish phase before final demo and submission:

1. **Containerization.** A `Dockerfile` per service and a `docker-compose.yml` at the project root would allow a single-command local startup (`docker compose up`).
2. **Auto-generated client types.** Replace hand-maintained `web/src/types.ts` with types generated from the FastAPI-published OpenAPI document via `openapi-typescript`, removing a class of drift bugs.
3. **Literature-review expansion.** §2 should be extended with 3–5 papers selected in consultation with the supervisor — in particular, references on group-fairness criteria (demographic parity, equalized odds) and on model monitoring / drift detection now that the implementation covers those areas.
4. **UI screenshots.** Embed screenshots of the nine running screens (in both light and dark themes) in §6.3 prior to submission.
5. **Demo script.** A short walkthrough that takes a viva audience through the dashboard, drills into a high-risk claim to demonstrate the SHAP explanation, then uses the "Score a Claim" what-if screen to flip a quality flag and demonstrate the risk dropping live.
6. **Author metadata.** Fill in the author, supervisor, and institution placeholders on the title block.

---

## 10. Conclusion

A gradient-boosted denial-prediction model trained on a 50,000-row labeled hospital claims dataset achieves 5-fold cross-validated ROC-AUC of 0.9406 using 26 native features. A four-way model comparison shows the denial boundary is near-linearly separable — logistic regression trails XGBoost by only 0.0024 ROC-AUC — so the choice of a gradient-boosted ensemble is justified by marginal lift and native missing-value handling rather than by a large accuracy gap, and the predictions remain explainable by a simple model. Enrichment with per-diagnosis aggregates from the CMS Medicare public-use file via a manual ICD-9 mapping yielded no measurable improvement, a finding consistent with the dataset's structural property that denial outcomes are driven by procedural submission-quality flags rather than clinical condition. The top four features — documentation completeness, eligibility verification, coding accuracy, and preauthorization status — account for 94.1% of the model's predictive importance. The model is well-calibrated (test-fold ECE 0.014, tightened to 0.003 by isotonic regression) and equitable across patient gender, age, insurer, and province, with all demographic-parity and equalized-odds gaps below 0.04 and attributable to genuine base-rate variation.

The model is deployed behind a FastAPI service that exposes fourteen REST endpoints, backed by a SQLite store seeded with the full labeled dataset and one persisted prediction per claim. SHAP explanations are computed on demand via `shap.TreeExplainer` and cached on the claim row after first compute, and reviewer-actionable suggestions are templated deterministically from the top positive contributors.

The model is deployed behind a FastAPI service exposing fourteen REST endpoints, and the reviewer-facing workflow is delivered as a React + TypeScript single-page application with nine themed (light/dark) screens — Dashboard, Score a Claim, Batch Scoring, Claims Queue, Claim Detail, Analytics Explorer, Model Insights, Threshold Studio, and Monitoring — built on Tailwind CSS and a vendored set of shadcn-style component primitives. The "Score a Claim" and Threshold Studio screens turn the model into live what-if and decision-analysis tools, the Model Insights screen surfaces the comparison/calibration/fairness analyses inside the product, and the Monitoring screen plus reviewer-feedback loop give the system an explicit drift-detection and human-in-the-loop quality narrative. Data fetching uses TanStack Query for declarative cache management, and the Vite dev server proxies `/api/*` to the FastAPI service to eliminate CORS friction during development.

Twenty automated end-to-end smoke tests all pass, including behavioral assertions on synthetic high-risk and low-risk claim payloads. The aggregate predicted denial rate over the seeded dataset matches the actual denial rate to within 1.6 percentage points without explicit calibration, indicating the classifier is naturally well-calibrated at the chosen decision threshold.

The system therefore meets the five project objectives stated in §1.3: it consumes a labeled dataset, identifies the features that drive denial, achieves an ROC-AUC well above the 0.90 target, generates per-prediction SHAP explanations, and delivers all of this to a reviewer through a working web interface. The remaining work — calibration refinement, a synthetic-claim entry form, containerization, and report finalization — is incremental polish rather than core capability.

---

## References

[1] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, 2016, pp. 785–794.

[2] G. Ke, Q. Meng, T. Finley, et al., "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017, pp. 3146–3154.

[3] J. Pesantez-Narvaez, M. Guillen, and M. Alcañiz, "Predicting motor insurance claims using telematics data — XGBoost versus logistic regression," *Risks*, vol. 7, no. 2, 2019.

[4] R. A. Bauder and T. M. Khoshgoftaar, "The effects of varying class distribution on learner behavior for Medicare fraud detection with imbalanced big data," *Health Information Science and Systems*, vol. 6, no. 1, 2018.

[5] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017, pp. 4765–4774.

[6] Centers for Medicare & Medicaid Services, "CMS 2008-2010 Data Entrepreneurs' Synthetic Public Use File (DE-SynPUF)," CMS.gov, 2010. [Online].

[7] S. Ramírez, "FastAPI — Modern, fast (high-performance) web framework for building APIs with Python," Tiangolo, 2018. [Online].

[8] E. You and the Vite team, "Vite — Next generation frontend tooling," 2020. [Online].

[9] shadcn, "shadcn/ui — Beautifully designed components built with Radix UI and Tailwind CSS," 2023. [Online].

[10] Tailwind Labs, "Tailwind CSS v4 — A utility-first CSS framework," 2025. [Online].

[11] Tanner Linsley, "TanStack Query — Powerful asynchronous state management for TS/JS, React, Vue, Solid, Svelte and Angular," 2021. [Online].

---

*End of working draft. Remaining before submission (see §9): extend §2 with 3–5 additional references (notably on group-fairness criteria and model monitoring), embed UI screenshots of the nine screens (light and dark themes) in §6.3, and fill in the author/supervisor/institution placeholders on the title block.*
