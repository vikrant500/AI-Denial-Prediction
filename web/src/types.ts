export type RiskBand = "low" | "medium" | "high"
export type PredictedClass = "Approved" | "Denied"

export interface ClaimOut {
  id: number
  admission_id: number | null

  District: string | null
  Province: string | null
  Department: string | null
  Patient_Gender: string | null
  Patient_Age: number | null
  Diagnosis: string | null
  Treatment_Type: string | null
  Doctor_Specialty: string | null
  Room_Type: string | null
  Lab_Tests_Conducted: number | null
  Surgery_Performed: string | null
  Medication_Cost_LKR: number | null
  Room_Charges_LKR: number | null
  Lab_Charges_LKR: number | null
  Doctor_Fee_LKR: number | null
  Insurance_Provider: string | null
  Payment_Method: string | null
  Total_Bill_LKR: number | null
  Length_of_Stay_Days: number | null
  Year: number | null
  Month: number | null
  Preauthorization_Required: string | null
  Preauthorization_Obtained: string | null
  Eligibility_Verified: string | null
  Documents_Submitted: string | null
  Coding_Accuracy_Flag: string | null
  Claim_Status: string | null

  predicted_proba: number | null
  predicted_class: PredictedClass | null
  risk_band: RiskBand | null
  review_status: string
  reviewer_feedback: string | null
}

export interface ClaimListResponse {
  total: number
  items: ClaimOut[]
}

export interface PredictionOut {
  predicted_proba: number
  predicted_class: PredictedClass
  risk_band: RiskBand
}

export interface FeatureContribution {
  feature: string
  value: string | number | null
  shap_value: number
  direction: "increases_denial_risk" | "decreases_denial_risk"
}

export interface ExplanationOut {
  predicted_proba: number
  predicted_class: PredictedClass
  risk_band: RiskBand
  base_value: number
  top_features: FeatureContribution[]
  suggested_fixes: string[]
}

export interface DepartmentRate {
  department: string
  n: number
  predicted_denial_rate: number
}

export interface DenialDriver {
  feature: string
  bad_state: string
  predicted_denial_rate: number
  n: number
}

export interface DashboardMetrics {
  total_claims: number
  predicted_denial_rate: number
  actual_denial_rate: number | null
  risk_band_counts: Record<string, number>
  top_denial_drivers: DenialDriver[]
  department_denial_rates: DepartmentRate[]
}

export interface DriftPoint {
  period: string
  n: number
  predicted_denial_rate: number
  actual_denial_rate: number | null
  gap: number | null
}

export interface DriftResponse {
  points: DriftPoint[]
  overall_gap: number | null
}

export interface FeedbackSummary {
  total_reviewed: number
  agree: number
  disagree: number
  agreement_rate: number | null
}

// ---- Batch scoring ----
export interface BatchPredictItem {
  index: number
  predicted_proba: number
  predicted_class: PredictedClass
  risk_band: RiskBand
}

export interface BatchPredictOut {
  count: number
  denied: number
  results: BatchPredictItem[]
}

// ---- Analytics explorer ----
export interface AnalyticsRow {
  value: string
  n: number
  predicted_denial_rate: number
  actual_denial_rate: number | null
  avg_bill: number | null
}

export interface AnalyticsResponse {
  dimension: string
  dimensions: string[]
  rows: AnalyticsRow[]
}

// ---- Threshold studio ----
export interface ScoreDistribution {
  count: number
  proba: number[]
  actual: number[]
}

// ---- Model insights ----
export interface ModelComparisonResult {
  roc_auc: number
  pr_auc: number
  accuracy: number
  f1: number
  roc_auc_cv_mean?: number
  roc_auc_cv_std?: number
}

export interface CalibrationMethod {
  brier: number
  ece: number
  mean_pred_denial_rate: number
}

export interface ReliabilityPoint {
  mean_pred: number
  frac_pos: number
}

export interface FairnessGroup {
  n: number
  selection_rate: number
  actual_rate: number
  tpr: number | null
  fpr: number | null
  fnr: number | null
}

export interface FairnessAttribute {
  groups: Record<string, FairnessGroup>
  gaps: {
    demographic_parity: number | null
    equalized_odds_fpr: number | null
    equalized_odds_tpr: number | null
  }
}

export interface ModelInsights {
  comparison: {
    results: Record<string, ModelComparisonResult>
    summary: { best_model: string; xgboost_minus_logreg_roc_auc: number }
  } | null
  calibration: {
    actual_denial_rate_test: number
    methods: Record<string, CalibrationMethod>
    best_by_brier: string
    reliability_curves: Record<string, ReliabilityPoint[]>
  } | null
  fairness: {
    attributes: Record<string, FairnessAttribute>
  } | null
  feature_importance: { feature: string; importance: number }[]
}

export interface ClaimsQuery {
  limit?: number
  offset?: number
  risk_band?: RiskBand
  department?: string
  review_status?: string
  sort?: "predicted_proba" | "Total_Bill_LKR" | "created_at"
  order?: "asc" | "desc"
}
