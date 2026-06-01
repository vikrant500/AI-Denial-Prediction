"""Pydantic request/response models. PascalCase fields mirror Dataset5 / model features."""
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class ClaimIn(BaseModel):
    """Input for /predict and /explain. All fields optional so the UI can submit drafts;
    the predictor fills missing categoricals with 'Unknown'."""
    District: str | None = None
    Province: str | None = None
    Department: str | None = None
    Patient_Gender: str | None = None
    Patient_Age: int | None = None
    Diagnosis: str | None = None
    Treatment_Type: str | None = None
    Doctor_Specialty: str | None = None
    Room_Type: str | None = None
    Lab_Tests_Conducted: int | None = None
    Surgery_Performed: str | None = None
    Medication_Cost_LKR: float | None = None
    Room_Charges_LKR: float | None = None
    Lab_Charges_LKR: float | None = None
    Doctor_Fee_LKR: float | None = None
    Insurance_Provider: str | None = None
    Payment_Method: str | None = None
    Total_Bill_LKR: float | None = None
    Length_of_Stay_Days: int | None = None
    Year: int | None = None
    Month: int | None = None
    Preauthorization_Required: Literal["Yes", "No"] | None = None
    Preauthorization_Obtained: Literal["Yes", "No"] | None = None
    Eligibility_Verified: Literal["Yes", "No"] | None = None
    Documents_Submitted: Literal["Complete", "Incomplete"] | None = None
    Coding_Accuracy_Flag: Literal["Correct", "Incorrect"] | None = None


class PredictionOut(BaseModel):
    predicted_proba: float = Field(..., description="Probability claim will be Denied (0-1)")
    predicted_class: Literal["Approved", "Denied"]
    risk_band: Literal["low", "medium", "high"]


class BatchPredictIn(BaseModel):
    claims: list[ClaimIn]


class BatchPredictItem(PredictionOut):
    index: int  # row position in the submitted batch


class BatchPredictOut(BaseModel):
    count: int
    denied: int
    results: list[BatchPredictItem]


class FeatureContribution(BaseModel):
    feature: str
    value: str | float | int | None
    shap_value: float
    direction: Literal["increases_denial_risk", "decreases_denial_risk"]


class ExplanationOut(PredictionOut):
    base_value: float
    top_features: list[FeatureContribution]
    suggested_fixes: list[str]


class ClaimOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    admission_id: int | None

    District: str | None
    Province: str | None
    Department: str | None
    Patient_Gender: str | None
    Patient_Age: int | None
    Diagnosis: str | None
    Treatment_Type: str | None
    Doctor_Specialty: str | None
    Room_Type: str | None
    Lab_Tests_Conducted: int | None
    Surgery_Performed: str | None
    Medication_Cost_LKR: float | None
    Room_Charges_LKR: float | None
    Lab_Charges_LKR: float | None
    Doctor_Fee_LKR: float | None
    Insurance_Provider: str | None
    Payment_Method: str | None
    Total_Bill_LKR: float | None
    Length_of_Stay_Days: int | None
    Year: int | None
    Month: int | None
    Preauthorization_Required: str | None
    Preauthorization_Obtained: str | None
    Eligibility_Verified: str | None
    Documents_Submitted: str | None
    Coding_Accuracy_Flag: str | None
    Claim_Status: str | None

    predicted_proba: float | None
    predicted_class: str | None
    risk_band: str | None
    review_status: str
    reviewer_feedback: str | None = None


class ClaimListResponse(BaseModel):
    total: int
    items: list[ClaimOut]


class DashboardMetrics(BaseModel):
    total_claims: int
    predicted_denial_rate: float
    actual_denial_rate: float | None
    risk_band_counts: dict[str, int]
    top_denial_drivers: list[dict[str, float | str]]
    department_denial_rates: list[dict[str, float | str]]


class DriftPoint(BaseModel):
    period: str  # "YYYY-MM"
    n: int
    predicted_denial_rate: float
    actual_denial_rate: float | None
    gap: float | None  # predicted − actual (calibration drift for the period)


class DriftResponse(BaseModel):
    points: list[DriftPoint]
    overall_gap: float | None  # mean |predicted − actual| across periods


class FeedbackIn(BaseModel):
    feedback: Literal["agree", "disagree"]


class FeedbackSummary(BaseModel):
    total_reviewed: int
    agree: int
    disagree: int
    agreement_rate: float | None  # agree / total_reviewed — proxy for perceived model quality
