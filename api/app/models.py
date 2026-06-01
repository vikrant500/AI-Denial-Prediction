"""ORM models. The Claim row mirrors Dataset5 fields plus stored predictions."""
from datetime import datetime, UTC
from sqlalchemy import Float, Integer, String, DateTime, Text, Index
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


def _now() -> datetime:
    return datetime.now(UTC)


class Claim(Base):
    __tablename__ = "claims"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    admission_id: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)

    # --- Dataset5 native columns (kept in PascalCase to match the model's feature names) ---
    District: Mapped[str | None] = mapped_column(String(64))
    Province: Mapped[str | None] = mapped_column(String(64))
    Department: Mapped[str | None] = mapped_column(String(64))
    Patient_Gender: Mapped[str | None] = mapped_column(String(16))
    Patient_Age: Mapped[int | None] = mapped_column(Integer)
    Diagnosis: Mapped[str | None] = mapped_column(String(64))
    Treatment_Type: Mapped[str | None] = mapped_column(String(64))
    Doctor_Specialty: Mapped[str | None] = mapped_column(String(64))
    Room_Type: Mapped[str | None] = mapped_column(String(32))
    Lab_Tests_Conducted: Mapped[int | None] = mapped_column(Integer)
    Surgery_Performed: Mapped[str | None] = mapped_column(String(16))
    Medication_Cost_LKR: Mapped[float | None] = mapped_column(Float)
    Room_Charges_LKR: Mapped[float | None] = mapped_column(Float)
    Lab_Charges_LKR: Mapped[float | None] = mapped_column(Float)
    Doctor_Fee_LKR: Mapped[float | None] = mapped_column(Float)
    Insurance_Provider: Mapped[str | None] = mapped_column(String(64))
    Payment_Method: Mapped[str | None] = mapped_column(String(32))
    Total_Bill_LKR: Mapped[float | None] = mapped_column(Float)
    Length_of_Stay_Days: Mapped[int | None] = mapped_column(Integer)
    Year: Mapped[int | None] = mapped_column(Integer)
    Month: Mapped[int | None] = mapped_column(Integer)
    Preauthorization_Required: Mapped[str | None] = mapped_column(String(8))
    Preauthorization_Obtained: Mapped[str | None] = mapped_column(String(8))
    Eligibility_Verified: Mapped[str | None] = mapped_column(String(8))
    Documents_Submitted: Mapped[str | None] = mapped_column(String(16))
    Coding_Accuracy_Flag: Mapped[str | None] = mapped_column(String(16))

    # Ground-truth label (present when seeded from Dataset5)
    Claim_Status: Mapped[str | None] = mapped_column(String(16), index=True)

    # Predictions
    predicted_proba: Mapped[float | None] = mapped_column(Float, index=True)
    predicted_class: Mapped[str | None] = mapped_column(String(16), index=True)
    risk_band: Mapped[str | None] = mapped_column(String(8), index=True)  # low / medium / high

    # Cached SHAP top-feature contributions (JSON serialized)
    top_features_json: Mapped[str | None] = mapped_column(Text)

    # Workflow
    review_status: Mapped[str] = mapped_column(String(16), default="pending", index=True)

    # Reviewer feedback on the prediction: "agree" / "disagree" / None.
    # Captured for the monitoring loop and framed as a future retraining signal.
    reviewer_feedback: Mapped[str | None] = mapped_column(String(16), index=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)


Index("ix_claims_risk_band_proba", Claim.risk_band, Claim.predicted_proba.desc())
