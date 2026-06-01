"""Load Dataset5 into SQLite, attaching predicted probability + class for each row.

Idempotent: if the `claims` table already has rows, seed() returns immediately.
Use `force=True` to wipe and reload.
"""
from __future__ import annotations
import pandas as pd
from sqlalchemy import select, func, text

from .config import settings
from .db import Base, SessionLocal, engine
from .models import Claim
from .predictor import get_predictor

DATASET_COLS = [
    "Admission_ID", "District", "Province", "Department", "Patient_Gender",
    "Patient_Age", "Diagnosis", "Treatment_Type", "Doctor_Specialty", "Room_Type",
    "Lab_Tests_Conducted", "Surgery_Performed", "Medication_Cost_LKR",
    "Room_Charges_LKR", "Lab_Charges_LKR", "Doctor_Fee_LKR",
    "Insurance_Provider", "Payment_Method", "Total_Bill_LKR", "Length_of_Stay_Days",
    "Year", "Month", "Preauthorization_Required", "Preauthorization_Obtained",
    "Eligibility_Verified", "Documents_Submitted", "Coding_Accuracy_Flag",
    "Claim_Status",
]


def seed(force: bool = False) -> int:
    """Returns the number of rows after seeding."""
    Base.metadata.create_all(engine)

    with SessionLocal() as db:
        existing = db.execute(select(func.count()).select_from(Claim)).scalar_one()
        if existing and not force:
            print(f"[seed] {existing} claims already present, skipping (use force=True to reload).")
            return existing
        if force and existing:
            db.execute(text("DELETE FROM claims"))
            db.commit()

    df = pd.read_csv(settings.dataset5_path, usecols=DATASET_COLS)
    df["Insurance_Provider"] = df["Insurance_Provider"].fillna("Unknown")
    if settings.seed_sample_size:
        df = df.sample(n=settings.seed_sample_size, random_state=42).reset_index(drop=True)

    print(f"[seed] Running predictions on {len(df)} rows...")
    preds = get_predictor().predict_batch(df.drop(columns=["Claim_Status", "Admission_ID"]))
    df["predicted_proba"] = preds["predicted_proba"].astype(float)
    df["predicted_class"] = preds["predicted_class"]
    df["risk_band"] = preds["risk_band"]

    df = df.rename(columns={"Admission_ID": "admission_id"})

    print(f"[seed] Bulk-inserting into {engine.url}...")
    rows = df.to_dict(orient="records")
    with SessionLocal() as db:
        db.bulk_insert_mappings(Claim, rows)
        db.commit()
        total = db.execute(select(func.count()).select_from(Claim)).scalar_one()
    print(f"[seed] Done. {total} claims in DB.")
    return total


if __name__ == "__main__":
    import sys
    seed(force="--force" in sys.argv)
