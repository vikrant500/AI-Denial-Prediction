"""GET /api/analytics — interactive cohort aggregates for the Analytics Explorer."""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Claim

router = APIRouter(prefix="/api/analytics", tags=["analytics"])

# Dimension name → SQL column expression. Age band is bucketed on the fly.
_AGE_BAND = case(
    (Claim.Patient_Age < 18, "0-17"),
    (Claim.Patient_Age < 35, "18-34"),
    (Claim.Patient_Age < 50, "35-49"),
    (Claim.Patient_Age < 65, "50-64"),
    else_="65+",
)

DIMENSIONS = {
    "Department": Claim.Department,
    "Province": Claim.Province,
    "Insurance_Provider": Claim.Insurance_Provider,
    "Diagnosis": Claim.Diagnosis,
    "Treatment_Type": Claim.Treatment_Type,
    "Room_Type": Claim.Room_Type,
    "Payment_Method": Claim.Payment_Method,
    "Patient_Gender": Claim.Patient_Gender,
    "Age_Band": _AGE_BAND,
}


@router.get("")
def analytics(
    dimension: str = Query("Department"),
    db: Session = Depends(get_db),
) -> dict:
    if dimension not in DIMENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown dimension. Choose one of: {', '.join(DIMENSIONS)}",
        )
    col = DIMENSIONS[dimension]

    rows = db.execute(
        select(
            col.label("value"),
            func.count().label("n"),
            func.avg(case((Claim.predicted_class == "Denied", 1.0), else_=0.0)).label("pred"),
            func.avg(case((Claim.Claim_Status == "Denied", 1.0), else_=0.0)).label("actual"),
            func.avg(Claim.Total_Bill_LKR).label("avg_bill"),
        )
        .group_by(col)
        .order_by(func.avg(case((Claim.predicted_class == "Denied", 1.0), else_=0.0)).desc())
    ).all()

    out = [
        {
            "value": str(value) if value is not None else "Unknown",
            "n": int(n),
            "predicted_denial_rate": float(pred or 0.0),
            "actual_denial_rate": float(actual) if actual is not None else None,
            "avg_bill": float(avg_bill) if avg_bill is not None else None,
        }
        for value, n, pred, actual, avg_bill in rows
    ]
    return {"dimension": dimension, "dimensions": list(DIMENSIONS), "rows": out}
