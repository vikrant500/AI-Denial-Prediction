"""GET /dashboard/metrics — top-line KPIs for the dashboard screen."""
from fastapi import APIRouter, Depends
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Claim
from ..schemas import DashboardMetrics, DriftResponse, FeedbackSummary

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/metrics", response_model=DashboardMetrics)
def metrics(db: Session = Depends(get_db)) -> DashboardMetrics:
    total = db.execute(select(func.count()).select_from(Claim)).scalar_one()

    pred_denial = db.execute(
        select(func.avg(case((Claim.predicted_class == "Denied", 1.0), else_=0.0)))
    ).scalar_one()

    actual_denial = db.execute(
        select(func.avg(case((Claim.Claim_Status == "Denied", 1.0), else_=0.0))).where(
            Claim.Claim_Status.isnot(None)
        )
    ).scalar_one()

    risk_rows = db.execute(
        select(Claim.risk_band, func.count()).group_by(Claim.risk_band)
    ).all()
    risk_band_counts = {band or "unknown": int(c) for band, c in risk_rows}
    for k in ("low", "medium", "high"):
        risk_band_counts.setdefault(k, 0)

    dept_rows = db.execute(
        select(
            Claim.Department,
            func.count().label("n"),
            func.avg(case((Claim.predicted_class == "Denied", 1.0), else_=0.0)).label("rate"),
        )
        .group_by(Claim.Department)
        .order_by(func.count().desc())
        .limit(10)
    ).all()
    department_rates = [
        {"department": d or "Unknown", "n": int(n), "predicted_denial_rate": float(r or 0.0)}
        for d, n, r in dept_rows
    ]

    # Top denial drivers — proxy: rate of denial when each flag is in its "bad" state.
    flags = [
        ("Documents_Submitted", "Incomplete"),
        ("Eligibility_Verified", "No"),
        ("Coding_Accuracy_Flag", "Incorrect"),
        ("Preauthorization_Obtained", "No"),
        ("Preauthorization_Required", "Yes"),
    ]
    drivers: list[dict[str, float | str]] = []
    for col_name, bad_state in flags:
        col = getattr(Claim, col_name)
        rate = db.execute(
            select(
                func.avg(case((Claim.predicted_class == "Denied", 1.0), else_=0.0))
            ).where(col == bad_state)
        ).scalar_one()
        n = db.execute(select(func.count()).where(col == bad_state)).scalar_one()
        drivers.append({
            "feature": col_name,
            "bad_state": bad_state,
            "predicted_denial_rate": float(rate or 0.0),
            "n": int(n),
        })
    drivers.sort(key=lambda d: d["predicted_denial_rate"], reverse=True)

    return DashboardMetrics(
        total_claims=int(total),
        predicted_denial_rate=float(pred_denial or 0.0),
        actual_denial_rate=float(actual_denial) if actual_denial is not None else None,
        risk_band_counts=risk_band_counts,
        top_denial_drivers=drivers,
        department_denial_rates=department_rates,
    )


@router.get("/drift", response_model=DriftResponse)
def drift(db: Session = Depends(get_db)) -> DriftResponse:
    """Predicted vs actual denial rate per month — a calibration-drift monitor.
    A widening predicted−actual gap over time is the signal to retrain."""
    rows = db.execute(
        select(
            Claim.Year,
            Claim.Month,
            func.count().label("n"),
            func.avg(case((Claim.predicted_class == "Denied", 1.0), else_=0.0)).label("pred"),
            func.avg(case((Claim.Claim_Status == "Denied", 1.0), else_=0.0)).label("actual"),
        )
        .where(Claim.Year.isnot(None), Claim.Month.isnot(None))
        .group_by(Claim.Year, Claim.Month)
        .order_by(Claim.Year, Claim.Month)
    ).all()

    points = []
    gaps = []
    for year, month, n, pred, actual in rows:
        pred_rate = float(pred or 0.0)
        actual_rate = float(actual) if actual is not None else None
        gap = (pred_rate - actual_rate) if actual_rate is not None else None
        if gap is not None:
            gaps.append(abs(gap))
        points.append({
            "period": f"{int(year):04d}-{int(month):02d}",
            "n": int(n),
            "predicted_denial_rate": pred_rate,
            "actual_denial_rate": actual_rate,
            "gap": gap,
        })

    overall = float(sum(gaps) / len(gaps)) if gaps else None
    return DriftResponse(points=points, overall_gap=overall)


@router.get("/score-distribution")
def score_distribution(db: Session = Depends(get_db)) -> dict:
    """Predicted probabilities + ground-truth labels for every scored claim.
    The Threshold Studio recomputes the confusion matrix client-side at any
    threshold, so the data is returned as two parallel arrays to stay compact."""
    rows = db.execute(
        select(Claim.predicted_proba, Claim.Claim_Status).where(
            Claim.predicted_proba.isnot(None)
        )
    ).all()
    proba = [round(float(p), 4) for p, _ in rows]
    actual = [1 if s == "Denied" else 0 for _, s in rows]
    return {"count": len(proba), "proba": proba, "actual": actual}


@router.get("/feedback-summary", response_model=FeedbackSummary)
def feedback_summary(db: Session = Depends(get_db)) -> FeedbackSummary:
    """Reviewer agreement with the model — a human-in-the-loop quality signal."""
    rows = db.execute(
        select(Claim.reviewer_feedback, func.count())
        .where(Claim.reviewer_feedback.isnot(None))
        .group_by(Claim.reviewer_feedback)
    ).all()
    counts = {fb: int(c) for fb, c in rows}
    agree = counts.get("agree", 0)
    disagree = counts.get("disagree", 0)
    total = agree + disagree
    return FeedbackSummary(
        total_reviewed=total,
        agree=agree,
        disagree=disagree,
        agreement_rate=(agree / total) if total else None,
    )
