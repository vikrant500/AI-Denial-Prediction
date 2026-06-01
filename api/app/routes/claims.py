"""GET /claims and GET /claims/{id} — queue + drill-down for the reviewer UI."""
import json
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Claim
from ..predictor import Predictor, get_predictor
from ..schemas import ClaimListResponse, ClaimOut, ExplanationOut, FeedbackIn

router = APIRouter(prefix="/api/claims", tags=["claims"])

SortField = Literal["predicted_proba", "Total_Bill_LKR", "created_at"]


@router.get("", response_model=ClaimListResponse)
def list_claims(
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    risk_band: Literal["low", "medium", "high"] | None = None,
    department: str | None = None,
    review_status: str | None = None,
    sort: SortField = "predicted_proba",
    order: Literal["asc", "desc"] = "desc",
) -> ClaimListResponse:
    stmt = select(Claim)
    count_stmt = select(func.count()).select_from(Claim)

    if risk_band:
        stmt = stmt.where(Claim.risk_band == risk_band)
        count_stmt = count_stmt.where(Claim.risk_band == risk_band)
    if department:
        stmt = stmt.where(Claim.Department == department)
        count_stmt = count_stmt.where(Claim.Department == department)
    if review_status:
        stmt = stmt.where(Claim.review_status == review_status)
        count_stmt = count_stmt.where(Claim.review_status == review_status)

    sort_col = getattr(Claim, sort)
    stmt = stmt.order_by(sort_col.desc() if order == "desc" else sort_col.asc())
    stmt = stmt.limit(limit).offset(offset)

    total = db.execute(count_stmt).scalar_one()
    items = db.execute(stmt).scalars().all()
    return ClaimListResponse(total=total, items=[ClaimOut.model_validate(c) for c in items])


@router.get("/{claim_id}", response_model=ClaimOut)
def get_claim(claim_id: int, db: Session = Depends(get_db)) -> ClaimOut:
    claim = db.get(Claim, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    return ClaimOut.model_validate(claim)


@router.get("/{claim_id}/explanation", response_model=ExplanationOut)
def explain_existing(
    claim_id: int,
    db: Session = Depends(get_db),
    predictor: Predictor = Depends(get_predictor),
) -> ExplanationOut:
    claim = db.get(Claim, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")

    if claim.top_features_json:
        cached = json.loads(claim.top_features_json)
        return ExplanationOut(**cached)

    raw = {col.name: getattr(claim, col.name) for col in Claim.__table__.columns}
    result = predictor.explain(raw)
    claim.top_features_json = json.dumps(result)
    db.commit()
    return ExplanationOut(**result)


@router.post("/{claim_id}/feedback", response_model=ClaimOut)
def submit_feedback(
    claim_id: int, body: FeedbackIn, db: Session = Depends(get_db)
) -> ClaimOut:
    """Record reviewer agreement/disagreement with the prediction. Marks the
    claim reviewed and stores the signal for a future retraining loop."""
    claim = db.get(Claim, claim_id)
    if claim is None:
        raise HTTPException(status_code=404, detail="Claim not found")
    claim.reviewer_feedback = body.feedback
    claim.review_status = "reviewed"
    db.commit()
    db.refresh(claim)
    return ClaimOut.model_validate(claim)
