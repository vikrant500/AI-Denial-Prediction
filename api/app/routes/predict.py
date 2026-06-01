"""POST /predict and POST /explain — stateless inference endpoints."""
import pandas as pd
from fastapi import APIRouter, Depends

from ..predictor import Predictor, get_predictor
from ..schemas import (
    BatchPredictIn, BatchPredictItem, BatchPredictOut,
    ClaimIn, ExplanationOut, PredictionOut,
)

router = APIRouter(prefix="/api", tags=["inference"])


@router.post("/predict", response_model=PredictionOut)
def predict(claim: ClaimIn, predictor: Predictor = Depends(get_predictor)) -> PredictionOut:
    result = predictor.predict(claim.model_dump())
    return PredictionOut(**result)


@router.post("/predict/batch", response_model=BatchPredictOut)
def predict_batch(
    body: BatchPredictIn, predictor: Predictor = Depends(get_predictor)
) -> BatchPredictOut:
    """Score a batch of claims at once (used by the CSV-upload screen)."""
    rows = [c.model_dump() for c in body.claims]
    frame = pd.DataFrame(rows)
    out = predictor.predict_batch(frame)
    results = [
        BatchPredictItem(
            index=i,
            predicted_proba=float(r.predicted_proba),
            predicted_class=str(r.predicted_class),
            risk_band=str(r.risk_band),
        )
        for i, r in enumerate(out.itertuples(index=False))
    ]
    denied = sum(1 for r in results if r.predicted_class == "Denied")
    return BatchPredictOut(count=len(results), denied=denied, results=results)


@router.post("/explain", response_model=ExplanationOut)
def explain(claim: ClaimIn, predictor: Predictor = Depends(get_predictor)) -> ExplanationOut:
    result = predictor.explain(claim.model_dump())
    return ExplanationOut(**result)
