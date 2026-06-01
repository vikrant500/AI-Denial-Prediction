"""GET /api/model/insights — surfaces the offline ML analyses (model comparison,
calibration, fairness) plus live feature importance for the Model Insights screen."""
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from ..config import settings
from ..predictor import Predictor, get_predictor

router = APIRouter(prefix="/api/model", tags=["model"])

ARTIFACTS = settings.model_path.parent


def _load(name: str) -> Any | None:
    path: Path = ARTIFACTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text())


@router.get("/insights")
def insights(predictor: Predictor = Depends(get_predictor)) -> dict:
    # Live feature importance from the production model.
    importances = getattr(predictor.model, "feature_importances_", None)
    feature_importance = []
    if importances is not None:
        pairs = sorted(
            zip(predictor.feature_names, (float(v) for v in importances)),
            key=lambda p: p[1],
            reverse=True,
        )
        feature_importance = [
            {"feature": f, "importance": imp} for f, imp in pairs[:12]
        ]

    return {
        "comparison": _load("model_comparison.json"),
        "calibration": _load("calibration.json"),
        "fairness": _load("fairness_report.json"),
        "metrics": _load("metrics.json"),
        "feature_importance": feature_importance,
    }
