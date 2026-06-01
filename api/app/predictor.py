"""Wraps the trained XGBoost model + SHAP TreeExplainer for inference."""
from __future__ import annotations
import json
from functools import cached_property
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
import shap

from .config import settings


RISK_LOW = 0.33
RISK_HIGH = 0.66


def _risk_band(proba: float) -> str:
    if proba >= RISK_HIGH:
        return "high"
    if proba >= RISK_LOW:
        return "medium"
    return "low"


def _suggestion_for(feature: str, value: Any) -> str | None:
    """Map a top contributor to reviewer-actionable copy. Returns None if no template."""
    if feature == "Documents_Submitted" and value == "Incomplete":
        return "Documents are incomplete — request the missing items from the provider before submission."
    if feature == "Eligibility_Verified" and value == "No":
        return "Patient eligibility has not been verified — run an eligibility check with the insurance provider."
    if feature == "Coding_Accuracy_Flag" and value == "Incorrect":
        return "Procedure or diagnosis coding is flagged as incorrect — have a certified coder review the ICD/CPT entries."
    if feature == "Preauthorization_Required" and value == "Yes":
        return "Treatment requires preauthorization — confirm the authorization number is on file."
    if feature == "Preauthorization_Obtained" and value == "No":
        return "Preauthorization is required but not obtained — escalate to the provider to secure authorization."
    return None


class Predictor:
    """Loaded once at app startup, reused across requests."""

    def __init__(
        self,
        model_path: Path = settings.model_path,
        encoders_path: Path = settings.encoders_path,
        feature_names_path: Path = settings.feature_names_path,
        cms_features_path: Path = settings.cms_features_path,
    ) -> None:
        self.model = joblib.load(model_path)
        self.encoders: dict[str, Any] = joblib.load(encoders_path)
        self.feature_names: list[str] = json.loads(feature_names_path.read_text())
        self.cms_features = pd.read_csv(cms_features_path).set_index("Diagnosis")

    @cached_property
    def explainer(self) -> shap.TreeExplainer:
        return shap.TreeExplainer(self.model)

    def _encode_row(self, raw: dict) -> pd.DataFrame:
        """Apply CMS join + label encoders. Returns one-row DataFrame in training feature order."""
        row = dict(raw)
        row.setdefault("Insurance_Provider", "Unknown")
        if row.get("Insurance_Provider") in (None, ""):
            row["Insurance_Provider"] = "Unknown"

        # CMS aggregates
        diagnosis = row.get("Diagnosis")
        for col in self.cms_features.columns:
            if diagnosis in self.cms_features.index:
                row[col] = self.cms_features.loc[diagnosis, col]
            else:
                row[col] = np.nan

        # Build df in training-feature order, applying encoders to known string features.
        out: dict[str, Any] = {}
        for feat in self.feature_names:
            val = row.get(feat)
            enc = self.encoders.get(feat)
            if enc is not None:
                token = str(val) if val is not None else "Unknown"
                if token in enc.classes_:
                    out[feat] = int(enc.transform([token])[0])
                else:
                    # Unseen category — pick the encoded value for the first class as a fallback.
                    out[feat] = int(enc.transform([enc.classes_[0]])[0])
            else:
                out[feat] = val if val is not None else np.nan
        return pd.DataFrame([out], columns=self.feature_names)

    def predict(self, raw: dict) -> dict:
        X = self._encode_row(raw)
        proba = float(self.model.predict_proba(X)[0, 1])
        return {
            "predicted_proba": proba,
            "predicted_class": "Denied" if proba >= 0.5 else "Approved",
            "risk_band": _risk_band(proba),
        }

    def predict_batch(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Vectorized batch predict — used by the seed loader for the 50k initial rows."""
        df = frame.copy()
        if "Insurance_Provider" in df.columns:
            df["Insurance_Provider"] = df["Insurance_Provider"].fillna("Unknown").replace("", "Unknown")

        # Vectorized CMS join on Diagnosis
        cms = self.cms_features.reset_index()
        df = df.merge(cms, how="left", on="Diagnosis")

        # Assemble X in training feature order, applying encoders to known string columns
        X = pd.DataFrame(index=df.index)
        for feat in self.feature_names:
            col = df[feat] if feat in df.columns else pd.Series([np.nan] * len(df), index=df.index)
            enc = self.encoders.get(feat)
            if enc is not None:
                tokens = col.astype(str).fillna("Unknown")
                # Map unseen categories to the first class so encoder.transform never errors
                fallback = enc.classes_[0]
                tokens = tokens.where(tokens.isin(set(enc.classes_)), other=fallback)
                X[feat] = enc.transform(tokens.values)
            else:
                X[feat] = pd.to_numeric(col, errors="coerce")

        proba = self.model.predict_proba(X)[:, 1]
        out = pd.DataFrame({
            "predicted_proba": proba,
            "predicted_class": np.where(proba >= 0.5, "Denied", "Approved"),
        })
        out["risk_band"] = out["predicted_proba"].apply(_risk_band)
        return out

    def explain(self, raw: dict, top_n: int = 5) -> dict:
        X = self._encode_row(raw)
        shap_values = self.explainer.shap_values(X)
        # XGBClassifier with shap: returns 2D array (1 x n_features) for the positive class.
        contribs = np.asarray(shap_values).reshape(-1)
        base_value = float(np.asarray(self.explainer.expected_value).reshape(-1)[0])

        order = np.argsort(np.abs(contribs))[::-1][:top_n]
        top: list[dict] = []
        suggestions: list[str] = []
        for idx in order:
            feat = self.feature_names[idx]
            raw_val = raw.get(feat)
            sv = float(contribs[idx])
            top.append({
                "feature": feat,
                "value": raw_val,
                "shap_value": sv,
                "direction": "increases_denial_risk" if sv > 0 else "decreases_denial_risk",
            })
            if sv > 0:
                s = _suggestion_for(feat, raw_val)
                if s:
                    suggestions.append(s)

        proba = float(self.model.predict_proba(X)[0, 1])
        return {
            "predicted_proba": proba,
            "predicted_class": "Denied" if proba >= 0.5 else "Approved",
            "risk_band": _risk_band(proba),
            "base_value": base_value,
            "top_features": top,
            "suggested_fixes": suggestions,
        }


_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor()
    return _predictor
