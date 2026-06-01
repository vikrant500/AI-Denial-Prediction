"""Feature pipeline: load Dataset5, join CMS per-diagnosis aggregates, encode for XGBoost.

Public API:
    load_raw()                  -> raw Dataset5 DataFrame
    load_cms_features()         -> per-diagnosis CMS aggregates
    build_dataset(enrich=True)  -> (X, y, feature_names, encoders)
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "ml" / "artifacts"

DATASET5 = DATA / "Dataset5_Final_Healthcare_Claims_Dataset.csv"
CMS_FEATS = ARTIFACTS / "cms_diagnosis_features.csv"

# Columns dropped from modeling: row id, dates, free-text names.
DROP_COLS = [
    "Admission_ID", "Admission_Date", "Discharge_Date",
    "Hospital_Name", "Doctor_ID", "Hospital_ID",
]

TARGET = "Claim_Status"
POSITIVE_LABEL = "Denied"


@dataclass
class FeatureBundle:
    X: pd.DataFrame
    y: pd.Series
    feature_names: list[str]
    encoders: dict[str, LabelEncoder]


def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATASET5)


def load_cms_features() -> pd.DataFrame:
    return pd.read_csv(CMS_FEATS)


def build_dataset(enrich: bool = True) -> FeatureBundle:
    df = load_raw()

    # Insurance_Provider has ~20% missing — explicit "Unknown" so it stays a feature.
    df["Insurance_Provider"] = df["Insurance_Provider"].fillna("Unknown")

    # Join CMS aggregates on Diagnosis. NaN propagates for unmatched diagnoses (XGBoost handles).
    if enrich:
        cms = load_cms_features()
        df = df.merge(cms, how="left", on="Diagnosis")

    y = (df.pop(TARGET) == POSITIVE_LABEL).astype(int)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # Label-encode every string column. Encoders saved so the API can apply the same map.
    encoders: dict[str, LabelEncoder] = {}
    for c in df.select_dtypes(include=["object", "string"]).columns:
        enc = LabelEncoder()
        df[c] = enc.fit_transform(df[c].astype(str))
        encoders[c] = enc

    return FeatureBundle(
        X=df,
        y=y,
        feature_names=list(df.columns),
        encoders=encoders,
    )


if __name__ == "__main__":
    bundle = build_dataset(enrich=True)
    print(f"X shape: {bundle.X.shape}")
    print(f"y class balance: {bundle.y.value_counts(normalize=True).round(3).to_dict()}")
    print(f"Features ({len(bundle.feature_names)}):")
    for name in bundle.feature_names:
        print(f"  - {name}")
