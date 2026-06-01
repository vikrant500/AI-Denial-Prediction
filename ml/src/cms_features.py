"""Aggregate CMS Medicare (Dataset4) into per-diagnosis feature rows usable by Dataset5.

Output: ml/artifacts/cms_diagnosis_features.parquet — one row per Sri Lankan diagnosis,
columns prefixed `cms_` (mean payment, mean utilization days, mean deductible, claim count).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from diagnosis_mapping import DIAGNOSIS_TO_ICD9

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "ml" / "artifacts"

CMS_FILE = DATA / "Dataset4_CMS medicare claims.csv"
OUT_FILE = ARTIFACTS / "cms_diagnosis_features.csv"

ICD9_COLS = ["ADMTNG_ICD9_DGNS_CD"] + [f"ICD9_DGNS_CD_{i}" for i in range(1, 11)]
NUMERIC_COLS = ["CLM_PMT_AMT", "CLM_UTLZTN_DAY_CNT", "NCH_BENE_IP_DDCTBL_AMT"]


def _load_cms() -> pd.DataFrame:
    use = ICD9_COLS + NUMERIC_COLS
    df = pd.read_csv(CMS_FILE, usecols=use, dtype={c: "string" for c in ICD9_COLS})
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _match_mask(cms: pd.DataFrame, codes: list[str]) -> pd.Series:
    """True for any CMS row that lists one of `codes` in any ICD9 slot."""
    if not codes:
        return pd.Series(False, index=cms.index)
    code_set = set(codes)
    mask = pd.Series(False, index=cms.index)
    for col in ICD9_COLS:
        mask = mask | cms[col].isin(code_set)
    return mask


def build_diagnosis_features() -> pd.DataFrame:
    cms = _load_cms()
    rows = []
    for diagnosis, codes in DIAGNOSIS_TO_ICD9.items():
        mask = _match_mask(cms, codes)
        n = int(mask.sum())
        if n == 0:
            rows.append({
                "Diagnosis": diagnosis,
                "cms_claim_count": 0,
                "cms_mean_pmt_amt": np.nan,
                "cms_mean_util_days": np.nan,
                "cms_mean_deductible": np.nan,
            })
            continue
        sub = cms.loc[mask, NUMERIC_COLS]
        rows.append({
            "Diagnosis": diagnosis,
            "cms_claim_count": n,
            "cms_mean_pmt_amt": float(sub["CLM_PMT_AMT"].mean()),
            "cms_mean_util_days": float(sub["CLM_UTLZTN_DAY_CNT"].mean()),
            "cms_mean_deductible": float(sub["NCH_BENE_IP_DDCTBL_AMT"].mean()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    feats = build_diagnosis_features()
    feats.to_csv(OUT_FILE, index=False)
    print(f"Wrote {OUT_FILE}")
    print(feats.to_string(index=False))


if __name__ == "__main__":
    main()
