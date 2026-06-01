"""Quick discovery script. Prints what we need to build the enrichment pipeline:
1. Unique diagnoses in Dataset5 (with counts) — these are what we'll map to ICD9.
2. Dataset4 ICD9 column shapes + which numeric columns are worth aggregating.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

print("=" * 60)
print("Dataset5 — unique Diagnosis values")
print("=" * 60)
d5 = pd.read_csv(DATA / "Dataset5_Final_Healthcare_Claims_Dataset.csv",
                 usecols=["Diagnosis", "Treatment_Type", "Claim_Status"])
diag_counts = d5["Diagnosis"].value_counts()
print(f"\n{len(diag_counts)} unique diagnoses across {len(d5)} rows")
print(diag_counts.to_string())

print("\nDenial rate per diagnosis:")
rate = (
    d5.groupby("Diagnosis")["Claim_Status"]
    .apply(lambda s: (s == "Denied").mean())
    .sort_values(ascending=False)
)
print(rate.round(3).to_string())

print("\n" + "=" * 60)
print("Dataset5 — unique Treatment_Type values")
print("=" * 60)
print(d5["Treatment_Type"].value_counts().to_string())

print("\n" + "=" * 60)
print("Dataset4 — CMS Medicare structure")
print("=" * 60)
d4 = pd.read_csv(DATA / "Dataset4_CMS medicare claims.csv", nrows=5)
print(f"Columns ({len(d4.columns)}):")
for c in d4.columns:
    print(f"  - {c}")

print("\nDataset4 numeric column candidates for aggregation:")
d4_full = pd.read_csv(DATA / "Dataset4_CMS medicare claims.csv")
print(f"Total CMS rows: {len(d4_full)}")

candidates = [
    "CLM_PMT_AMT", "NCH_PRMRY_PYR_CLM_PD_AMT", "CLM_PASS_THRU_PER_DIEM_AMT",
    "NCH_BENE_IP_DDCTBL_AMT", "NCH_BENE_PTA_COINSRNC_LBLTY_AM",
    "CLM_UTLZTN_DAY_CNT", "CLM_DRG_CD",
]
print("\nMean of candidate numeric columns:")
for c in candidates:
    if c in d4_full.columns:
        print(f"  {c}: mean={d4_full[c].mean():.2f}, n_non_null={d4_full[c].notna().sum()}")

print("\nADMTNG_ICD9_DGNS_CD value count distribution:")
print(f"  Total non-null: {d4_full['ADMTNG_ICD9_DGNS_CD'].notna().sum()}")
print(f"  Unique codes:   {d4_full['ADMTNG_ICD9_DGNS_CD'].nunique()}")
print("\nTop 20 admitting ICD9 codes:")
print(d4_full["ADMTNG_ICD9_DGNS_CD"].value_counts().head(20).to_string())
