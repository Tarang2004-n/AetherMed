"""
Join raw MIMIC-IV Demo + Synthea extracts into one processed patient-level
table with a consistent schema, ready for:
  - the Phase 1 EDA notebook
  - the Phase 2 CTGAN synthetic-data trainer
  - schema validation via src.data_pipeline.schema

This module does NOT hit the network — it only reads files that
download_mimic_demo.py / download_synthea.py have already placed under
data/raw/. Run those first.

Usage:
    python -m src.data_pipeline.build_cohort
"""
import sys

import pandas as pd

from src.data_pipeline.config import MIMIC_DEMO_DIR, PROCESSED_DIR, SYNTHEA_DIR
from src.data_pipeline.schema import validate_patient_table


def load_mimic_patients() -> pd.DataFrame:
    path = MIMIC_DEMO_DIR / "hosp" / "patients.csv.gz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `python -m src.data_pipeline.download_mimic_demo` first."
        )
    df = pd.read_csv(path, compression="gzip")

    # MIMIC-IV Demo ships anchor_age (age at anchor_year, de-identified shift)
    # rather than a raw DOB, by design of the de-identification scheme.
    out = pd.DataFrame(
        {
            "patient_id": "mimic_" + df["subject_id"].astype(str),
            "age_years": df["anchor_age"],
            "sex": df["gender"].map({"M": "male", "F": "female"}),
            "source": "mimic_iv_demo",
        }
    )
    return out


def load_synthea_patients() -> pd.DataFrame:
    candidates = list(SYNTHEA_DIR.rglob("patients.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No patients.csv found under {SYNTHEA_DIR} — run "
            "`python -m src.data_pipeline.download_synthea` first."
        )
    df = pd.read_csv(candidates[0])

    birthdate = pd.to_datetime(df["BIRTHDATE"], errors="coerce")
    deathdate = pd.to_datetime(df.get("DEATHDATE"), errors="coerce")
    reference_date = deathdate.fillna(pd.Timestamp.today())
    age_years = ((reference_date - birthdate).dt.days / 365.25).round(1)

    out = pd.DataFrame(
        {
            "patient_id": "synthea_" + df["Id"].astype(str),
            "age_years": age_years,
            "sex": df["GENDER"].map({"M": "male", "F": "female"}),
            "source": "synthea",
        }
    )
    return out


def build_cohort() -> pd.DataFrame:
    mimic = load_mimic_patients()
    synthea = load_synthea_patients()
    cohort = pd.concat([mimic, synthea], ignore_index=True)
    cohort = cohort.dropna(subset=["age_years", "sex"]).reset_index(drop=True)
    return cohort


def main() -> int:
    try:
        cohort = build_cohort()
    except FileNotFoundError as e:
        print(f"[FAIL] {e}")
        return 1

    violations = validate_patient_table(cohort)
    if violations:
        print("[FAIL] Cohort failed schema validation:")
        for v in violations:
            print(f"  - {v}")
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "cohort.parquet"
    cohort.to_parquet(out_path, index=False)
    print(f"Wrote {len(cohort)} patients to {out_path}")
    print(cohort["source"].value_counts())
    return 0


if __name__ == "__main__":
    sys.exit(main())
