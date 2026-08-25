"""
Schema and sanity validation for patient-level tabular data.

Deliberately dependency-light (no pandera) so it's easy to read line by
line in an interview: every check is an explicit, named assertion function
that returns a list of human-readable violation strings. Empty list = pass.
"""
from __future__ import annotations

import pandas as pd

from src.data_pipeline.config import PLAUSIBLE_RANGES

REQUIRED_PATIENT_COLUMNS = {
    "patient_id",
    "age_years",
    "sex",
}


def check_required_columns(df: pd.DataFrame, required: set[str]) -> list[str]:
    missing = required - set(df.columns)
    if missing:
        return [f"missing required column(s): {sorted(missing)}"]
    return []


def check_no_negative_ages(df: pd.DataFrame) -> list[str]:
    if "age_years" not in df.columns:
        return []
    bad = df[df["age_years"] < 0]
    if len(bad):
        return [f"{len(bad)} row(s) have negative age_years"]
    return []


def check_plausible_range(df: pd.DataFrame, column: str) -> list[str]:
    if column not in df.columns or column not in PLAUSIBLE_RANGES:
        return []
    lo, hi = PLAUSIBLE_RANGES[column]
    out_of_range = df[(df[column] < lo) | (df[column] > hi)]
    if len(out_of_range):
        return [
            f"{len(out_of_range)} row(s) in '{column}' fall outside plausible "
            f"range [{lo}, {hi}]"
        ]
    return []


def check_no_duplicate_ids(df: pd.DataFrame, id_column: str = "patient_id") -> list[str]:
    if id_column not in df.columns:
        return []
    dupes = df[df.duplicated(id_column, keep=False)]
    if len(dupes):
        return [f"{dupes[id_column].nunique()} duplicated {id_column} value(s)"]
    return []


def validate_patient_table(df: pd.DataFrame) -> list[str]:
    """Run the full sanity-check suite on a patient-level DataFrame.

    Returns a list of violation strings (empty = all checks passed).
    """
    violations: list[str] = []
    violations += check_required_columns(df, REQUIRED_PATIENT_COLUMNS)

    # If required columns are missing, downstream checks would just raise
    # KeyErrors — bail out with the column error only.
    if violations:
        return violations

    violations += check_no_negative_ages(df)
    violations += check_no_duplicate_ids(df)
    for col in PLAUSIBLE_RANGES:
        violations += check_plausible_range(df, col)

    return violations
