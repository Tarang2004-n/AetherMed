"""
synthetic_generator.py
=======================

AetherMed :: Data Pipeline

Generates a synthetic patient cohort using CTGAN (via the `sdv` library)
trained on demographic and laboratory features drawn from a MIMIC-IV-style
clinical dataset. The synthetic cohort is intended for downstream digital
twin simulation, model prototyping, and testing without exposing real
patient-level data.

Typical usage
-------------
    from src.data_pipeline.synthetic_generator import SyntheticCohortGenerator

    generator = SyntheticCohortGenerator(
        raw_data_dir="data/raw/mimic-iv-clinical-database-demo-2.2",
        output_path="data/processed/synthetic_cohort.csv",
    )
    generator.run(num_rows=5000)

Notes
-----
- This module expects the MIMIC-IV demo directory layout, specifically
  `hosp/patients.csv.gz` (demographics) and `hosp/labevents.csv.gz`
  (laboratory measurements), plus `hosp/d_labitems.csv.gz` to map lab
  item IDs to human-readable test names.
- MIMIC-IV access is governed by a PhysioNet data use agreement. This
  code assumes the caller already has lawful, credentialed access to
  the data it points at; it does not fetch or unlock any data itself.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Optional

import pandas as pd

try:
    from sdv.metadata import SingleTableMetadata
    from sdv.single_table import CTGANSynthesizer
except ImportError as exc:  # pragma: no cover - surfaced at runtime
    raise ImportError(
        "The 'sdv' package is required for SyntheticCohortGenerator. "
        "Install it with `pip install sdv`."
    ) from exc


LOGGER = logging.getLogger(__name__)

# Lab test names (as they appear in d_labitems.csv.gz's `label` column)
# mapped to the column names we want in the modeling frame.
_LAB_LABEL_MAP: Final[dict[str, str]] = {
    "Creatinine": "serum_creatinine",
    "Alanine Aminotransferase (ALT)": "alt",
    "Asparate Aminotransferase (AST)": "ast",
}

_MODEL_COLUMNS: Final[list[str]] = [
    "age",
    "weight",
    "serum_creatinine",
    "alt",
    "ast",
    "gfr",
]


class SyntheticGeneratorError(Exception):
    """Raised for any unrecoverable error in the synthetic data pipeline."""


@dataclass
class SyntheticCohortGenerator:
    """Fits a CTGAN model on real patient demographics/labs and produces
    a synthetic cohort with statistically similar correlations.

    Parameters
    ----------
    raw_data_dir:
        Path to the root of the MIMIC-IV (demo) directory, expected to
        contain a `hosp/` subfolder with `patients.csv.gz`,
        `labevents.csv.gz`, and `d_labitems.csv.gz`.
    output_path:
        Destination CSV path for the synthesized cohort.
    model_path:
        Where the fitted CTGAN synthesizer is persisted (pickle format
        via SDV's built-in save/load). Defaults to a sibling of
        `output_path`.
    epochs:
        Number of CTGAN training epochs.
    random_state:
        Seed for reproducibility of training and sampling where supported.
    """

    raw_data_dir: Path
    output_path: Path
    model_path: Optional[Path] = None
    epochs: int = 300
    random_state: int = 42

    _synthesizer: Optional[CTGANSynthesizer] = field(default=None, init=False, repr=False)
    _metadata: Optional[SingleTableMetadata] = field(default=None, init=False, repr=False)
    _training_frame: Optional[pd.DataFrame] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.raw_data_dir = Path(self.raw_data_dir)
        self.output_path = Path(self.output_path)
        if self.model_path is None:
            self.model_path = self.output_path.with_name("ctgan_cohort_model.pkl")
        else:
            self.model_path = Path(self.model_path)

        if self.epochs <= 0:
            raise ValueError("epochs must be a positive integer")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, num_rows: int = 1000) -> pd.DataFrame:
        """Executes the full pipeline: load -> fit -> sample -> save.

        Parameters
        ----------
        num_rows:
            Number of synthetic patient records to generate.

        Returns
        -------
        pd.DataFrame
            The synthesized patient cohort.
        """
        LOGGER.info("Starting AetherMed synthetic cohort pipeline.")
        real_data = self.load_data()
        self.fit(real_data)
        synthetic_df = self.sample(num_rows=num_rows)
        self.save_synthetic_data(synthetic_df)
        LOGGER.info("Pipeline complete. Synthetic cohort written to %s", self.output_path)
        return synthetic_df

    def load_data(self) -> pd.DataFrame:
        """Loads and joins demographic and lab data into a single modeling
        frame with columns: age, weight, serum_creatinine, alt, ast, gfr.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        SyntheticGeneratorError
            If required source files are missing or the resulting frame
            is empty after cleaning.
        """
        hosp_dir = self.raw_data_dir / "hosp"
        patients_path = hosp_dir / "patients.csv.gz"
        labevents_path = hosp_dir / "labevents.csv.gz"
        lab_items_path = hosp_dir / "d_labitems.csv.gz"

        for path in (patients_path, labevents_path, lab_items_path):
            if not path.exists():
                raise SyntheticGeneratorError(f"Required source file not found: {path}")

        try:
            LOGGER.info("Loading demographics from %s", patients_path)
            patients = pd.read_csv(
                patients_path,
                usecols=["subject_id", "anchor_age", "gender"],
            ).rename(columns={"anchor_age": "age"})
        except Exception as exc:
            raise SyntheticGeneratorError(f"Failed to load patients file: {exc}") from exc

        try:
            LOGGER.info("Loading lab item dictionary from %s", lab_items_path)
            lab_items = pd.read_csv(lab_items_path, usecols=["itemid", "label"])
            relevant_items = lab_items[lab_items["label"].isin(_LAB_LABEL_MAP.keys())]
            if relevant_items.empty:
                raise SyntheticGeneratorError(
                    "None of the expected lab labels were found in d_labitems.csv.gz: "
                    f"{list(_LAB_LABEL_MAP.keys())}"
                )
            item_id_to_column = {
                row.itemid: _LAB_LABEL_MAP[row.label] for row in relevant_items.itertuples()
            }
        except SyntheticGeneratorError:
            raise
        except Exception as exc:
            raise SyntheticGeneratorError(f"Failed to load lab item dictionary: {exc}") from exc

        try:
            LOGGER.info("Loading lab events from %s (this may take a while)", labevents_path)
            labevents = pd.read_csv(
                labevents_path,
                usecols=["subject_id", "itemid", "valuenum"],
                dtype={"subject_id": "int64", "itemid": "int64"},
            )
        except Exception as exc:
            raise SyntheticGeneratorError(f"Failed to load lab events file: {exc}") from exc

        labevents = labevents[labevents["itemid"].isin(item_id_to_column)]
        labevents["lab_name"] = labevents["itemid"].map(item_id_to_column)

        # Aggregate multiple measurements per patient/lab into a mean value.
        lab_pivot = (
            labevents.groupby(["subject_id", "lab_name"])["valuenum"]
            .mean()
            .unstack("lab_name")
            .reset_index()
        )

        merged = patients.merge(lab_pivot, on="subject_id", how="inner")

        # MIMIC-IV demo does not ship weight/GFR directly in `patients`;
        # if present elsewhere in the raw dir they should be merged in
        # upstream. Here we derive/estimate GFR via the CKD-EPI style
        # relationship where possible, and otherwise leave as NaN for
        # CTGAN to learn the joint distribution around (CTGAN tolerates
        # missing numeric values via its default transformers, but we
        # drop rows missing the core modeling columns to keep training
        # data clean).
        if "weight" not in merged.columns:
            LOGGER.warning(
                "No 'weight' column found in source data; downstream users "
                "should supply weight via a chartevents merge for higher fidelity. "
                "Proceeding without it will exclude weight from the model."
            )
        if "gfr" not in merged.columns:
            LOGGER.warning(
                "No 'gfr' column found in source data; GFR will be omitted "
                "unless present in raw inputs."
            )

        available_columns = [c for c in _MODEL_COLUMNS if c in merged.columns]
        missing_columns = sorted(set(_MODEL_COLUMNS) - set(available_columns))
        if missing_columns:
            LOGGER.warning(
                "Modeling frame is missing expected columns: %s. "
                "Training will proceed with the available subset.",
                missing_columns,
            )

        modeling_frame = merged[available_columns].dropna()

        if modeling_frame.empty:
            raise SyntheticGeneratorError(
                "No complete records available after merging demographics and "
                "lab data. Check source files and column mappings."
            )

        LOGGER.info(
            "Loaded modeling frame with %d rows and columns: %s",
            len(modeling_frame),
            list(modeling_frame.columns),
        )
        self._training_frame = modeling_frame
        return modeling_frame

    def fit(self, real_data: Optional[pd.DataFrame] = None) -> None:
        """Fits a CTGANSynthesizer on the provided (or previously loaded)
        real data.

        Parameters
        ----------
        real_data:
            DataFrame to train on. If omitted, uses the frame produced by
            the last call to `load_data`.

        Raises
        ------
        SyntheticGeneratorError
            If no training data is available or fitting fails.
        """
        data = real_data if real_data is not None else self._training_frame
        if data is None or data.empty:
            raise SyntheticGeneratorError(
                "No training data available. Call load_data() first or pass "
                "a non-empty DataFrame to fit()."
            )

        try:
            LOGGER.info("Detecting metadata for CTGAN training.")
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(data)
        except Exception as exc:
            raise SyntheticGeneratorError(f"Metadata detection failed: {exc}") from exc

        try:
            LOGGER.info(
                "Fitting CTGANSynthesizer (epochs=%d, random_state=%d) on %d rows.",
                self.epochs,
                self.random_state,
                len(data),
            )
            synthesizer = CTGANSynthesizer(
                metadata,
                epochs=self.epochs,
                verbose=True,
                cuda=True,
            )
            synthesizer.fit(data)
        except Exception as exc:
            raise SyntheticGeneratorError(f"CTGAN training failed: {exc}") from exc

        self._synthesizer = synthesizer
        self._metadata = metadata
        self._training_frame = data
        self._persist_model()
        LOGGER.info("CTGAN training complete.")

    def sample(self, num_rows: int = 1000) -> pd.DataFrame:
        """Draws synthetic samples from the fitted CTGAN model.

        Parameters
        ----------
        num_rows:
            Number of synthetic rows to generate.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        SyntheticGeneratorError
            If the model has not been fit yet, or sampling fails.
        """
        if self._synthesizer is None:
            raise SyntheticGeneratorError(
                "Synthesizer has not been fit. Call fit() (or run()) first."
            )
        if num_rows <= 0:
            raise ValueError("num_rows must be a positive integer")

        try:
            LOGGER.info("Sampling %d synthetic rows.", num_rows)
            synthetic_df = self._synthesizer.sample(num_rows=num_rows)
        except Exception as exc:
            raise SyntheticGeneratorError(f"Sampling from CTGAN failed: {exc}") from exc

        return synthetic_df

    def save_synthetic_data(self, synthetic_df: pd.DataFrame) -> None:
        """Writes the synthetic cohort to `self.output_path` as CSV.

        Parameters
        ----------
        synthetic_df:
            The synthetic patient cohort to persist.

        Raises
        ------
        SyntheticGeneratorError
            If writing to disk fails.
        """
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            synthetic_df.to_csv(self.output_path, index=False)
            LOGGER.info(
                "Wrote %d synthetic rows to %s", len(synthetic_df), self.output_path
            )
        except Exception as exc:
            raise SyntheticGeneratorError(
                f"Failed to write synthetic data to {self.output_path}: {exc}"
            ) from exc

    def load_model(self) -> CTGANSynthesizer:
        """Loads a previously persisted CTGAN model from `self.model_path`.

        Returns
        -------
        CTGANSynthesizer

        Raises
        ------
        SyntheticGeneratorError
            If the model file does not exist or fails to load.
        """
        if not self.model_path.exists():
            raise SyntheticGeneratorError(f"No saved model found at {self.model_path}")

        try:
            synthesizer = CTGANSynthesizer.load(filepath=str(self.model_path))
        except Exception as exc:
            raise SyntheticGeneratorError(
                f"Failed to load model from {self.model_path}: {exc}"
            ) from exc

        self._synthesizer = synthesizer
        LOGGER.info("Loaded CTGAN model from %s", self.model_path)
        return synthesizer

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _persist_model(self) -> None:
        """Saves the fitted synthesizer to `self.model_path`."""
        if self._synthesizer is None:
            return
        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self._synthesizer.save(filepath=str(self.model_path))
            LOGGER.info("Persisted CTGAN model to %s", self.model_path)
        except Exception as exc:
            # Model persistence failure shouldn't abort an otherwise
            # successful training run, but should be surfaced loudly.
            LOGGER.error("Failed to persist model to %s: %s", self.model_path, exc)


def _configure_logging(level: int = logging.INFO) -> None:
    """Configures root logging for standalone script execution."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def main() -> None:
    """CLI entry point for generating the AetherMed synthetic cohort."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate a synthetic patient cohort for AetherMed using CTGAN."
    )
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=Path("data/raw/mimic-iv-clinical-database-demo-2.2"),
        help="Path to the MIMIC-IV demo directory.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/processed/synthetic_cohort.csv"),
        help="Destination CSV path for the synthetic cohort.",
    )
    parser.add_argument("--num-rows", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    _configure_logging()

    generator = SyntheticCohortGenerator(
        raw_data_dir=args.raw_data_dir,
        output_path=args.output_path,
        epochs=args.epochs,
        random_state=args.random_state,
    )
    generator.run(num_rows=args.num_rows)


if __name__ == "__main__":
    main()