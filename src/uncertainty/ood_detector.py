"""
Phase 7 — Out-of-distribution detection in digital-twin state space using
Mahalanobis distance from the training-distribution centroid, accounting
for feature covariance (unlike raw Euclidean distance, which ignores
correlated features and would misjudge "distance" in a physiologically
correlated state space).
"""
from __future__ import annotations

import numpy as np


class MahalanobisOODDetector:
    def __init__(self, threshold_percentile: float = 97.5):
        """threshold_percentile: OOD threshold set as this percentile of
        training-set Mahalanobis distances — i.e. a patient is flagged
        OOD if they're more extreme than ~97.5% of the training cohort
        was against itself. Tune per how conservative the safety layer
        should be."""
        self.threshold_percentile = threshold_percentile
        self.mean_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self.threshold_: float | None = None

    def fit(self, X_train: np.ndarray) -> "MahalanobisOODDetector":
        self.mean_ = X_train.mean(axis=0)
        cov = np.cov(X_train, rowvar=False)
        # Regularize for numerical stability if features are near-collinear
        # (common in physiological state vectors with correlated organ signals).
        cov += np.eye(cov.shape[0]) * 1e-6
        self.inv_cov_ = np.linalg.inv(cov)

        train_distances = self._mahalanobis_batch(X_train)
        self.threshold_ = float(np.percentile(train_distances, self.threshold_percentile))
        return self

    def _mahalanobis_batch(self, X: np.ndarray) -> np.ndarray:
        diff = X - self.mean_
        # d^2 = diff @ inv_cov @ diff.T, computed row-wise
        left = diff @ self.inv_cov_
        distances_sq = np.einsum("ij,ij->i", left, diff)
        return np.sqrt(np.clip(distances_sq, 0, None))

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Call .fit() before .score()")
        return self._mahalanobis_batch(X)

    def is_ood(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold_

    def flag_patient(self, patient_state: np.ndarray) -> dict:
        distance = float(self.score(patient_state.reshape(1, -1))[0])
        flagged = distance > self.threshold_
        return {
            "mahalanobis_distance": distance,
            "threshold": self.threshold_,
            "is_ood": bool(flagged),
            "severity": (
                "none" if not flagged
                else "moderate" if distance < self.threshold_ * 1.5
                else "severe"
            ),
        }
