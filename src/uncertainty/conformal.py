"""
Phase 7 — Wrap toxicity/outcome predictions with conformal prediction
intervals using mapie, giving distribution-free coverage guarantees
(unlike e.g. naive quantile regression, which has no such guarantee
without conformal calibration).
"""
from __future__ import annotations

import numpy as np


def fit_conformal_regressor(base_estimator, X_train: np.ndarray, y_train: np.ndarray, X_calib: np.ndarray, y_calib: np.ndarray, method: str = "plus"):
    """Fit a mapie conformalized regressor.

    base_estimator: any sklearn-compatible regressor predicting a scalar
    outcome (e.g. toxicity score, drug-effect magnitude).
    X_calib/y_calib: a held-out calibration split, distinct from X_train —
    conformal validity depends on this split being genuinely unseen by
    base_estimator during training.
    """
    from mapie.regression import MapieRegressor

    base_estimator.fit(X_train, y_train)
    mapie_regressor = MapieRegressor(base_estimator, method=method, cv="prefit")
    mapie_regressor.fit(X_calib, y_calib)
    return mapie_regressor


def predict_with_interval(mapie_regressor, X: np.ndarray, alpha: float = 0.1):
    """alpha=0.1 -> 90% prediction interval. Returns (point_prediction,
    (lower_bound, upper_bound))."""
    y_pred, y_pis = mapie_regressor.predict(X, alpha=alpha)
    lower = y_pis[:, 0, 0]
    upper = y_pis[:, 1, 0]
    return y_pred, (lower, upper)


def toxicity_risk_band(mapie_regressor, patient_features: np.ndarray, alpha: float = 0.1) -> dict:
    """Convenience wrapper producing a dashboard-ready structure for one
    patient's toxicity-risk prediction with its conformal interval."""
    y_pred, (lower, upper) = predict_with_interval(mapie_regressor, patient_features.reshape(1, -1), alpha=alpha)
    return {
        "point_estimate": float(y_pred[0]),
        "interval_lower": float(lower[0]),
        "interval_upper": float(upper[0]),
        "confidence_level": 1 - alpha,
    }
