"""Generalized least squares for the dose-response slope."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve

from correlation_correction._validation import as_vector


def gls_slope(
    exposure: ArrayLike, log_ratio: ArrayLike, covariance: ArrayLike
) -> tuple[float, float]:
    """Estimate the slope of the log ratios against exposure.

    Parameters
    ----------
    exposure
        Exposure in each non-reference group, minus the reference exposure.
    log_ratio
        Log odds ratios or log relative risks, without the reference group.
    covariance
        Covariance matrix of the log ratios. A vector of variances ignores the
        correlations, which gives weighted least squares.

    Returns
    -------
    tuple[float, float]
        Slope and its variance.
    """
    log_ratio = as_vector(log_ratio, "log_ratio")
    size = log_ratio.size
    exposure = as_vector(exposure, "exposure", size=size)
    if not np.any(exposure):
        raise ValueError("exposure must contain at least one non-zero value.")
    covariance = np.array(covariance, dtype=float)
    if covariance.ndim == 1:
        variance = as_vector(covariance, "covariance", size=size, positive=True)
        covariance = np.diag(variance)
    if covariance.shape != (size, size):
        raise ValueError(f"covariance must have shape ({size}, {size}).")
    if not np.allclose(covariance, covariance.T, rtol=1e-8, atol=0):
        raise ValueError("covariance must be symmetric.")
    weights = cho_solve(cho_factor(covariance), exposure)
    slope_variance = 1 / (weights @ exposure)
    return float(slope_variance * (weights @ log_ratio)), float(slope_variance)
