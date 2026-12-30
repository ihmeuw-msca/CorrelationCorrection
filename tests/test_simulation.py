"""Tests of the simulated studies and their pooling in scripts/simulation.py."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import expit
from simulation import (
    CASES,
    MATRIX,
    REFERENCES,
    Design,
    confounding,
    fit_logistic,
    meta_analyze,
    simulate_groups,
)


def test_pooling_matches_dosresmeta():
    # Slopes and variances of the six studies in alcohol_cvd, and the pooled
    # result, from dosresmeta 2.2.0 with its default settings.
    slopes = [
        0.010835063, -0.012898263, -0.0073063321,
        0.011126102, -0.011022442, -0.010058181,
    ]  # fmt: skip
    variances = [
        2.5874563e-05, 1.8429204e-05, 0.0012194842,
        0.00070366324, 6.9866696e-05, 0.00011437048,
    ]  # fmt: skip
    result = meta_analyze(np.array([slopes]), np.array([variances]))
    expected = [[-0.0043654118], [0.0058892301], [0.010028505]]
    assert_allclose(result, expected, rtol=1e-4)


def test_pooling_without_heterogeneity():
    slopes = np.array([[0.02, 0.021, 0.019]])
    variances = np.array([[0.01, 0.02, 0.04]])
    pooled, error, heterogeneity = meta_analyze(slopes, variances)
    assert_allclose(pooled, np.average(slopes, weights=1 / variances))
    assert_allclose(error, (1 / variances).sum() ** -0.5)
    assert heterogeneity == 0


@pytest.mark.parametrize("reference", REFERENCES)
@pytest.mark.parametrize("cases", CASES)
def test_design(reference, cases):
    # In a large study, the shares and the confounding are as intended. The
    # typical confounding in the published data is 0.19.
    design = Design(reference, cases, 10**8)
    groups = simulate_groups(design, 1, np.random.default_rng(1))
    study = [part[0] for part in groups]
    assert_allclose(study[1][0] / design.size, reference, rtol=0.01)
    assert_allclose(study[0].sum() / design.size, cases, rtol=0.01)
    assert_allclose(confounding(*study[:3]), 0.19, atol=0.03)


def test_logistic_regression():
    # At the maximum, the fitted counts match the totals for each column.
    rng = np.random.default_rng(1)
    subjects = rng.integers(50, 500, (20, 8))
    cases = rng.binomial(subjects, rng.uniform(0.2, 0.8, (20, 8)))
    beta, covariance, converged = fit_logistic(
        cases, subjects, np.zeros((20, 5))
    )
    assert converged.all()
    mean = expit(beta @ MATRIX.T)
    assert_allclose((subjects * mean) @ MATRIX, cases @ MATRIX)
    weights = subjects * mean * (1 - mean)
    for matrix, row in zip(covariance, weights):
        assert_allclose(
            matrix @ (MATRIX.T * row) @ MATRIX, np.eye(5), atol=1e-7
        )


def test_studies_without_finite_estimates_are_replaced():
    # With few cases, some groups have none.
    design = Design(0.03, 0.05, 1_000)
    cases, subjects, log_ratio, covariance = simulate_groups(
        design, 200, np.random.default_rng(1)
    )
    assert len(cases) == len(log_ratio) == len(covariance) == 200
    assert ((cases > 0) & (cases < subjects)).all()
    assert np.abs(log_ratio).max() < 10
