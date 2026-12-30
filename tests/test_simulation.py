"""Tests of the simulated studies and their pooling in scripts/simulation.py."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import expit
from simulation import (
    LEVELS,
    MATRIX,
    adjustment,
    compare,
    fit_logistic,
    fit_shared_correlation,
    meta_analyze,
    plan_studies,
    read_sizes,
    shared_slopes,
    simulate_groups,
)

from correlation_correction import PseudoCounts, gls_slope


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


@pytest.mark.parametrize("reference", (0.03, 0.25, 0.9))
@pytest.mark.parametrize("cases", (0.001, 0.2, 0.8))
def test_design(reference, cases):
    # In a large study, the shares and the confounding are as intended. In the
    # published data, the typical change of a log ratio is 0.19.
    studies = plan_studies(10**10, reference, cases)
    groups = simulate_groups(studies, 0, np.random.default_rng(1))
    cases_, subjects, log_ratio, covariance = (part[0] for part in groups)
    assert_allclose(subjects[0] / 10**10, reference, rtol=0.01)
    assert_allclose(cases_.sum() / 10**10, cases, rtol=0.01)
    crude = PseudoCounts(cases_, subjects - cases_, "OR")
    change, ratio = adjustment(crude, log_ratio, np.diag(covariance))
    assert_allclose(change, 0.19, atol=0.01)
    assert 1 < ratio < 1.25


def test_study_sizes():
    small, large = read_sizes().values()
    assert len(small.size) + len(large.size) == 181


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
    studies = plan_studies(np.full(200, 1000), np.full(200, 0.03), [0.05] * 200)
    cases, subjects, log_ratio, _ = simulate_groups(
        studies, 0, np.random.default_rng(1)
    )
    assert ((cases > 0) & (cases < subjects)).all()
    assert np.abs(log_ratio).max() < 10


def simulate_shared(correlation, count, number, rng):
    """Log ratios with one correlation, and additional variance."""
    variance = rng.uniform(0.01, 0.1, (count, number, 3))
    scale = np.sqrt(variance + 0.1**2)
    matrix = np.eye(3) * (1 - correlation) + correlation
    noise = (
        rng.standard_normal((count, number, 3)) @ np.linalg.cholesky(matrix).T
    )
    return 0.1 * LEVELS[1:] + scale * noise, variance


def test_shared_slopes():
    rng = np.random.default_rng(1)
    log_ratio, variance = simulate_shared(0.6, 1, 5, rng)
    slopes, errors, _ = shared_slopes(log_ratio[0], variance[0], 0.6)
    matrix = np.eye(3) * 0.4 + 0.6
    for i in range(5):
        scale = np.sqrt(variance[0, i])
        covariance = matrix * np.outer(scale, scale)
        expected = gls_slope(LEVELS[1:], log_ratio[0, i], covariance)
        assert_allclose((slopes[i], errors[i]), expected)


@pytest.mark.parametrize("correlation", (0.3, 0.8))
def test_shared_correlation_is_recovered(correlation):
    rng = np.random.default_rng(1)
    estimates = fit_shared_correlation(
        *simulate_shared(correlation, 20, 500, rng)
    )
    assert_allclose(np.mean(estimates), correlation, atol=0.01)


def test_comparison_of_equal_methods():
    # With the correct matrices for every method, all give the same result.
    rng = np.random.default_rng(1)
    log_ratio, variance = simulate_shared(0.5, 200, 1, rng)
    log_ratio, variance = log_ratio[:, 0], variance[:, 0]
    slope, error, _ = shared_slopes(log_ratio, variance, 0.5)
    slopes = np.repeat(np.column_stack([slope, error])[:, None], 6, axis=1)
    comparisons, correlation = compare(slopes, log_ratio, variance, 10)
    assert_allclose(comparisons[:6], comparisons[:1] * 6)
    assert comparisons[0][:3] == (0, 0, 1)
    assert correlation.shape == (20,)
