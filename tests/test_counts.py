import numpy as np
import pytest
from numpy.testing import assert_allclose

from correlation_correction import PseudoCounts

COUNTS = ([30, 40, 60], [70, 60, 40])


def test_odds_ratio_correlation():
    table = PseudoCounts(*COUNTS, "OR")
    s0, s1, s2 = 1 / 30 + 1 / 70, 1 / 40 + 1 / 60, 1 / 60 + 1 / 40
    expected = s0 / np.sqrt((s0 + s1) * (s0 + s2))
    assert_allclose(table.correlation(), [[1, expected], [expected, 1]])


def test_relative_risk_correlation_subtracts_subjects():
    table = PseudoCounts(*COUNTS, "RR")
    s0, s1, s2 = 1 / 30 - 1 / 100, 1 / 40 - 1 / 100, 1 / 60 - 1 / 100
    expected = s0 / np.sqrt((s0 + s1) * (s0 + s2))
    assert expected == pytest.approx(0.69, abs=0.005)
    assert_allclose(table.correlation()[0, 1], expected)


def test_summaries():
    table = PseudoCounts(*COUNTS, "OR")
    assert_allclose(table.p, 70 / 170)
    assert_allclose(table.z, 170 / 130)
    assert_allclose(np.exp(table.log_ratio), [(40 / 60) / (3 / 7), 1.5 * 7 / 3])
    table = PseudoCounts(*COUNTS, "RR")
    assert_allclose(table.p, 1 / 3)
    assert_allclose(table.z, 300 / 130)
    assert_allclose(np.exp(table.log_ratio), [4 / 3, 2])


@pytest.mark.parametrize("measure", ["OR", "RR"])
def test_covariance_is_symmetric_with_reported_variances(measure):
    rng = np.random.default_rng(0)
    table = PseudoCounts(*rng.uniform(5, 500, (2, 7)), measure)
    variance = rng.uniform(0.01, 1, 6)
    covariance = table.covariance(variance)
    assert_allclose(covariance, covariance.T, rtol=0)
    assert_allclose(np.diag(covariance), variance, rtol=0)
    assert np.linalg.eigvalsh(covariance).min() > 0


def test_own_variance_gives_constant_covariance():
    table = PseudoCounts(*COUNTS, "OR")
    covariance = table.covariance(table.variance)
    assert_allclose(covariance[0, 1], 1 / 30 + 1 / 70)


@pytest.mark.parametrize(
    "cases, noncases, measure",
    [
        ([1, 0], [1, 1], "OR"),
        ([1, 1], [1, -1], "OR"),
        ([1, 1], [1, 1, 1], "OR"),
        ([1], [1], "OR"),
        ([1, np.nan], [1, 1], "OR"),
        ([1, 1], [1, 1], "or"),
    ],
)
def test_invalid_counts(cases, noncases, measure):
    with pytest.raises(ValueError):
        PseudoCounts(cases, noncases, measure)


def test_inputs_are_copied():
    cases = np.array([1.0, 2.0])
    table = PseudoCounts(cases, [3, 4], "OR")
    cases[0] = 100
    assert table.cases[0] == 1
