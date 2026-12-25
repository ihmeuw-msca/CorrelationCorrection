import numpy as np
import pytest
from numpy.testing import assert_allclose

from correlation_correction import fit_gl, gls_slope


def test_matches_explicit_formula():
    rng = np.random.default_rng(4)
    x, y, root = rng.normal(size=4), rng.normal(size=4), rng.normal(size=(4, 4))
    covariance = root @ root.T + np.eye(4)
    precision = np.linalg.inv(covariance)
    slope, variance = gls_slope(x, y, covariance)
    assert_allclose(variance, 1 / (x @ precision @ x))
    assert_allclose(slope, (x @ precision @ y) / (x @ precision @ x))


def test_variances_only_is_weighted_least_squares():
    variance = [0.1, 0.2]
    expected = gls_slope([1, 2], [0.3, 0.5], np.diag(variance))
    assert_allclose(gls_slope([1, 2], [0.3, 0.5], variance), expected)


def test_published_slope(odds_ratio_study):
    study = odds_ratio_study
    fit = fit_gl(study["log_ratio"], study["subjects"], study["cases"].sum())
    slope, variance = gls_slope(
        study["exposure"],
        study["log_ratio"],
        fit.covariance(study["variance"]),
    )
    assert_allclose(slope, 0.0454, atol=5e-5)
    assert_allclose(variance, 0.000427, atol=5e-7)


@pytest.mark.parametrize(
    "exposure, covariance",
    [
        ([0, 0], [1, 1]),
        ([1, 2], [1, 1, 1]),
        ([1, 2], np.eye(3)),
        ([1, 2], [[1, 0.5], [0.2, 1]]),
        ([1, 2, 3], [1, 1]),
    ],
)
def test_invalid_inputs(exposure, covariance):
    with pytest.raises(ValueError):
        gls_slope(exposure, [0.1, 0.2], covariance)
