"""Tests of the random-effects pooling in scripts/simulation.py."""

import numpy as np
from numpy.testing import assert_allclose
from simulation import meta_analyze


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
