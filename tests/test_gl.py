import numpy as np
import pytest
from conftest import random_table
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from scipy.special import xlogy

from correlation_correction import NoSolutionError, fit_gl


@pytest.mark.parametrize("measure", ["OR", "RR"])
def test_recovers_random_tables(measure):
    rng = np.random.default_rng(1)
    for _ in range(300):
        table = random_table(rng, measure)
        fit = fit_gl(
            table.log_ratio, table.subjects, table.cases.sum(), measure
        )
        assert_allclose(fit.cases, table.cases, rtol=1e-8)
        assert_allclose(fit.noncases, table.noncases, rtol=1e-8)


def test_odds_ratio_reference_values(odds_ratio_study):
    study = odds_ratio_study
    fit = fit_gl(study["log_ratio"], study["subjects"], study["cases"].sum())
    expected = [160.5063, 70.3304, 95.4857, 124.6776]
    assert_allclose(fit.cases, expected, atol=1e-4)


def test_relative_risk_reference_values(relative_risk_study):
    fit = fit_gl(**relative_risk_study, measure="RR")
    expected = [26.5973, 34.0061, 42.8531, 33.3584, 17.9492, 29.2359]
    assert_allclose(fit.cases, expected, atol=1e-4)


def test_minimizes_the_convex_objective(odds_ratio_study):
    study = odds_ratio_study
    log_ratio, subjects = study["log_ratio"], study["subjects"]
    total = study["cases"].sum()

    def objective(exposed):
        cases = np.append(total - exposed.sum(), exposed)
        counts = np.append(cases, subjects - cases)
        if np.any(counts < 0):
            return np.inf
        return np.sum(xlogy(counts, counts) - counts) - log_ratio @ exposed

    start = (total * subjects / subjects.sum())[1:]
    best = minimize(
        objective,
        start,
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-13, "maxiter": 5000},
    )
    fit = fit_gl(log_ratio, subjects, total)
    assert_allclose(fit.cases[1:], best.x, rtol=1e-4)
    assert objective(fit.cases[1:]) <= best.fun + 1e-10


@pytest.mark.parametrize("margin", [1e-3, 1, 14])
def test_almost_no_noncases(margin):
    cases = np.array([126.0, 61, 69, 22, 19])
    log_ratio = [-0.2231435, -0.0001, 0.5306283, 0.8754687]
    fit = fit_gl(log_ratio, cases + margin, cases.sum())
    assert_allclose(fit.cases.sum(), cases.sum())
    assert_allclose(fit.subjects, cases + margin)
    assert_allclose(fit.log_ratio, log_ratio, atol=1e-7)


@pytest.mark.parametrize("measure", ["OR", "RR"])
def test_extreme_log_ratios(measure):
    log_ratio = [-200.0, -30.0]
    fit = fit_gl(log_ratio, [400, 50, 60], 100, measure)
    assert_allclose(fit.log_ratio, log_ratio, rtol=1e-10)


def test_more_cases_than_subjects_is_an_error():
    with pytest.raises(NoSolutionError, match="as many cases as subjects"):
        fit_gl(np.log([4.0]), [100, 100], 150, "RR")


@pytest.mark.parametrize(
    "log_ratio, subjects, total_cases, measure",
    [
        ([0.1], [10, 10, 10], 5, "OR"),
        ([0.1], [10, 0], 5, "OR"),
        ([0.1], [10, 10], 20, "OR"),
        ([0.1], [10, 10], 0, "RR"),
        ([0.1], [10, 10], np.nan, "RR"),
        ([np.inf], [10, 10], 5, "OR"),
        ([0.1], [10, 10], 5, "HR"),
        ([], [10], 5, "OR"),
    ],
)
def test_invalid_inputs(log_ratio, subjects, total_cases, measure):
    with pytest.raises(ValueError):
        fit_gl(log_ratio, subjects, total_cases, measure)
