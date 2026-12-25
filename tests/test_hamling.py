import numpy as np
import pytest
from conftest import random_table
from numpy.testing import assert_allclose

from correlation_correction import (
    NoSolutionError,
    PseudoCounts,
    fit_hamling,
    hamling_solutions,
)


def summaries(table):
    return table.log_ratio, table.variance, table.p, table.z, table.measure


@pytest.mark.parametrize("measure", ["OR", "RR"])
def test_recovers_random_tables(measure):
    rng = np.random.default_rng(2)
    for _ in range(300):
        table = random_table(rng, measure)
        solutions = hamling_solutions(*summaries(table))
        errors = [
            np.abs(fit.cases / table.cases - 1).max() for fit in solutions
        ]
        assert min(errors) < 1e-5


@pytest.mark.parametrize("measure", ["OR", "RR"])
def test_solutions_match_arbitrary_inputs(measure):
    rng = np.random.default_rng(3)
    found = 0
    for _ in range(300):
        size = rng.integers(1, 8)
        log_ratio = rng.normal(0, 1, size)
        variance = 10 ** rng.uniform(-4, 1, size)
        p, z = rng.uniform(0.01, 0.99), 1 + 10 ** rng.uniform(-1, 3)
        solutions = hamling_solutions(log_ratio, variance, p, z, measure)
        found += len(solutions) > 0
        for fit in solutions:
            assert_allclose(fit.log_ratio, log_ratio, atol=1e-8)
            assert_allclose(fit.variance, variance, rtol=1e-8)
            assert_allclose([fit.p, fit.z], [p, z], rtol=1e-6)
    if measure == "OR":
        assert found == 300


def test_odds_ratio_reference_values(odds_ratio_study):
    study = odds_ratio_study
    crude = PseudoCounts(
        study["cases"], study["subjects"] - study["cases"], "OR"
    )
    fit = fit_hamling(study["log_ratio"], study["variance"], crude.p, crude.z)
    expected = [96.2717, 50.9678, 57.2213, 67.7035]
    assert_allclose(fit.cases, expected, atol=1e-4)


def test_relative_risk_reference_values(relative_risk_study):
    subjects = relative_risk_study["subjects"]
    error = [0.2510976, 0.2456013, 0.2633819, 0.3208115, 0.2861643]
    fit = fit_hamling(
        relative_risk_study["log_ratio"],
        np.square(error),
        subjects[0] / subjects.sum(),
        subjects.sum() / relative_risk_study["total_cases"],
        "RR",
    )
    expected = [26.4495, 39.5124, 44.2934, 31.6137, 15.3331, 22.6274]
    assert_allclose(fit.cases, expected, atol=1e-4)


def test_positive_counts_where_two_variable_search_fails():
    fit = fit_hamling(
        [-0.146, -0.091, -0.030],
        [0.02686, 0.02789, 0.03385],
        p=0.03795,
        z=0.2067,
    )
    assert_allclose(fit.cases, [255.77, 3038.04, 2047.58, 704.14], atol=0.01)


def test_relative_risks_without_solution():
    inputs = (np.log([0.9328, 0.062]), [1.0, 1.0], 0.1, 1.1, "RR")
    assert hamling_solutions(*inputs) == []
    with pytest.raises(NoSolutionError):
        fit_hamling(*inputs)


def test_relative_risks_with_two_solutions():
    cases, subjects = np.array([100, 400, 25]), np.array([200, 1000, 500])
    table = PseudoCounts(cases, subjects - cases, "RR")
    solutions = hamling_solutions(*summaries(table))
    assert len(solutions) == 2
    correlations = [fit.correlation()[0, 1] for fit in solutions]
    assert_allclose(sorted(correlations), [0.04, 0.30], atol=0.005)
    with pytest.warns(UserWarning, match="2 tables match") as record:
        fit = fit_hamling(*summaries(table))
    message = str(record[0].message)
    assert "1. 100 cases, 200 subjects" in message
    assert "2. 34.46 cases, 35.18 subjects" in message
    assert_allclose(fit.cases, solutions[0].cases)


def test_odds_ratios_with_three_solutions():
    cases = np.array([1, 5000] + [30] * 15)
    noncases = np.array([50, 50] + [10] * 15)
    table = PseudoCounts(cases, noncases, "OR")
    odds = [
        fit.cases[0] / fit.noncases[0]
        for fit in hamling_solutions(*summaries(table))
    ]
    assert_allclose(odds, [0.0185, 0.0200, 0.0233], atol=1e-4)


def test_nearly_equal_solutions_are_not_missed():
    # The overall risk peaks between two solutions that are very close.
    log_ratio, variance, p = np.log([0.8, 0.1]), [0.0125, 0.0423], 200 / 1700
    low, high = 1.0, 1e6
    for _ in range(60):
        z = np.sqrt(low * high)
        if hamling_solutions(log_ratio, variance, p, z, "RR"):
            high = z
        else:
            low = z
    solutions = hamling_solutions(
        log_ratio, variance, p, high * (1 + 1e-7), "RR"
    )
    assert len(solutions) == 2


def test_equal_log_ratios_and_single_group():
    fit = fit_hamling([0.0, 0.0], [0.1, 0.2], 0.3, 2.0)
    assert_allclose(fit.cases / fit.noncases, 0.5)
    fit = fit_hamling([0.5], [0.1], 0.3, 2.0)
    assert_allclose([fit.p, fit.z], [0.3, 2.0])


@pytest.mark.parametrize(
    "changes",
    [
        {"variance": [0.1]},
        {"variance": [0.1, -0.1]},
        {"log_ratio": [0.1, np.nan]},
        {"p": 0},
        {"p": 1},
        {"z": 0},
        {"z": np.inf},
        {"z": 0.9, "measure": "RR"},
        {"measure": "ratio"},
    ],
)
def test_invalid_inputs(changes):
    inputs = {"log_ratio": [0.1, 0.2], "variance": [0.1, 0.1], "p": 0.3, "z": 2}
    with pytest.raises(ValueError):
        fit_hamling(**(inputs | changes))
