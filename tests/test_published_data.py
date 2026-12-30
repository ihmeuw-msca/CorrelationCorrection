"""The published data sets are consistent, and each has one valid table."""

import csv

import numpy as np
import pytest
from studies import DATA, read_studies

from correlation_correction import NoSolutionError, fit_gl, hamling_solutions

# One hazard ratio is 5.97 although 23% of the reference group have the
# outcome, so as a risk ratio it cannot be matched.
NO_SOLUTION = "PMC2948649-2"


def read_rows(name):
    with open(DATA / f"{name}.csv", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_files():
    rows = read_rows("published_covariances")
    papers = {row["pmcid"] for row in read_rows("papers")}
    assert {row["pmcid"] for row in rows} == papers
    starts = [
        row for i, row in enumerate(rows) if row["id"] != rows[i - 1]["id"]
    ]
    # The rows of a data set are together, with the reference group first.
    assert len(starts) == len({row["id"] for row in rows})
    assert all(float(row["estimate"]) == 1 for row in starts)
    for row in rows:
        assert row["id"].startswith(row["pmcid"])
        assert 0 < float(row["cases"]) < float(row["n"])
        estimate = float(row["estimate"])
        assert float(row["lower"]) < estimate < float(row["upper"])


def test_one_valid_table():
    for key, study in read_studies().items():
        if key == NO_SOLUTION:
            continue
        crude, total = study.crude, study.cases.sum()
        gl = fit_gl(study.log_ratio, study.subjects, total, study.measure)
        np.testing.assert_allclose(gl.cases.sum(), total, err_msg=key)
        np.testing.assert_allclose(gl.subjects, study.subjects, err_msg=key)

        solutions = hamling_solutions(
            study.log_ratio, study.variance, crude.p, crude.z, study.measure
        )
        assert len(solutions) == 1, key
        hamling = solutions[0]
        np.testing.assert_allclose(
            [hamling.p, hamling.z], [crude.p, crude.z], err_msg=key
        )
        # The variance of a rate ratio is a difference of large numbers here.
        np.testing.assert_allclose(
            hamling.variance, study.variance, rtol=1e-6, err_msg=key
        )
        for table in gl, hamling:
            assert (table.cases > 0).all(), key
            assert (table.noncases > 0).all(), key
            np.testing.assert_allclose(
                table.log_ratio, study.log_ratio, atol=1e-9, err_msg=key
            )


def test_targeted_search():
    rows = read_rows("targeted_search")
    papers = {row["pmcid"] for row in read_rows("targeted_search_papers")}
    assert {row["pmcid"] for row in rows} == papers
    # These papers are not among those with known covariances.
    assert not papers & {row["pmcid"] for row in read_rows("papers")}

    count = {}
    for key, study in read_studies("targeted_search").items():
        crude, total = study.crude, study.cases.sum()
        gl = fit_gl(study.log_ratio, study.subjects, total, study.measure)
        np.testing.assert_allclose(gl.cases.sum(), total, err_msg=key)
        solutions = hamling_solutions(
            study.log_ratio, study.variance, crude.p, crude.z, study.measure
        )
        count[key] = len(solutions)
        for table in gl, *solutions:
            assert (table.cases > 0).all(), key
            assert (table.noncases > 0).all(), key
            np.testing.assert_allclose(
                table.log_ratio, study.log_ratio, atol=1e-9, err_msg=key
            )
    assert len(count) == 741
    assert [key for key, n in count.items() if n > 1] == ["PMC13278409-1"]
    assert sum(n == 0 for n in count.values()) == 6


def test_hazard_ratios_with_a_common_outcome():
    study = read_studies()[NO_SOLUTION]
    crude, total = study.crude, study.cases.sum()
    inputs = study.log_ratio, study.variance
    with pytest.raises(NoSolutionError):
        fit_gl(study.log_ratio, study.subjects, total, "RR")
    assert hamling_solutions(*inputs, crude.p, crude.z, "RR") == []

    # A hazard ratio compares rates. Read as rate ratios, the data have one
    # table for each method, and it agrees with the published covariance.
    rates = study.as_rates()
    gl = fit_gl(rates.log_ratio, rates.subjects, total, "RR")
    (hamling,) = hamling_solutions(*inputs, rates.crude.p, rates.crude.z, "RR")
    published = study.covariance / np.sqrt(
        np.outer(study.variance, study.variance)
    )
    np.fill_diagonal(published, 1)
    for table in gl, hamling:
        np.testing.assert_allclose(table.correlation(), published, atol=0.04)
