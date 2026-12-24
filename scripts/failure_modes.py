"""Table 6, Figures 3-4 and the example with no solution (Sections 3.2-3.3)."""

import numpy as np
from original_methods import gl_newton, hamling_two_variable
from plotting import plot_matrices
from studies import ALCOHOL_CARDIOVASCULAR as STUDY

from correlation_correction import NoSolutionError, fit_gl, fit_hamling


def gl_failure() -> None:
    """Shrink every group until it has only t non-cases."""
    total = STUDY.cases.sum()
    failed = []
    for t in range(1, 21):
        fit_gl(STUDY.log_ratio, STUDY.cases + t, total)
        try:
            gl_newton(STUDY.log_ratio, STUDY.cases, STUDY.cases + t)
        except FloatingPointError:
            failed.append(t)
    print(
        f"GL with t = 1, ..., 20 non-cases per group: Newton fails for {failed}"
    )
    print("Convex GL succeeds for every t")

    plot_matrices(
        {
            "Original data": fit_gl(
                STUDY.log_ratio, STUDY.subjects, total
            ).covariance(STUDY.variance),
            "One non-case per group": fit_gl(
                STUDY.log_ratio, STUDY.cases + 1, total
            ).covariance(STUDY.variance),
        },
        "cov_matrix_GLbreak",
    )


def hamling_failure() -> None:
    """Use small variances that break the usual starting value."""
    crude = STUDY.crude
    start = np.array([crude.cases[0], crude.noncases[0]])
    variance = np.array([0.001, 0.01, 0.2, 0.9])
    cases, noncases = hamling_two_variable(
        STUDY.log_ratio, variance, crude.p, crude.z, start
    )
    fit = fit_hamling(STUDY.log_ratio, variance, crude.p, crude.z)
    print("\nTable 6. Pseudo-counts of cases with small variances")
    for name, row in {"Hamling": cases, "Solved Hamling": fit.cases}.items():
        print(f"{name:16s}" + "".join(f"{a:10.1f}" for a in row))

    # Hamling matches the variances, so every covariance is the variance
    # contribution of the reference group, even when counts are negative.
    wrong = np.full((4, 4), 1 / cases[0] + 1 / noncases[0])
    plot_matrices(
        {"Hamling": wrong, "Solved Hamling": fit.covariance(variance)},
        "cov_matrix_break",
    )

    print("\nFirst variance, and whether Hamling returns negative counts")
    for first in 10.0 ** np.arange(-6, 1):
        variance = np.array([first, 0.1, 0.1, 0.9])
        cases, _ = hamling_two_variable(
            STUDY.log_ratio, variance, crude.p, crude.z, start
        )
        fit_hamling(STUDY.log_ratio, variance, crude.p, crude.z)
        print(f"{first:8.0e}  {'negative' if cases.min() < 0 else 'positive'}")


def no_solution() -> None:
    """Relative risks for which no table exists."""
    try:
        fit_hamling(np.log([0.9328, 0.062]), [1, 1], p=0.1, z=1.1, measure="RR")
    except NoSolutionError as error:
        print(f"\nCounter-example of Section 3.3: {error}")


if __name__ == "__main__":
    gl_failure()
    hamling_failure()
    no_solution()
