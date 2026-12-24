"""Tables 2-5 and Figures 1-2: both methods on two published studies."""

import numpy as np
from original_methods import gl_newton, hamling_two_variable
from plotting import plot_matrices
from studies import ALCOHOL_BREAST_CANCER, ALCOHOL_COLORECTAL_CANCER, Study

from correlation_correction import (
    PseudoCounts,
    fit_gl,
    fit_hamling,
    gls_slope,
)


def run(study: Study, table: int, figure: str) -> None:
    crude, measure = study.crude, study.measure
    log_ratio, variance = study.log_ratio, study.variance

    newton = gl_newton(log_ratio, study.cases, study.subjects, measure)
    start = np.array([crude.cases[0], crude.denominator[0]])
    cases, denominator = hamling_two_variable(
        log_ratio, variance, crude.p, crude.z, start, measure
    )
    noncases = denominator if measure == "OR" else denominator - cases
    fits = {
        "GL": PseudoCounts(newton, study.subjects - newton, measure),
        "Convex GL": fit_gl(
            log_ratio, study.subjects, study.cases.sum(), measure
        ),
        "Hamling": PseudoCounts(cases, noncases, measure),
        "Solved Hamling": fit_hamling(
            log_ratio, variance, crude.p, crude.z, measure
        ),
    }

    exposure = study.exposure[1:] - study.exposure[0]
    print(f"\nTable {table}. Slope and variance ({measure})")
    slope, slope_variance = gls_slope(exposure, log_ratio, variance)
    print(f"{'Unadjusted':16s}{slope:10.5f}{slope_variance:12.4e}")
    for name, fit in fits.items():
        slope, slope_variance = gls_slope(
            exposure, log_ratio, fit.covariance(variance)
        )
        print(f"{name:16s}{slope:10.5f}{slope_variance:12.4e}")

    print(f"\nTable {table + 1}. Pseudo-counts of cases ({measure})")
    for name, fit in fits.items():
        print(f"{name:16s}" + "".join(f"{a:10.4f}" for a in fit.cases))

    plot_matrices(
        {
            name: fits[name].covariance(variance)
            for name in ("Convex GL", "Solved Hamling")
        },
        figure,
    )


if __name__ == "__main__":
    run(ALCOHOL_BREAST_CANCER, table=2, figure="cov_matrix_OR")
    run(ALCOHOL_COLORECTAL_CANCER, table=4, figure="cov_matrix_RR")
