"""Figures 1-2: correlation matrices for published studies (Sections 3.1-3.2).

Figure 2 needs the output of ``Rscript r/published_studies.R``.
"""

import numpy as np
from plotting import OUTPUT, plot_matrices
from studies import ALCOHOL_BREAST_CANCER, ALCOHOL_COLORECTAL_CANCER

from correlation_correction import fit_gl, fit_hamling, gls_slope


def two_examples() -> None:
    panels = {}
    examples = {
        "Breast cancer (ORs)": ALCOHOL_BREAST_CANCER,
        "Colorectal cancer (RRs)": ALCOHOL_COLORECTAL_CANCER,
    }
    for title, study in examples.items():
        crude, measure = study.crude, study.measure
        gl = fit_gl(study.log_ratio, study.subjects, study.cases.sum(), measure)
        hamling = fit_hamling(
            study.log_ratio, study.variance, crude.p, crude.z, measure
        )
        print(f"\n{title}")
        for name, fit in {"GL": gl, "Hamling": hamling}.items():
            slope, variance = gls_slope(
                study.exposure[1:] - study.exposure[0],
                study.log_ratio,
                fit.covariance(study.variance),
            )
            print(f"{name:8s} cases {np.round(fit.cases, 2)}")
            print(f"{'':8s} slope {slope:.5f}, variance {variance:.4g}")
        # GL below the diagonal and Hamling above it.
        panels[title] = np.tril(gl.correlation()) + np.triu(
            hamling.correlation(), 1
        )
    plot_matrices(panels, "correlation_examples")


def failed_study() -> None:
    path = OUTPUT / "paul_1986.csv"
    if not path.exists():
        print("\nFigure 2 skipped: run Rscript r/published_studies.R first")
        return
    values = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 5))
    titles = ("Hamling, dosresmeta", "Hamling, new", "GL")
    plot_matrices(dict(zip(titles, np.split(values, 3))), "correlation_failure")


if __name__ == "__main__":
    two_examples()
    failed_study()
