"""Figure 3 and Table 5: RRs with no solution or with two (Section 3.3)."""

import matplotlib.pyplot as plt
import numpy as np
from plotting import save
from studies import ALCOHOL_BREAST_CANCER

from correlation_correction import (
    PseudoCounts,
    gls_slope,
    hamling_solutions,
)
from correlation_correction.hamling import _solve_reference

EXPOSURE = [1, 2, 3]
TWO_SOLUTIONS = PseudoCounts(
    cases=[150, 60, 60, 300], noncases=[100, 540, 140, 200], measure="RR"
)


def overall_rate(c, log_ratio, variance, p, sign):
    """The overall odds or risk rho(c) of the table with reference rate c."""
    ratio = np.exp(log_ratio)
    _, weights = _solve_reference(c, ratio, np.array(variance), p, sign)
    return c * (p + (1 - p) * (weights * ratio).sum(axis=1))


def plot_equations() -> None:
    study = ALCOHOL_BREAST_CANCER
    crude, two = study.crude, TWO_SOLUTIONS
    panels = {
        "ORs: always a solution": (
            study.log_ratio, study.variance, crude.p, crude.z, "OR", 1.5,
        ),
        "RRs: two solutions": (
            two.log_ratio, two.variance, two.p, two.z, "RR", 1,
        ),
        "RRs: no solution": (
            np.log([0.9328, 0.062]), [1.0, 1.0], 0.1, 1.1, "RR", 1,
        ),
    }  # fmt: skip
    figure, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
    for axis, (title, inputs) in zip(axes, panels.items()):
        *summaries, measure, right = inputs
        log_ratio, variance, p, z = summaries
        if measure == "RR":
            right = min(1, np.exp(-log_ratio.max()))
        c = np.linspace(1e-4, right * (1 - 1e-6), 1000)
        rate = overall_rate(
            c, log_ratio, variance, p, 1 if measure == "OR" else -1
        )
        axis.plot(c, rate, color="#257de0", lw=2)
        axis.axhline(1 / z, color="#666666", ls="--", lw=1.2)
        axis.annotate(
            "reported, 1/z",
            (0.02, 1 / z),
            xycoords=("axes fraction", "data"),
            xytext=(0, 4),
            textcoords="offset points",
            color="#666666",
        )
        roots = [
            fit.cases[0] / fit.denominator[0]
            for fit in hamling_solutions(*summaries, measure)
        ]
        axis.plot(roots, [1 / z] * len(roots), "o", color="#191919", ms=7)
        name = "odds" if measure == "OR" else "risk"
        axis.set_title(title, fontsize=11)
        axis.set_xlabel(f"Reference {name}, $c$")
        axis.set_ylabel(rf"Overall {name}, $\rho(c)$")
        axis.set_xlim(0, right)
        axis.set_ylim(0, 1.3 * max(rate.max(), 1 / z))
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, "relative_risk_solutions")


def print_two_solutions() -> None:
    table = TWO_SOLUTIONS
    log_ratio, variance = table.log_ratio, table.variance
    print("RRs", np.round(np.exp(log_ratio), 3), "variances", variance)
    print(f"p = {table.p:.4f}, z = {table.z:.4f}")
    solutions = hamling_solutions(log_ratio, variance, table.p, table.z, "RR")
    for fit in solutions:
        slope, slope_variance = gls_slope(
            EXPOSURE, log_ratio, fit.covariance(variance)
        )
        error = 1.96 * slope_variance**0.5
        print("\nCases   ", np.round(fit.cases, 1))
        print("Subjects", np.round(fit.subjects, 1))
        print("Risks   ", np.round(fit.cases / fit.subjects, 2))
        print(np.round(fit.correlation(), 2))
        print(
            f"Slope {slope:.3f} ({slope - error:.3f}, {slope + error:.3f}), "
            f"z = {slope / slope_variance**0.5:.2f}"
        )


def count_solutions(draws: int = 2000) -> None:
    """How often random tables share their summaries with another table."""
    print("\nHighest risk, and share of tables with several solutions")
    for highest in (0.05, 0.1, 0.2, 0.5, 0.99):
        rng = np.random.default_rng(5)
        several = 0
        for _ in range(draws):
            size = rng.integers(2, 9)
            subjects = 10 ** rng.uniform(1, 5, size)
            risk = rng.uniform(0.001, highest, size)
            table = PseudoCounts(subjects * risk, subjects * (1 - risk), "RR")
            solutions = hamling_solutions(
                table.log_ratio, table.variance, table.p, table.z, "RR"
            )
            several += len(solutions) > 1
        print(f"{highest:5.2f}{several / draws:8.1%}")


if __name__ == "__main__":
    plot_equations()
    print_two_solutions()
    count_solutions()
