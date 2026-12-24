"""Figures 5-6: distance from the oracle in simulated studies (Section 3.4).

Each realization simulates individuals, fits the covariate-adjusted logistic
regression, and rebuilds its covariance matrix from summary data only.
"""

import argparse
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from plotting import plot_matrices, save
from scipy.special import expit

from correlation_correction import PseudoCounts, fit_gl, fit_hamling, gls_slope

LEVELS = np.arange(4)
SLOPE = 0.02
METHODS = ("Oracle", "GL", "Hamling", "Crude", "WLS")


@dataclass(frozen=True)
class Scenario:
    samples: int
    exposure_shares: tuple[float, ...]
    beta_y: float
    beta_w: float


SCENARIOS = {
    # The settings in the text of Section 3.4.
    "mild": Scenario(40_000, (0.25, 0.25, 0.25, 0.25), 0.05, 1.0),
    # Strong confounding and a small reference group.
    "strong": Scenario(10_000, (0.02, 0.33, 0.33, 0.32), 1.0, 5.0),
}


def fit_logistic(design, outcome):
    """Return the maximum likelihood estimate and its covariance matrix."""
    beta = np.zeros(design.shape[1])
    for _ in range(50):
        mean = expit(design @ beta)
        weighted = design * (mean * (1 - mean))[:, None]
        information = weighted.T @ design
        step = np.linalg.solve(information, design.T @ (outcome - mean))
        beta += step
        if np.abs(step).max() < 1e-10:
            return beta, np.linalg.inv(information)
    raise RuntimeError("The logistic regression did not converge.")


def simulate(scenario: Scenario, rng: np.random.Generator):
    """Return the covariance matrix and the slope estimate of each method."""
    size = scenario.samples
    x = rng.choice(LEVELS, size=size, p=scenario.exposure_shares)
    y, z = rng.random((2, size))
    w = rng.random(size) < 0.1 + x / 4
    odds = -0.1 + SLOPE * x + scenario.beta_y * y - 0.05 * z
    outcome = rng.random(size) < expit(odds + scenario.beta_w * w)

    dummies = x[:, None] == LEVELS[1:]
    design = np.column_stack([dummies, np.ones(size), y, z, w]).astype(float)
    beta, covariance = fit_logistic(design, outcome)
    log_ratio, oracle = beta[:3], covariance[:3, :3]
    variance = np.diag(oracle)

    subjects = np.bincount(x, minlength=4)
    cases = np.bincount(x, weights=outcome, minlength=4)
    crude = PseudoCounts(cases, subjects - cases, "OR")
    fits = {
        "GL": fit_gl(log_ratio, subjects, cases.sum()),
        "Hamling": fit_hamling(log_ratio, variance, crude.p, crude.z),
        "Crude": crude,
    }
    matrices = {"Oracle": oracle, "WLS": np.diag(variance)}
    matrices |= {name: fit.covariance(variance) for name, fit in fits.items()}
    slopes = [gls_slope(LEVELS[1:], log_ratio, matrices[m]) for m in METHODS]
    return [matrices[m] for m in METHODS], slopes


def run(name: str, realizations: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    results = [simulate(SCENARIOS[name], rng) for _ in range(realizations)]
    matrices = np.array([result[0] for result in results])
    slopes = np.array([result[1] for result in results])
    error = np.abs(matrices - matrices[:, :1]).mean(axis=0)

    print(f"\nScenario: {name}, {SCENARIOS[name]}")
    print("Mean absolute error x 1e5, then slope mean and SD, variance mean")
    print("and SD x 1e5, and coverage of 95% intervals")
    print(
        f"{'':9s}{'(1,2)':>8s}{'(1,3)':>8s}{'(2,3)':>8s}"
        f"{'slope':>9s}{'SD':>8s}{'variance':>10s}{'SD':>8s}{'cover':>7s}"
    )
    mean, spread = slopes.mean(axis=0), slopes.std(axis=0, ddof=1)
    covered = np.abs(slopes[..., 0] - SLOPE) < 1.96 * np.sqrt(slopes[..., 1])
    for i, method in enumerate(METHODS):
        entries = "".join(
            f"{1e5 * error[i][pair]:8.2f}" for pair in ((0, 1), (0, 2), (1, 2))
        )
        print(
            f"{method:9s}{entries}{mean[i, 0]:9.4f}{spread[i, 0]:8.4f}"
            f"{1e5 * mean[i, 1]:10.3f}{1e5 * spread[i, 1]:8.3f}"
            f"{covered[:, i].mean():7.3f}"
        )

    plot_matrices(
        {m: error[METHODS.index(m)] for m in ("GL", "Hamling", "Crude")},
        f"MAE_cov_mat_{name}",
        label="Mean absolute error",
    )
    figure, axes = plt.subplots(
        1, 2, figsize=(9, 3), sharey=True, layout="constrained"
    )
    titles = ("Slope estimate", "Variance estimate")
    for column, (axis, title) in enumerate(zip(axes, titles)):
        axis.errorbar(
            mean[:, column],
            METHODS,
            xerr=spread[:, column],
            fmt="o",
            capsize=4,
            color="#257de0",
        )
        axis.set_xlabel(f"{title} (mean ± 1 SD)")
        axis.locator_params(axis="x", nbins=6)
        axis.grid(axis="x", color="#e5e5e5")
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    axes[0].axvline(SLOPE, color="#666666", ls="--", lw=1)
    axes[0].invert_yaxis()
    save(figure, f"sim_results_{name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--realizations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    for scenario in SCENARIOS:
        run(scenario, arguments.realizations, arguments.seed)
