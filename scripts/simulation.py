"""Table 6: distance from the oracle in simulated studies (Section 3.4).

Each realization simulates individuals, fits the covariate-adjusted logistic
regression, and rebuilds its covariance matrix from summary data only.
"""

import argparse
from dataclasses import dataclass

import numpy as np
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


def to_correlation(covariance):
    scale = np.sqrt(np.diagonal(covariance, axis1=-2, axis2=-1))
    return covariance / (scale[..., :, None] * scale[..., None, :])


def run(name: str, realizations: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    results = [simulate(SCENARIOS[name], rng) for _ in range(realizations)]
    matrices = np.array([result[0] for result in results])
    slopes = np.array([result[1] for result in results])

    correlations = to_correlation(matrices)
    pairs = np.triu_indices(3, 1)
    error = np.abs(correlations - correlations[:, :1])[:, :, pairs[0], pairs[1]]
    covered = np.abs(slopes[..., 0] - SLOPE) < 1.96 * np.sqrt(slopes[..., 1])
    columns = {
        "Corr.": correlations[:, :, pairs[0], pairs[1]].mean(axis=(0, 2)),
        "Error": error.mean(axis=(0, 2)),
        "Slope": slopes[..., 0].mean(axis=0),
        "SD": slopes[..., 0].std(axis=0, ddof=1),
        "SE": np.sqrt(slopes[..., 1]).mean(axis=0),
        "Cover": covered.mean(axis=0),
    }
    print(f"\nScenario: {name}, {SCENARIOS[name]}")
    print("Mean correlation, its mean absolute error, slope mean and SD,")
    print("mean standard error, and coverage of 95% intervals")
    print(f"{'':9s}" + "".join(f"{column:>9s}" for column in columns))
    for i, method in enumerate(METHODS):
        row = "".join(f"{values[i]:9.4f}" for values in columns.values())
        print(f"{method:9s}{row}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--realizations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    for scenario in SCENARIOS:
        run(scenario, arguments.realizations, arguments.seed)
