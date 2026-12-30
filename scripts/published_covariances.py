"""Figure 3 and Section 3.2: GL and Hamling against published covariances.

Some papers give the reference group a confidence interval of its own. The
variance of that group is the covariance of the log ratios, which GL and
Hamling reconstruct from the other numbers in the paper. Two other approaches
are compared as well: one common correlation for all data sets, as in marginal
models (Riley et al. 2007, Biostatistics 9:172-186), and the covariances of Wei
and Higgins (2013, Statistics in Medicine 32:1191-1205).
"""

from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from plotting import save
from scipy.optimize import minimize
from scipy.special import expit
from simulation import CONFOUNDING, LEVELS, SHARES, Design, simulate_groups
from studies import Study, read_studies

from correlation_correction import (
    NoSolutionError,
    fit_gl,
    fit_hamling,
    gls_slope,
)

# Intervals are printed with two decimals. In shorter intervals, on the log
# scale, rounding would dominate the variance of the reference group.
SHORTEST_INTERVAL = 0.1
STYLES = {
    "Independent": ("#00b894", "s"),
    "Common": ("#8e5bb5", "D"),
    "Wei and Higgins": ("#7f7f7f", "v"),
    "GL": ("#f47230", "^"),
    "Hamling": ("#257de0", "o"),
    "Crude": (None, None),
}


def correlations(study: Study) -> dict[str, NDArray]:
    """The published correlation matrix, and that of every method."""
    size = study.log_ratio.size
    published = np.full((size, size), study.covariance)
    np.fill_diagonal(published, study.variance)
    scale = np.sqrt(study.variance)
    crude = study.crude
    # The formula of Wei and Higgins for two log ratios, if the exposed groups
    # are arms without common participants and share the reference group.
    arms = np.full((size, size), crude.group_variance[0])
    np.fill_diagonal(arms, study.variance)
    gl = fit_gl(
        study.log_ratio, study.subjects, study.cases.sum(), study.measure
    )
    hamling = fit_hamling(
        study.log_ratio, study.variance, crude.p, crude.z, study.measure
    )
    return {
        "Published": published / np.outer(scale, scale),
        "Independent": np.eye(size),
        "Wei and Higgins": arms / np.outer(scale, scale),
        "GL": gl.correlation(),
        "Hamling": hamling.correlation(),
        "Crude": crude.correlation(),
    }


def common(size: int, correlation: float) -> NDArray:
    """A matrix with the same correlation for all pairs."""
    return np.eye(size) * (1 - correlation) + correlation


def fit_common_correlation(studies: list[Study]) -> float:
    """One correlation for all data sets, by restricted maximum likelihood.

    Every data set has its own slope over the positions of the groups. As in
    marginal models, a common variance is added to the reported ones.
    """

    def loss(parameters: NDArray) -> float:
        correlation, extra = expit(parameters[0]), np.exp(parameters[1])
        total = 0.0
        for study in studies:
            scale = np.sqrt(study.variance + extra)
            covariance = common(scale.size, correlation)
            covariance *= np.outer(scale, scale)
            position = study.exposure[1:] - study.exposure[0]
            slope, variance = gls_slope(position, study.log_ratio, covariance)
            residual = study.log_ratio - slope * position
            total += np.linalg.slogdet(covariance)[1] - np.log(variance)
            total += residual @ np.linalg.solve(covariance, residual)
        return total

    fit = minimize(loss, [0, -5], method="Nelder-Mead")
    if not fit.success:
        raise RuntimeError("The common correlation was not found.")
    return float(expit(fit.x[0]))


def slope_error(study: Study, correlation: NDArray) -> float:
    """Standard error of the slope over the positions of the groups."""
    scale = np.sqrt(study.variance)
    _, variance = gls_slope(
        study.exposure[1:] - study.exposure[0],
        study.log_ratio,
        correlation * np.outer(scale, scale),
    )
    return variance**0.5


def error_ratios(study: Study, matrices: dict[str, NDArray]) -> list[float]:
    """The standard error for every method, relative to the published one."""
    published = slope_error(study, matrices["Published"])
    return [slope_error(study, matrices[name]) / published for name in STYLES]


def print_errors(title: str, ratios: NDArray, papers: NDArray) -> None:
    print(f"\n{title}: {papers.size} data sets, {len(set(papers))} papers")
    print("                 typical  over 10%  below 0.9  above 1.1    range")
    for method, ratio in zip(STYLES, ratios.T):
        error = np.abs(ratio - 1)
        print(
            f"{method:16}{np.median(error):8.1%}{np.mean(error > 0.1):9.0%}"
            f"{np.sum(ratio < 0.9):10d}{np.sum(ratio > 1.1):11d}"
            f"{ratio.min():9.2f}-{ratio.max():.2f}"
        )


def plot(
    ratios: NDArray, averages: dict[str, list[float]], correlation: float
) -> None:
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9, 3.4), layout="constrained", width_ratios=(1, 1.65)
    )
    dashed = {"color": "#666666", "ls": "--", "lw": 1, "zorder": 1}
    left.plot([0, 1], [0, 1], **dashed)
    left.axhline(correlation, color=STYLES["Common"][0], lw=2, label="Common")
    for method in ("GL", "Hamling"):
        color, marker = STYLES[method]
        left.scatter(
            averages["Published"], averages[method], s=26, color=color,
            marker=marker, lw=0, alpha=0.7, label=method,
        )  # fmt: skip
    left.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    left.set_xlabel("Published correlation (average over pairs)")
    left.set_ylabel("Estimated correlation")
    left.legend(frameon=False, loc="upper left", handletextpad=0.2)

    right.axhline(1, **dashed)
    rng = np.random.default_rng(1)
    shown = {name.replace("and ", "and\n"): name for name in list(STYLES)[:5]}
    for place, (method, ratio) in enumerate(zip(shown.values(), ratios.T)):
        color, marker = STYLES[method]
        spread = place + rng.uniform(-0.27, 0.27, ratio.size)
        right.scatter(
            spread, ratio, s=22, color=color, marker=marker, lw=0, alpha=0.7,
            zorder=2,
        )  # fmt: skip
        middle = np.median(ratio)
        right.plot(
            [place - 0.36, place + 0.36], [middle] * 2, color="#191919", lw=2
        )
    ticks = [0.8, 1, 1.25, 1.5, 2]
    right.set_yscale("log")
    right.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    right.minorticks_off()
    right.set_xticks(range(len(shown)), shown)
    right.tick_params(axis="x", length=0)
    right.set_xlim(-0.6, len(shown) - 0.4)
    right.set_ylabel(
        "Standard error of the slope,\nrelative to the published covariance"
    )
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, "published_covariances")


def group_variances(covariance: NDArray) -> NDArray:
    """The variances of the groups, reference first, as such papers give them.

    The variance of the difference between any two groups is close to the sum of
    their variances (Plummer 2004, Statistics in Medicine 23:93-104).
    """
    full = np.pad(covariance, ((1, 0), (1, 0)))
    variances = np.full(len(full), np.diag(covariance).mean())
    for _ in range(1000):
        weights = 1 / variances
        total = weights.sum()
        weights /= total
        products = full @ weights
        variances = (
            np.diag(full) - 2 * products + weights @ products + 1 / total
        )
    return variances


def check_group_variances(studies: int = 100) -> None:
    """How well such variances describe the exact covariance matrix."""
    print("\nStandard error of the slope with one variance for each group,")
    print("relative to the exact covariance matrix, in simulated studies")
    rng = np.random.default_rng(1)
    for confounding, share in product(CONFOUNDING, SHARES):
        design, ratios = Design(confounding, share), []
        for _ in range(studies):
            _, _, log_ratio, exact = simulate_groups(design, rng)
            reference, *others = group_variances(exact)
            approximate = reference + np.diag(others)
            _, numerator = gls_slope(LEVELS[1:], log_ratio, approximate)
            _, denominator = gls_slope(LEVELS[1:], log_ratio, exact)
            ratios.append((numerator / denominator) ** 0.5)
        low, middle, high = np.quantile(ratios, [0.05, 0.5, 0.95])
        print(
            f"{confounding:7}{share:4.0%} in the reference group: "
            f"{middle:.2f} (5%-95%: {low:.2f}-{high:.2f})"
        )


def reconstruct() -> tuple[dict[str, Study], dict[str, dict]]:
    """The data sets that can be compared, and their correlation matrices."""
    collection = read_studies()
    studies, matrices = {}, {}
    for key, study in collection.items():
        if study.reference_interval < SHORTEST_INTERVAL:
            continue
        try:
            matrices[key] = correlations(study)
            studies[key] = study
        except NoSolutionError as error:
            print(f"{key} is left out: {error}")
    print(f"{len(studies)} of {len(collection)} data sets are compared")
    correlation = fit_common_correlation(list(studies.values()))
    print(f"Common correlation: {correlation:.2f}")
    for matrix in matrices.values():
        matrix["Common"] = common(len(matrix["GL"]), correlation)
    return studies, matrices


if __name__ == "__main__":
    studies, matrices = reconstruct()

    # One row for each data set, and one column for each method.
    ratios = np.array([error_ratios(studies[k], matrices[k]) for k in studies])
    averages = {
        method: [
            matrix[method][np.triu_indices_from(matrix[method], 1)].mean()
            for matrix in matrices.values()
        ]
        for method in ("Published", "GL", "Hamling")
    }
    correlation = next(iter(matrices.values()))["Common"][0, 1]
    plot(ratios, averages, correlation)

    values = list(studies.values())
    papers = np.array([key.split("-")[0] for key in studies])
    small = np.array([s.subjects[0] < 0.1 * s.subjects.sum() for s in values])
    adjustment = np.array(
        [np.abs(s.log_ratio - s.crude.log_ratio).max() for s in values]
    )
    groups = {
        "All": np.full(papers.size, True),
        "Reference group with 10% of the subjects or more": ~small,
        "Less than 10%": small,
        "Less than 10%, and adjustment changes a log ratio by more than 0.5": (
            small & (adjustment > 0.5)
        ),
    }
    for title, use in groups.items():
        print_errors(title, ratios[use], papers[use])
    errors = dict(zip(STYLES, np.abs(ratios - 1).T))
    closer = np.sum(errors["Hamling"] < errors["GL"])
    print(f"\nHamling is closer than GL in {closer} of {len(studies)}")

    published = np.array(averages["Published"])
    print(f"Published correlations: {published.min():.2f}", end="")
    print(f" to {published.max():.2f}")
    print("Typical and large errors with other common correlations")
    choices = {}
    for value in np.arange(0, 0.96, 0.01):
        error = np.array([
            slope_error(s, common(s.variance.size, value))
            / slope_error(s, matrices[key]["Published"])
            for key, s in studies.items()
        ])  # fmt: skip
        error = np.abs(error - 1)
        choices[value] = np.median(error), np.mean(error > 0.1)
    best = min(choices, key=choices.get)
    for value in (best, 0.2, 0.4, 0.6):
        value = min(choices, key=lambda choice: abs(choice - value))
        typical, large = choices[value]
        note = " (the best)" if value == best else ""
        print(f"  {value:.2f}: {typical:.1%}, over 10% {large:.0%}{note}")

    # Hazard ratios compare rates, but often come with numbers of subjects.
    use = np.array([s.measure == "RR" and not s.rate for s in values])
    rates = [s.as_rates() for s in values if s.measure == "RR" and not s.rate]
    as_rates = []
    for study in rates:
        matrix = correlations(study)
        matrix["Common"] = common(study.variance.size, correlation)
        as_rates.append(error_ratios(study, matrix))
    as_rates = np.array(as_rates)
    print_errors("RRs with numbers of subjects", ratios[use], papers[use])
    print_errors("The same as rate ratios", as_rates, papers[use])
    change = dict(zip(STYLES, np.abs(as_rates / ratios[use] - 1).max(axis=0)))
    print(f"Largest change: GL {change['GL']:.1%}, ", end="")
    print(f"Hamling {change['Hamling']:.1%}")

    check_group_variances()
