"""Figure 3 and Section 3.2: GL and Hamling against published covariances.

Some papers give the reference group a confidence interval of its own. The
variance of that group is the covariance of the log ratios, which GL and
Hamling reconstruct from the other numbers in the paper. The covariances of
Wei and Higgins (2013, Statistics in Medicine 32:1191-1205) are compared as
well. A shared correlation has to be estimated from the studies of a
meta-analysis, so it is tested in ``simulation.py``.
"""

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from plotting import save
from simulation import LEVELS, read_sizes, simulate_groups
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
    "Wei and Higgins": ("#7f7f7f", "v"),
    "GL": ("#f47230", "^"),
    "Hamling": ("#257de0", "o"),
    "Crude": (None, None),
}
SHOWN = list(STYLES)[:4]  # in Figure 3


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
    print(f"{'':19}number  typical  over 10%  below 0.9  above 1.1    range")
    for method, ratio in zip(STYLES, ratios.T):
        error = np.abs(ratio - 1)
        print(
            f"{method:19}{ratio.size:6d}"
            f"{np.median(error):9.1%}{np.mean(error > 0.1):9.0%}"
            f"{np.sum(ratio < 0.9):10d}{np.sum(ratio > 1.1):11d}"
            f"{ratio.min():9.2f}-{ratio.max():.2f}"
        )


def plot(ratios: NDArray, averages: dict[str, NDArray]) -> None:
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9, 3.8), layout="constrained", width_ratios=(1, 1.65)
    )
    dashed = {"color": "#666666", "ls": "--", "lw": 1, "zorder": 1}
    left.plot([0, 1], [0, 1], **dashed)
    for method in SHOWN[1:]:
        color, marker = STYLES[method]
        left.scatter(
            averages["Published"], averages[method], s=26, color=color,
            marker=marker, lw=0, alpha=0.7, label=method, clip_on=False,
        )  # fmt: skip
    left.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    left.set_xlabel("Published correlation (average over pairs)")
    left.set_ylabel("Estimated correlation")
    left.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
        handletextpad=0.1, columnspacing=0.8,
    )  # fmt: skip

    right.axhline(1, **dashed)
    rng = np.random.default_rng(1)
    for place, (method, ratio) in enumerate(zip(SHOWN, ratios.T)):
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
    ticks = [0.7, 0.8, 1, 1.25, 1.5, 2]
    right.set_yscale("log")
    right.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    right.minorticks_off()
    right.set_xticks(
        range(len(SHOWN)), [name.replace("and ", "and\n") for name in SHOWN]
    )
    right.tick_params(axis="x", length=0)
    right.set_xlim(-0.6, len(SHOWN) - 0.4)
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


def check_group_variances(count: int = 1000) -> None:
    """How well such variances describe the exact covariance matrix."""
    print("\nStandard error of the slope with one variance for each group,")
    print("relative to the exact covariance matrix, in simulated studies")
    rng = np.random.default_rng(1)
    for size, real in read_sizes().items():
        studies = real.take(rng.integers(len(real.size), size=count))
        ratios = []
        for *_, log_ratio, exact in zip(*simulate_groups(studies, 0, rng)):
            reference, *others = group_variances(exact)
            approximate = reference + np.diag(others)
            _, numerator = gls_slope(LEVELS[1:], log_ratio, approximate)
            _, denominator = gls_slope(LEVELS[1:], log_ratio, exact)
            ratios.append((numerator / denominator) ** 0.5)
        low, middle, high = np.quantile(ratios, (0.05, 0.5, 0.95))
        print(f"{size}: {middle:.3f} (5%-95%: {low:.3f}-{high:.3f})")


def average_correlation(matrix: NDArray) -> float:
    return float(matrix[np.triu_indices_from(matrix, 1)].mean())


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
    return studies, matrices


if __name__ == "__main__":
    studies, matrices = reconstruct()

    # One row for each data set, and one column for each method.
    ratios = np.array([error_ratios(studies[k], matrices[k]) for k in studies])
    averages = {
        method: np.array(
            [
                average_correlation(matrix[method])
                for matrix in matrices.values()
            ]
        )
        for method in ("Published", *SHOWN[1:])
    }
    plot(ratios, averages)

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
    print()
    for method in ("GL", "Hamling"):
        for other in STYLES:
            if other != method:
                closer = np.sum(errors[method] < errors[other])
                print(f"{method} is closer than {other} in {closer}")

    published = averages["Published"]
    print(f"Published correlations: {published.min():.2f}", end="")
    print(f" to {published.max():.2f}")

    # Hazard ratios compare rates, but often come with numbers of subjects.
    use = np.array([s.measure == "RR" and not s.rate for s in values])
    as_rates = np.array([
        error_ratios(study.as_rates(), correlations(study.as_rates()))
        for study, selected in zip(values, use)
        if selected
    ])  # fmt: skip
    print_errors("RRs with numbers of subjects", ratios[use], papers[use])
    print_errors("The same as rate ratios", as_rates, papers[use])
    change = dict(zip(STYLES, np.abs(as_rates / ratios[use] - 1).max(axis=0)))
    print(f"Largest change: GL {change['GL']:.1%}, ", end="")
    print(f"Hamling {change['Hamling']:.1%}")

    check_group_variances()
