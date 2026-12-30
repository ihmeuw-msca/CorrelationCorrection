"""Figure 5: simulated meta-analyses (Section 3.4).

Every simulated study takes its number of subjects, the share in the reference
group, and the share of cases from a real study in the R package dosresmeta. It
has four exposure levels and one binary confounder, which is as strong as the
typical covariate adjustment in the published data. The adjusted logistic
regression gives the log odds ratios and their covariance matrix, the oracle.
Every other method approximates this matrix from summary data only. The slopes
of the studies are then pooled in random-effects meta-analyses.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from plotting import save
from scipy.optimize import brentq
from scipy.special import expit
from studies import DATA, read_studies

from correlation_correction import PseudoCounts, fit_gl, fit_hamling, gls_slope

LEVELS = np.arange(4)
SLOPE = 0.1
# Log odds ratio of the confounder, and the share of the subjects at each
# exposure level who have it.
CONFOUNDER = 1.0
PREVALENCE = 0.3 + LEVELS / 15
# Subjects with the same exposure and confounder are exchangeable, so a study is
# a table with one cell for each combination. The columns of the regression are
# the exposed groups, the intercept, and the confounder.
MATRIX = np.array(
    [[*(level == LEVELS[1:]), 1, w] for level, w in product(LEVELS, (0, 1))],
    dtype=float,
)

# The first six need only one study. The shared correlation is estimated from
# all studies in a meta-analysis.
METHODS = (
    "Oracle",
    "GL",
    "Hamling",
    "Crude",
    "Wei and Higgins",
    "Independent",
    "Shared correlation",
)
HETEROGENEITY = (0.0, 0.05, 0.1)
NUMBERS = (5, 10, 20, 40)
# Half of the real studies have fewer cases.
CASES = 450
SIZES = (f"Fewer than {CASES} cases", f"More than {CASES} cases")
CHUNK = 1000


class Studies(NamedTuple):
    """What the simulated studies take from real ones, one entry per study."""

    size: NDArray
    cells: NDArray  # expected share of the subjects in each cell
    intercept: NDArray  # which gives the expected share of cases

    def take(self, rows) -> "Studies":
        return Studies(*(column[rows] for column in self))


def plan_studies(size, reference, cases) -> Studies:
    """Plan studies with the given sizes, and shares in the reference group and
    of cases. The other subjects are divided equally among the exposed groups.
    """
    size, reference, cases = map(np.atleast_1d, (size, reference, cases))
    others = (1 - reference) / 3
    groups = np.column_stack([reference, others, others, others])
    cells = np.stack([groups * (1 - PREVALENCE), groups * PREVALENCE], axis=2)
    cells = cells.reshape(-1, 8)
    intercept = [find_intercept(*study) for study in zip(cells, cases)]
    return Studies(size, cells, np.array(intercept))


def find_intercept(cells, cases: float) -> float:
    """The intercept that gives the expected share of cases."""
    others = MATRIX @ [*SLOPE * LEVELS[1:], 0, CONFOUNDER]
    return brentq(lambda b: cells @ expit(b + others) - cases, -20, 20)


def read_sizes() -> dict[str, Studies]:
    """The studies in dosresmeta, by their number of cases."""
    path = DATA / "study_sizes.csv"
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    size, reference, cases = np.array(
        [
            [int(row[name]) for name in ("n", "reference", "cases")]
            for row in rows
        ]
    ).T
    studies = plan_studies(size, reference / size, cases / size)
    return dict(
        zip(SIZES, (studies.take(cases < CASES), studies.take(cases >= CASES)))
    )


def fit_logistic(cases, subjects, beta):
    """Fit the regressions of many studies at once, one study per row.

    Newton's method, started at beta. Returns the estimates, their covariance
    matrices, and whether they converged. They do not if there is no finite
    estimate, for example because a group has no cases.
    """
    for _ in range(30):
        mean = expit(beta @ MATRIX.T)
        weights = subjects * mean * (1 - mean)
        information = np.einsum("sc,ci,cj->sij", weights, MATRIX, MATRIX)
        information += 1e-12 * np.eye(MATRIX.shape[1])  # never singular
        gradient = (cases - subjects * mean) @ MATRIX
        step = np.linalg.solve(information, gradient[..., None])[..., 0]
        beta = beta + np.clip(step, -2, 2)
        converged = np.abs(step).max(axis=1) < 1e-9
        if converged.all():
            break
    return beta, np.linalg.inv(information), converged


def simulate_groups(
    studies: Studies, heterogeneity: float, rng: np.random.Generator
):
    """Simulate studies, and fit the adjusted regressions.

    Returns the cases and subjects of each group, and the log odds ratios of the
    exposed groups with their covariance matrices, one study per row.
    """
    count = len(studies.size)
    slopes = rng.normal(SLOPE, heterogeneity, count)
    beta = np.empty((count, MATRIX.shape[1]))
    beta[:, :3] = np.outer(slopes, LEVELS[1:])
    beta[:, 3] = studies.intercept
    beta[:, 4] = CONFOUNDER
    subjects = rng.multinomial(studies.size, studies.cells)
    cases = rng.binomial(subjects, expit(beta @ MATRIX.T))
    beta, covariance, valid = fit_logistic(cases, subjects, beta)
    cases, subjects = (
        cells.reshape(count, 4, 2).sum(axis=2) for cells in (cases, subjects)
    )
    valid &= ((cases > 0) & (cases < subjects)).all(axis=1)
    result = cases, subjects, beta[:, :3], covariance[:, :3, :3]
    if not valid.all():
        # Simulate the few studies again that have no finite estimate.
        again = simulate_groups(studies.take(~valid), heterogeneity, rng)
        for part, new in zip(result, again):
            part[~valid] = new
    return result


def estimate_slopes(cases, subjects, log_ratio, oracle):
    """The slope of one study and its variance, for the first six methods."""
    variance = np.diag(oracle)
    crude = PseudoCounts(cases, subjects - cases, "OR")
    gl = fit_gl(log_ratio, subjects, cases.sum())
    hamling = fit_hamling(log_ratio, variance, crude.p, crude.z)
    # Wei and Higgins: every covariance is the variance of the reference group.
    arms = np.full((3, 3), crude.group_variance[0])
    np.fill_diagonal(arms, variance)
    matrices = [
        oracle,
        *(table.covariance(variance) for table in (gl, hamling, crude)),
        arms,
        np.diag(variance),
    ]
    return [gls_slope(LEVELS[1:], log_ratio, matrix) for matrix in matrices]


def simulate_chunk(size: str, heterogeneity: float, chunk: int, count: int):
    """Simulate studies. The seed depends only on the setting and the chunk.

    Returns the slopes and their variances for the first six methods, and the
    log odds ratios with their variances.
    """
    seed = SIZES.index(size), round(1000 * heterogeneity), chunk
    rng = np.random.default_rng(seed)
    real = read_sizes()[size]
    studies = real.take(rng.integers(len(real.size), size=count))
    groups = simulate_groups(studies, heterogeneity, rng)
    slopes = np.array([estimate_slopes(*study) for study in zip(*groups)])
    _, _, log_ratio, covariance = groups
    return slopes, log_ratio, np.diagonal(covariance, axis1=1, axis2=2)


def search(loss, upper, tolerance: float):
    """Minimize a loss for many meta-analyses at once, from zero to upper.

    Upper has one row for each meta-analysis, and one column for each argument
    of the loss. A grid of values is refined around the best one, so that the
    search does not stop at a local minimum.
    """
    arguments = upper.shape[1]
    # The first grid is denser close to zero.
    steps, spacing = np.linspace(0, 1, 25) ** 2, 1 / 12
    low, width = np.zeros_like(upper), upper
    while True:
        grid = np.array(list(product(steps, repeat=arguments)))
        values = [loss(*(low + width * point).T) for point in grid]
        best = low + width * grid[np.argmin(values, axis=0)]
        if (width <= tolerance * upper).all():
            return best.T
        low, high = best - spacing * width, best + spacing * width
        low, high = np.maximum(low, 0), np.minimum(high, upper)
        width = high - low
        steps, spacing = np.linspace(0, 1, 9), 1 / 8


def meta_analyze(slopes, variances):
    """Pool slopes in a random-effects model, one meta-analysis per row.

    Uses restricted maximum likelihood, like dosresmeta by default. Returns the
    pooled slopes, their standard errors, and the heterogeneity as a standard
    deviation.
    """

    def pool(deviation):
        weights = 1 / (variances + deviation[:, None] ** 2)
        total = weights.sum(axis=1)
        return weights, total, (weights * slopes).sum(axis=1) / total

    def loss(deviation):
        weights, total, pooled = pool(deviation)
        squares = weights * (slopes - pooled[:, None]) ** 2
        return (squares - np.log(weights)).sum(axis=1) + np.log(total)

    (deviation,) = search(loss, np.ptp(slopes, axis=1, keepdims=True), 1e-6)
    _, total, pooled = pool(deviation)
    return pooled, 1 / np.sqrt(total), deviation


def shared_slopes(log_ratio, variance, correlation):
    """Slopes if all pairs of log ratios in a study have the same correlation.

    Arrays have one row for each study in their last two dimensions. Returns the
    slopes, their variances, and the terms of the likelihood that do not depend
    on the slope.
    """
    x, y = LEVELS[1:] / np.sqrt(variance), log_ratio / np.sqrt(variance)
    size = x.shape[-1]
    ratio = correlation / (1 + (size - 1) * correlation)

    def product(a, b):
        cross = ratio * a.sum(axis=-1) * b.sum(axis=-1)
        return ((a * b).sum(axis=-1) - cross) / (1 - correlation)

    information = product(x, x)
    slope = product(x, y) / information
    rest = product(y, y) + np.log(variance).sum(axis=-1)
    rest += (size - 1) * np.log1p(-correlation)
    rest += np.log1p((size - 1) * correlation)
    return slope, 1 / information, rest


def fit_shared_correlation(log_ratio, variance):
    """The correlation in a marginal model, for each meta-analysis.

    The model has one slope, one correlation, and one variance in addition to
    the reported ones, for all studies in a meta-analysis (Riley et al. 2008,
    Biostatistics 9:172-186). Uses restricted maximum likelihood.
    """

    def loss(angle, deviation):
        slope, inverse, rest = shared_slopes(
            log_ratio,
            variance + deviation[:, None, None] ** 2,
            np.tanh(angle)[:, None],
        )
        information = (1 / inverse).sum(axis=1)
        total = (slope / inverse).sum(axis=1)
        return rest.sum(axis=1) - total**2 / information + np.log(information)

    upper = np.column_stack(
        [
            np.full(len(log_ratio), np.arctanh(0.995)),
            np.ptp(log_ratio, axis=(1, 2)),
        ]
    )
    angle, _ = search(loss, upper, 1e-3)
    return np.tanh(angle)


def compare(slopes, log_ratio, variance, number: int):
    """Meta-analyses of the given number of studies, one row for each method.

    The columns are the variance of the pooled slope relative to the oracle, the
    coverage of its 95% interval, and the median estimate of the heterogeneity.
    Also returns the shared correlations.
    """
    used = len(slopes) // number * number
    slopes, log_ratio, variance = (
        part[:used].reshape(-1, number, *part.shape[1:])
        for part in (slopes, log_ratio, variance)
    )
    correlation = fit_shared_correlation(log_ratio, variance)
    shared = shared_slopes(log_ratio, variance, correlation[:, None])[:2]
    studies = [(s[..., 0], s[..., 1]) for s in np.moveaxis(slopes, 2, 0)]
    rows = []
    for estimates, variances in (*studies, shared):
        pooled, error, heterogeneity = meta_analyze(estimates, variances)
        coverage = 100 * np.mean(np.abs(pooled - SLOPE) < 1.96 * error)
        rows.append((pooled.var(), coverage, np.median(heterogeneity)))
    rows = np.array(rows)
    rows[:, 0] /= rows[0, 0]
    return rows, correlation


def confounding(cases, subjects, log_ratio) -> float:
    """Largest difference between adjusted and crude log ratios."""
    crude = PseudoCounts(cases, subjects - cases, "OR").log_ratio
    return np.abs(log_ratio - crude).max()


def print_confounding() -> None:
    """How much adjustment changes published and simulated log ratios."""
    published = [
        np.abs(study.log_ratio - study.crude.log_ratio).max()
        for name in ("published_covariances", "targeted_search")
        for study in read_studies(name).values()
    ]
    print("Largest change of a log ratio by adjustment")
    print(f"{len(published)} published data sets, median: ", end="")
    print(f"{np.median(published):.2f}")
    # Without sampling variation: the same shares, but many subjects.
    changes = []
    rng = np.random.default_rng(1)
    for studies in read_sizes().values():
        large = studies._replace(size=np.full(len(studies.size), 10**10))
        groups = simulate_groups(large, 0, rng)
        changes += [confounding(*study[:3]) for study in zip(*groups)]
    print(f"{len(changes)} simulated studies: ", end="")
    print(f"{min(changes):.2f} to {max(changes):.2f}")


def print_single_studies(slopes) -> None:
    """Errors of the standard errors in single studies."""
    print("\nStandard error of the slope of one study, relative to the oracle")
    print(f"{'':20}      5%  median     95%  error under 5%")
    ratios = np.sqrt(slopes[:, :, 1] / slopes[:, :1, 1])
    for method, ratio in zip(METHODS, ratios.T):
        quantiles = np.quantile(ratio, (0.05, 0.5, 0.95))
        print(f"{method:20}" + "".join(f"{x:8.3f}" for x in quantiles), end="")
        print(f"{np.mean(np.abs(ratio - 1) < 0.05):16.1%}")


def print_meta_analyses(results: dict) -> None:
    """Meta-analyses in every setting."""
    print("\nVariance of the pooled slope relative to the oracle, coverage of")
    print("its 95% interval, and median estimate of the heterogeneity")
    print(f"{'':32}" + "".join(f"{method:>20}" for method in METHODS))
    for (size, heterogeneity, number), (rows, correlation) in results.items():
        print(f"{size:20}{heterogeneity:6.2f}{number:4d}  ", end="")
        print(
            "".join("{:8.3f}{:6.1f}{:6.3f}".format(*row) for row in rows),
            end="",
        )
        low, middle, high = np.quantile(correlation, (0.05, 0.5, 0.95))
        print(f"  r: {middle:.2f} ({low:.2f}-{high:.2f})")


def plot(results: dict) -> None:
    """Variance of the pooled slope against the number of studies (Figure 5)."""
    styles = {
        "Independent": ("#00b894", "s", 5),
        "Shared correlation": ("#8e5bb5", "D", 5),
        "Wei and Higgins": ("#7f7f7f", "v", 9),
        "GL": ("#f47230", "^", 7),
        "Hamling": ("#257de0", "o", 4),
    }
    figure, axes = plt.subplots(
        len(SIZES),
        len(HETEROGENEITY),
        figsize=(9, 5),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for row, size in zip(axes, SIZES):
        for axis, heterogeneity in zip(row, HETEROGENEITY):
            axis.axhline(1, color="#666666", ls="--", lw=1)
            for method, (color, marker, points) in styles.items():
                axis.plot(
                    NUMBERS,
                    [
                        results[size, heterogeneity, number][0][
                            METHODS.index(method), 0
                        ]
                        for number in NUMBERS
                    ],
                    color=color,
                    marker=marker,
                    ms=points,
                    lw=2,
                    label=method,
                )
            axis.spines[["top", "right"]].set_visible(False)
        row[-1].yaxis.set_label_position("right")
        row[-1].set_ylabel(size, rotation=270, labelpad=16)
    for axis, heterogeneity in zip(axes[0], HETEROGENEITY):
        title = f"True SD of slopes: {heterogeneity:g}"
        axis.set_title(title, fontsize=11)
    for axis in axes[-1]:
        axis.set_xlabel("Number of studies")
        axis.set_xscale("log", base=2)
        axis.set_xticks(NUMBERS, NUMBERS)
    figure.supylabel(
        "Variance of the pooled slope, relative to the oracle", fontsize=11
    )
    figure.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=len(styles),
        frameon=False,
    )
    save(figure, "simulated_meta_analyses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--studies", type=int, default=180_000, help="studies in each setting"
    )
    parser.add_argument("--workers", type=int, help="default: all processors")
    arguments = parser.parse_args()

    print_confounding()
    settings = list(product(SIZES, HETEROGENEITY))
    chunks = range(-(-arguments.studies // CHUNK))
    count = min(CHUNK, arguments.studies)
    with ProcessPoolExecutor(arguments.workers) as executor:
        jobs = [(*s, chunk, count) for s in settings for chunk in chunks]
        parts = list(executor.map(simulate_chunk, *zip(*jobs)))
        studies = {
            setting: [
                np.concatenate(columns)
                for columns in zip(
                    *(p for job, p in zip(jobs, parts) if job[:2] == setting)
                )
            ]
            for setting in settings
        }
        jobs = [(*s, number) for s in settings for number in NUMBERS]
        comparisons = executor.map(
            compare, *zip(*((*studies[job[:2]], job[2]) for job in jobs))
        )
        results = dict(zip(jobs, comparisons))
    print_single_studies(np.concatenate([s[0] for s in studies.values()]))
    print_meta_analyses(results)
    plot(results)
