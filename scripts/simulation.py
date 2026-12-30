"""Figure 5: simulated meta-analyses (Section 3.4).

Each study has four exposure levels and one binary confounder, which is as
strong as the typical covariate adjustment in the published data. The adjusted
logistic regression gives the log odds ratios and their covariance matrix, the
oracle. Every other method rebuilds this matrix from summary data only. The
slopes of the studies are then pooled in random-effects meta-analyses.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from plotting import save
from scipy.optimize import brentq
from scipy.special import expit
from studies import read_studies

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

METHODS = ("Oracle", "GL", "Hamling", "Crude", "Independent")
REFERENCES = (0.25, 0.10, 0.03)
CASES = (0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80)
HETEROGENEITY = (0.0, 0.05, 0.1)
NUMBERS = (5, 10, 20, 40)
SHOWN = 10  # number of studies in Figure 5
CHUNK = 500


class Design(NamedTuple):
    """How to simulate a study.

    The first two numbers are shares of the subjects. The heterogeneity is the
    standard deviation of the slope between studies.
    """

    reference: float
    cases: float
    size: int = 10_000
    heterogeneity: float = 0.0

    def cells(self):
        """The expected share of the subjects in each cell."""
        others = (1 - self.reference) / 3
        groups = np.array([self.reference, others, others, others])
        return np.column_stack(
            [groups * (1 - PREVALENCE), groups * PREVALENCE]
        ).ravel()

    def intercept(self) -> float:
        """The intercept that gives the expected share of cases."""
        others = MATRIX @ [*SLOPE * LEVELS[1:], 0, CONFOUNDER]
        return brentq(
            lambda b: self.cells() @ expit(b + others) - self.cases, -15, 15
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


def simulate_groups(design: Design, count: int, rng: np.random.Generator):
    """Simulate studies, and fit the adjusted regressions.

    Returns the cases and subjects of each group, and the log odds ratios of the
    exposed groups with their covariance matrices, one study per row.
    """
    slopes = rng.normal(SLOPE, design.heterogeneity, count)
    beta = np.empty((count, MATRIX.shape[1]))
    beta[:, :3] = np.outer(slopes, LEVELS[1:])
    beta[:, 3:] = design.intercept(), CONFOUNDER
    subjects = rng.multinomial(design.size, design.cells(), count)
    cases = rng.binomial(subjects, expit(beta @ MATRIX.T))
    beta, covariance, valid = fit_logistic(cases, subjects, beta)
    cases, subjects = (
        cells.reshape(count, 4, 2).sum(axis=2) for cells in (cases, subjects)
    )
    valid &= ((cases > 0) & (cases < subjects)).all(axis=1)
    result = cases, subjects, beta[:, :3], covariance[:, :3, :3]
    if valid.all():
        return result
    # Replace the few studies in which a log odds ratio has no finite estimate.
    others = simulate_groups(design, int(np.sum(~valid)), rng)
    return tuple(
        np.concatenate([part[valid], other])
        for part, other in zip(result, others)
    )


def estimate_slopes(cases, subjects, log_ratio, oracle):
    """The slope of one study and its variance, for each method."""
    variance = np.diag(oracle)
    crude = PseudoCounts(cases, subjects - cases, "OR")
    gl = fit_gl(log_ratio, subjects, cases.sum())
    hamling = fit_hamling(log_ratio, variance, crude.p, crude.z)
    matrices = [
        oracle,
        *(table.covariance(variance) for table in (gl, hamling, crude)),
        np.diag(variance),
    ]
    return [gls_slope(LEVELS[1:], log_ratio, matrix) for matrix in matrices]


def simulate_chunk(design: Design, chunk: int, count: int):
    """Simulate studies. The seed depends only on the design and the chunk."""
    reference, cases, size, heterogeneity = design
    shares = (round(1000 * x) for x in (reference, cases, heterogeneity))
    rng = np.random.default_rng([*shares, size, chunk])
    groups = simulate_groups(design, count, rng)
    return np.array([estimate_slopes(*study) for study in zip(*groups)])


def simulate(designs, count: int, pool: ProcessPoolExecutor) -> dict:
    """Slopes and variances for each design, by study and method."""
    jobs = [
        (design, chunk, min(CHUNK, count - start))
        for design in designs
        for chunk, start in enumerate(range(0, count, CHUNK))
    ]
    results = list(pool.map(simulate_chunk, *zip(*jobs)))
    return {
        design: np.concatenate(
            [r for job, r in zip(jobs, results) if job[0] == design]
        )
        for design in designs
    }


def meta_analyze(slopes, variances):
    """Pool slopes in a random-effects model, one meta-analysis per row.

    Uses restricted maximum likelihood, like dosresmeta by default. Returns the
    pooled slopes, their standard errors, and the heterogeneity as a standard
    deviation.
    """
    tau2 = np.maximum(slopes.var(axis=1, ddof=1) - variances.mean(axis=1), 0)
    for _ in range(1000):
        weights = 1 / (variances + tau2[:, None])
        total = weights.sum(axis=1)
        pooled = (weights * slopes).sum(axis=1) / total
        squares = weights**2
        leverage = squares.sum(axis=1) / total
        score = (squares * (slopes - pooled[:, None]) ** 2).sum(axis=1)
        score += leverage - total
        information = squares.sum(axis=1) + leverage**2
        information -= 2 * (squares * weights).sum(axis=1) / total
        update = np.maximum(tau2 + score / information, 0)
        converged = np.abs(update - tau2) <= 1e-10 * variances.mean(axis=1)
        tau2 = update
        if converged.all():
            return pooled, 1 / np.sqrt(total), np.sqrt(tau2)
    raise RuntimeError("The heterogeneity did not converge.")


def coverage(estimates, errors) -> float:
    """Percentage of 95% intervals that contain the true slope."""
    return 100 * np.mean(np.abs(estimates - SLOPE) < 1.96 * errors)


def compare(slopes, number: int):
    """Meta-analyses of the given number of studies, one row for each method.

    The columns are the variance of the pooled slope relative to the oracle, the
    coverage, and the median estimate of the heterogeneity.
    """
    used = len(slopes) // number * number
    groups = slopes[:used].reshape(-1, number, len(METHODS), 2)
    rows = []
    for i in range(len(METHODS)):
        pooled, error, heterogeneity = meta_analyze(
            groups[:, :, i, 0], groups[:, :, i, 1]
        )
        rows.append(
            (pooled.var(), coverage(pooled, error), np.median(heterogeneity))
        )
    rows = np.array(rows)
    rows[:, 0] /= rows[0, 0]
    return rows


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
    print("Largest change of a log ratio by adjustment, median over studies")
    print(f"{len(published)} published data sets: {np.median(published):.2f}")
    rng = np.random.default_rng(1)
    simulated = []
    for reference, cases in product(REFERENCES, CASES):
        design = Design(reference, cases, 1_000_000)
        groups = simulate_groups(design, 100, rng)
        changes = [confounding(*study[:3]) for study in zip(*groups)]
        simulated.append(np.median(changes))
    print("Simulated studies, without sampling variation: ", end="")
    print(f"{min(simulated):.2f} to {max(simulated):.2f}")


def print_single_studies(studies: dict) -> None:
    """Standard errors and coverage in single studies."""
    print("\nSingle studies: median error of the standard error of the slope,")
    print("and coverage of its 95% interval, lowest and highest setting")
    groups = [s for d, s in studies.items() if d.heterogeneity == 0]
    for i, method in enumerate(METHODS):
        ratios = [np.sqrt(s[:, i, 1] / s[:, 0, 1]) for s in groups]
        errors = [100 * (np.median(ratio) - 1) for ratio in ratios]
        cover = [coverage(s[:, i, 0], np.sqrt(s[:, i, 1])) for s in groups]
        print(f"{method:12s}{min(errors):6.1f}% to {max(errors):5.1f}%", end="")
        print(f"{min(cover):8.1f}% to {max(cover):.1f}%")


def print_meta_analyses(results: dict) -> None:
    """Meta-analyses in all settings, and by number of studies."""
    print("\nVariance of the pooled slope relative to the oracle, and coverage")
    print(f"minus that of the oracle, in {len(results)} settings")
    table = np.array(list(results.values()))
    for i, method in enumerate(METHODS[1:], 1):
        ratio, cover = table[:, i, 0], table[:, i, 1] - table[:, 0, 1]
        print(f"{method:12s}{ratio.min():6.3f} to {ratio.max():.3f}", end="")
        print(f"{cover.min():8.1f} to {cover.max():.1f}")

    print(f"\nIndependent, {SHOWN} studies: variance relative to the oracle")
    print("   SD  reference  cases" + "".join(f"{c:7.0%}" for c in CASES))
    last = len(METHODS) - 1
    for heterogeneity, reference in product(HETEROGENEITY, REFERENCES):
        print(f"{heterogeneity:5.2f}{reference:11.0%}       ", end="")
        for cases in CASES:
            design = Design(reference, cases, heterogeneity=heterogeneity)
            print(f"{results[design, SHOWN][last, 0]:7.2f}", end="")
        print()

    print("\nIndependent, by number of studies: geometric mean of the variance")
    print(
        f"relative to the oracle over {len(REFERENCES) * len(CASES)} settings"
    )
    print("   SD" + "".join(f"{number:7d}" for number in NUMBERS))
    for heterogeneity in HETEROGENEITY:
        print(f"{heterogeneity:5.2f}", end="")
        for number in NUMBERS:
            logs = [
                np.log(rows[last, 0])
                for (design, n), rows in results.items()
                if (design.heterogeneity, n) == (heterogeneity, number)
            ]
            print(f"{np.exp(np.mean(logs)):7.2f}", end="")
        print()


def print_sizes(studies: dict) -> None:
    """The effect of the size of the studies in one setting."""
    print(f"\n10% in the reference group, 20% cases, {SHOWN} studies. Variance")
    print("relative to the oracle, and median estimate of the SD")
    print("  size   SD  " + "".join(f"{method:>14s}" for method in METHODS))
    for design, slopes in studies.items():
        rows = compare(slopes, SHOWN)
        print(f"{design.size:6d}{design.heterogeneity:5.2f}  ", end="")
        print("".join(f"{x:7.2f}{y:7.3f}" for x, y in rows[:, [0, 2]]))


def plot(results: dict) -> None:
    """Variance of the pooled slope against the share of cases (Figure 5)."""
    styles = {
        "Independent": ("#00b894", "s", 5),
        "GL": ("#f47230", "^", 7),
        "Hamling": ("#257de0", "o", 5),
    }
    figure, axes = plt.subplots(
        len(HETEROGENEITY),
        len(REFERENCES),
        figsize=(9, 6),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for row, heterogeneity in zip(axes, HETEROGENEITY):
        for axis, reference in zip(row, REFERENCES):
            axis.axhline(1, color="#666666", ls="--", lw=1)
            for method, (color, marker, size) in styles.items():
                ratios = [
                    results[
                        Design(reference, cases, heterogeneity=heterogeneity),
                        SHOWN,
                    ][METHODS.index(method), 0]
                    for cases in CASES
                ]
                axis.plot(
                    100 * np.array(CASES),
                    ratios,
                    color=color,
                    marker=marker,
                    ms=size,
                    lw=2,
                    label=method,
                )
            axis.spines[["top", "right"]].set_visible(False)
        row[-1].yaxis.set_label_position("right")
        row[-1].set_ylabel(
            f"True SD of slopes: {heterogeneity:g}", rotation=270, labelpad=16
        )
    for axis, reference in zip(axes[0], REFERENCES):
        axis.set_title(f"{reference:.0%} in the reference group", fontsize=11)
    for axis in axes[-1]:
        axis.set_xlabel("Cases (% of subjects)")
        axis.set_xticks([5, 20, 50, 80])
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylim(0.85, 10)
    axes[0, 0].set_yticks([1, 2, 4, 8], [1, 2, 4, 8])
    axes[0, 0].minorticks_off()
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
        "--studies", type=int, default=18_000, help="studies in each setting"
    )
    parser.add_argument("--workers", type=int, help="default: all processors")
    arguments = parser.parse_args()

    print_confounding()
    designs = [
        Design(reference, cases, heterogeneity=heterogeneity)
        for reference, cases, heterogeneity in product(
            REFERENCES, CASES, HETEROGENEITY
        )
    ]
    sizes = [
        Design(0.10, 0.20, size, heterogeneity)
        for size, heterogeneity in product((2_000, 10_000), HETEROGENEITY)
    ]
    with ProcessPoolExecutor(arguments.workers) as executor:
        studies = simulate(designs, arguments.studies, executor)
        by_size = simulate(sizes, 4 * arguments.studies, executor)
    print_single_studies(studies)
    results = {
        (design, number): compare(slopes, number)
        for design, slopes in studies.items()
        for number in NUMBERS
    }
    print_meta_analyses(results)
    print_sizes(by_size)
    plot(results)
