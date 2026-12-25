"""Tables 7 and 10 and Figure 5: simulated studies (Sections 3.4-3.5).

Each study simulates individuals, fits the covariate-adjusted logistic
regression, and rebuilds the covariance matrix of its log odds ratios from
summary data only. The meta-analyses then pool the slopes of such studies.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from plotting import OUTPUT, save
from scipy.special import expit

from correlation_correction import PseudoCounts, fit_gl, fit_hamling, gls_slope

LEVELS = np.arange(4)
SLOPE = 0.02
METHODS = ("Oracle", "GL", "Hamling", "Crude", "Independent")
# Effects of the covariates Y and W on the log odds of being a case.
CONFOUNDING = {"mild": (0.05, 1.0), "strong": (1.0, 5.0)}
SHARES = (0.25, 0.10, 0.05, 0.02)
SIZES = (2_000, 10_000)
HETEROGENEITY = (0.0, 0.05, 0.1)
NUMBERS = (5, 10, 20, 40)
CHUNK = 250


class Design(NamedTuple):
    """How to simulate a study.

    The share is that of the individuals who are in the reference group. The
    heterogeneity is the standard deviation of the slope between studies.
    """

    confounding: str
    share: float
    size: int = 10_000
    heterogeneity: float = 0.0


def fit_logistic(matrix, outcome, beta):
    """Return the maximum likelihood estimate and its covariance matrix.

    Newton's method, started at beta. Returns None if there is no finite
    estimate, for example because a group has no cases.
    """
    for _ in range(25):
        mean = expit(matrix @ beta)
        weighted = matrix * (mean * (1 - mean))[:, None]
        information = weighted.T @ matrix
        try:
            step = np.linalg.solve(information, matrix.T @ (outcome - mean))
        except np.linalg.LinAlgError:
            return None
        beta = beta + step
        if np.abs(step).max() < 1e-8:
            return beta, np.linalg.inv(information)
    return None


def simulate_groups(design: Design, rng: np.random.Generator):
    """Simulate the individuals of one study, and fit the adjusted regression.

    Returns the cases and subjects of each group, and the log odds ratios of the
    exposed groups with their covariance matrix.
    """
    size, others = design.size, (1 - design.share) / 3
    beta_y, beta_w = CONFOUNDING[design.confounding]
    fit = None
    while fit is None:
        slope = rng.normal(SLOPE, design.heterogeneity)
        x = rng.choice(LEVELS, size=size, p=(design.share, *[others] * 3))
        y, z = rng.random((2, size))
        w = rng.random(size) < 0.1 + x / 4
        groups = x[:, None] == LEVELS[1:]
        matrix = np.column_stack([groups, np.ones(size), y, z, w]).astype(float)
        truth = np.array([*slope * LEVELS[1:], -0.1, beta_y, -0.05, beta_w])
        outcome = rng.random(size) < expit(matrix @ truth)
        fit = fit_logistic(matrix, outcome, truth)
    subjects = np.bincount(x, minlength=4)
    cases = np.bincount(x, weights=outcome, minlength=4)
    return cases, subjects, fit[0][:3], fit[1][:3, :3]


def simulate_study(design: Design, rng: np.random.Generator):
    """Simulate one study, and estimate its slope with each method.

    Returns the summary data (cases, subjects, log odds ratios and variances,
    with zeros for the reference group), the slope and its variance for each
    method, and the mean correlation for each method.
    """
    cases, subjects, log_ratio, oracle = simulate_groups(design, rng)
    variance = np.diag(oracle)
    crude = PseudoCounts(cases, subjects - cases, "OR")
    gl = fit_gl(log_ratio, subjects, cases.sum())
    hamling = fit_hamling(log_ratio, variance, crude.p, crude.z)
    matrices = [
        oracle,
        *(table.covariance(variance) for table in (gl, hamling, crude)),
        np.diag(variance),
    ]
    summary = [cases, subjects, [0, *log_ratio], [0, *variance]]
    slopes = [gls_slope(LEVELS[1:], log_ratio, matrix) for matrix in matrices]
    scale = np.sqrt(np.outer(variance, variance))
    pairs = np.triu_indices(3, 1)
    correlations = [(matrix / scale)[pairs].mean() for matrix in matrices]
    return summary, slopes, correlations


def simulate_chunk(design: Design, chunk: int, count: int):
    """Simulate studies. The seed depends only on the design and the chunk."""
    confounding, share, size, heterogeneity = design
    seed = (
        list(CONFOUNDING).index(confounding),
        round(100 * share),
        size,
        round(100 * heterogeneity),
        chunk,
    )
    rng = np.random.default_rng(seed)
    studies = [simulate_study(design, rng) for _ in range(count)]
    return [np.array(part) for part in zip(*studies)]


def simulate(designs, count: int, pool: ProcessPoolExecutor) -> dict:
    """Simulate studies for each design, on all processors."""
    jobs = [
        (design, chunk, min(CHUNK, count - start))
        for design in designs
        for chunk, start in enumerate(range(0, count, CHUNK))
    ]
    results = list(pool.map(simulate_chunk, *zip(*jobs)))
    return {
        design: [
            np.concatenate(parts)
            for parts in zip(
                *(r for job, r in zip(jobs, results) if job[0] == design)
            )
        ]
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


def single_studies(count: int, pool: ProcessPoolExecutor) -> None:
    """Print Table 7, and save studies for r/simulated_studies.R."""
    designs = [Design(c, share) for c in CONFOUNDING for share in SHARES]
    studies = simulate(designs, count, pool)
    print("\nTable 7. Coverage of 95% intervals for the slope of one study.")
    print("Below: mean correlation, and the mean slope, its SD, and mean SE")
    for measure in ("coverage", "correlation", "slope", "SD", "SE"):
        print(f"\n{measure:12s}", end="")
        print("".join(f"{d.confounding:>7s}{d.share:4.0%}" for d in designs))
        for i, method in enumerate(METHODS):
            row = []
            for _, slopes, correlations in studies.values():
                estimates, errors = slopes[:, i, 0], np.sqrt(slopes[:, i, 1])
                row.append(
                    {
                        "coverage": f"{coverage(estimates, errors):11.1f}",
                        "correlation": f"{correlations[:, i].mean():11.3f}",
                        "slope": f"{estimates.mean():11.4f}",
                        "SD": f"{estimates.std(ddof=1):11.4f}",
                        "SE": f"{errors.mean():11.4f}",
                    }[measure]
                )
            print(f"{method:12s}" + "".join(row))

    rows = [
        (design.confounding, design.share, study, *group)
        for design, (summaries, *_) in studies.items()
        for study, summary in enumerate(summaries[:2000])
        for group in zip(LEVELS, *summary)
    ]
    OUTPUT.mkdir(exist_ok=True)
    np.savetxt(
        OUTPUT / "simulated_studies.csv",
        np.array(rows, dtype=object),
        fmt=["%s", "%g", "%d", "%d", "%d", "%d", "%.17g", "%.17g"],
        delimiter=",",
        header="confounding,share,study,dose,cases,n,logrr,v",
        comments="",
    )


def meta_analyses(count: int, pool: ProcessPoolExecutor) -> None:
    """Print Table 10 and draw Figure 5."""
    settings = [(size, h) for size in SIZES for h in HETEROGENEITY]
    results = {}
    for confounding, share in (("mild", 0.25), ("strong", 0.02)):
        designs = [Design(confounding, share, *setting) for setting in settings]
        studies = simulate(designs, count, pool)
        print(
            f"\nTable 10. {confounding} confounding, {share:.0%} in reference"
        )
        print("Coverage, median estimated heterogeneity, and variance of the")
        print("pooled slope relative to the oracle")
        print(f"{'size':>6s}{'SD':>5s}{'number':>7s}  ", end="")
        print("  ".join(f"{method:>16s}" for method in METHODS))
        for design, (_, slopes, _) in studies.items():
            for number in NUMBERS:
                groups = slopes[: count // number * number]
                groups = groups.reshape(-1, number, len(METHODS), 2)
                pooled = [
                    meta_analyze(groups[:, :, i, 0], groups[:, :, i, 1])
                    for i in range(len(METHODS))
                ]
                row = [
                    (
                        coverage(slope, error),
                        np.median(heterogeneity),
                        slope.var() / pooled[0][0].var(),
                    )
                    for slope, error, heterogeneity in pooled
                ]
                results[design, number] = row
                print(f"{design.size:6d}{design.heterogeneity:5.2f}", end="")
                print(f"{number:7d}  ", end="")
                print(
                    "  ".join("{:5.1f} {:5.3f} {:4.2f}".format(*r) for r in row)
                )
    plot_meta_analyses(results)


def plot_meta_analyses(results: dict) -> None:
    """Coverage and heterogeneity against the number of studies (Figure 5)."""
    styles = {
        "Oracle": ("#b4b4b4", "o", 6),
        "Hamling": ("#257de0", "o", 2),
        "GL": ("#f47230", "^", 2),
        "Independent": ("#00b894", "s", 2),
    }
    figure, axes = plt.subplots(
        2,
        len(HETEROGENEITY),
        figsize=(9, 5),
        sharex=True,
        sharey="row",
        layout="constrained",
    )
    for column, heterogeneity in zip(axes.T, HETEROGENEITY):
        design = Design("strong", 0.02, 10_000, heterogeneity)
        for method, (color, marker, width) in styles.items():
            i = METHODS.index(method)
            for axis, measure in zip(column, (0, 1)):
                axis.plot(
                    NUMBERS,
                    [results[design, number][i][measure] for number in NUMBERS],
                    color=color,
                    marker=marker,
                    lw=width,
                    ms=6,
                    label=method,
                )
        column[0].axhline(95, color="#666666", ls="--", lw=1)
        column[1].axhline(heterogeneity, color="#666666", ls="--", lw=1)
        title = f"True SD of slopes: {heterogeneity:g}"
        column[0].set_title(title, fontsize=11)
        column[1].set_xlabel("Number of studies")
        column[1].set_xscale("log", base=2)
        column[1].set_xticks(NUMBERS, NUMBERS)
    axes[0, 0].set_ylabel("Coverage (%)")
    axes[1, 0].set_ylabel("Estimated SD of slopes")
    axes[1, 0].set_ylim(bottom=-0.004)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    figure.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=len(styles),
        frameon=False,
    )
    save(figure, "meta_analyses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--studies", type=int, default=40_000, help="studies in each setting"
    )
    parser.add_argument("--workers", type=int, help="default: all processors")
    arguments = parser.parse_args()
    with ProcessPoolExecutor(arguments.workers) as executor:
        single_studies(arguments.studies // 4, executor)
        meta_analyses(arguments.studies, executor)
