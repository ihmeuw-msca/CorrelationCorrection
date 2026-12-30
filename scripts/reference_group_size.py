"""Figure 5: accuracy of GL and Hamling by the size of the reference group.

The error is that of the standard error of the slope. In published data it is
relative to the published covariances, and in simulated studies to the oracle.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from plotting import save
from published_covariances import STYLES, error_ratios, reconstruct
from simulation import CONFOUNDING, METHODS, Design, simulate_study

STUDIES = 600
SMALLEST, LARGEST = 0.01, 0.6
SHOWN = ("GL", "Hamling")


def published() -> tuple[NDArray, NDArray, NDArray]:
    """Reference share, errors of GL and Hamling, and paper of each data set."""
    studies, matrices = reconstruct()
    columns = [list(STYLES).index(method) for method in SHOWN]
    ratios = [error_ratios(studies[key], matrices[key]) for key in studies]
    shares = [s.subjects[0] / s.subjects.sum() for s in studies.values()]
    papers = np.array([key.split("-")[0] for key in studies])
    return np.array(shares), errors(np.array(ratios)[:, columns]), papers


def errors(ratios: NDArray) -> NDArray:
    """Absolute errors in percent."""
    return 100 * np.abs(ratios - 1)


def simulate_errors(confounding: str, share: float, seed: int) -> NDArray:
    """Errors of GL and Hamling in one simulated study."""
    design = Design(confounding, share)
    _, slopes, _ = simulate_study(design, np.random.default_rng([seed, 5]))
    scale = np.sqrt(np.array(slopes)[:, 1])
    columns = [METHODS.index(method) for method in SHOWN]
    return errors(scale[columns] / scale[METHODS.index("Oracle")])


def print_errors(title: str, shares: NDArray, values: NDArray, papers=None):
    """Median errors by the share of subjects in the reference group."""
    print(f"\n{title}\n  reference   studies  GL     Hamling  Hamling closer")
    edges = (0, 0.03, 0.05, 0.1, 0.2, 0.4, 1)
    for low, high in pairwise(edges):
        use = (shares >= low) & (shares < high)
        gl, hamling = np.median(values[use], axis=0)
        closer = np.sum(values[use, 1] < values[use, 0])
        print(f"  {low:4.0%}-{high:4.0%} {use.sum():8d}", end="")
        print(f"{gl:7.1f}%{hamling:7.1f}% {closer:8d}", end="")
        print("" if papers is None else f"  {len(set(papers[use]))} papers")


def plot(panels: dict[str, tuple[NDArray, NDArray]]) -> None:
    figure, axes = plt.subplots(
        1, len(panels), figsize=(9, 3.1), sharey=True, layout="constrained"
    )
    for axis, (title, (shares, values)) in zip(axes, panels.items()):
        for method, error in zip(SHOWN, values.T):
            color, marker = STYLES[method]
            axis.scatter(
                100 * shares, error, s=18, color=color, marker=marker, lw=0,
                alpha=0.6, label=method,
            )  # fmt: skip
        axis.set_xscale("log")
        axis.set_xlim(0.9, 110)
        ticks = (1, 2, 5, 10, 20, 50, 100)
        axis.set_xticks(ticks, ticks)
        axis.minorticks_off()
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Subjects in the reference group (%)")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=-0.8)
    axes[0].set_ylabel("Absolute error of the\nstandard error of the slope (%)")
    axes[0].legend(frameon=False, loc="upper right", handletextpad=0.2)
    save(figure, "reference_group_size")


if __name__ == "__main__":
    shares, values, papers = published()
    print_errors("Published covariances", shares, values, papers)
    panels = {"Published data": (shares, values)}
    limits = np.log([SMALLEST, LARGEST])
    shares = np.exp(np.random.default_rng(1).uniform(*limits, STUDIES))
    with ProcessPoolExecutor() as pool:
        for confounding in CONFOUNDING:
            jobs = [confounding] * STUDIES, shares, range(STUDIES)
            values = np.array(
                list(pool.map(simulate_errors, *jobs, chunksize=25))
            )
            title = f"Simulated, {confounding} confounding"
            print_errors(title, shares, values)
            panels[title] = shares, values
    plot(panels)
