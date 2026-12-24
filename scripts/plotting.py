"""Figure helpers shared by the scripts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path(__file__).parent / "output"


def save(figure, name: str) -> None:
    """Save a figure as PDF in the output folder."""
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"{name}.pdf"
    # Without the date, reruns give identical files.
    figure.savefig(path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(figure)
    print(f"Saved {path}")


def plot_matrices(panels: dict, name: str, label: str = "Covariance") -> None:
    """Plot the entries below the diagonal of matrices on a shared scale."""
    values = np.concatenate(
        [matrix[np.tril_indices_from(matrix, -1)] for matrix in panels.values()]
    )
    # Start the scale at zero so that similar values get similar colors.
    top = values.max()
    exponent = int(np.floor(np.log10(top)))
    decimals = max(0, 2 - exponent)
    figure, axes = plt.subplots(
        1,
        len(panels),
        figsize=(4 * len(panels), 3.6),
        squeeze=False,
        layout="constrained",
    )
    for axis, (title, matrix) in zip(axes[0], panels.items()):
        # The first row and last column are empty below the diagonal.
        shown = np.ma.masked_where(
            np.triu(np.ones_like(matrix, dtype=bool)), matrix
        )[1:, :-1]
        image = axis.pcolormesh(
            shown, cmap="Blues", vmin=0, vmax=top, edgecolors="white", lw=2
        )
        for (row, column), value in np.ndenumerate(shown):
            if row >= column:
                axis.text(
                    column + 0.5,
                    row + 0.5,
                    f"{value:.{decimals}f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.6 * top else "#191919",
                )
        ticks = np.arange(len(shown)) + 0.5
        axis.set_xticks(ticks, [f"Level {i + 1}" for i in range(len(shown))])
        axis.set_yticks(ticks, [f"Level {i + 2}" for i in range(len(shown))])
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set_title(title)
        axis.invert_yaxis()
        axis.set_aspect("equal")
    figure.colorbar(image, ax=axes[0], label=label, shrink=0.8)
    save(figure, name)
