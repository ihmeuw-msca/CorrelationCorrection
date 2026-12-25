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


def plot_matrices(panels: dict, name: str) -> None:
    """Plot correlation matrices side by side, on a common scale from 0 to 1.

    Values above one, which no correlation can take, are shown in red.
    """
    figure, axes = plt.subplots(
        1,
        len(panels),
        figsize=(3.4 * len(panels), 3.2),
        squeeze=False,
        layout="constrained",
    )
    colors = plt.get_cmap("Blues").with_extremes(over="#ec4647", bad="#efefef")
    for axis, (title, matrix) in zip(axes[0], panels.items()):
        size = len(matrix)
        shown = np.ma.masked_where(np.eye(size, dtype=bool), matrix)
        image = axis.pcolormesh(
            shown, cmap=colors, vmin=0, vmax=1, edgecolors="white", lw=2
        )
        for (row, column), value in np.ndenumerate(matrix):
            if row != column:
                axis.text(
                    column + 0.5,
                    row + 0.5,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.6 else "#191919",
                )
        ticks = np.arange(size) + 0.5
        axis.set_xticks(ticks, range(1, size + 1))
        axis.set_yticks(ticks, range(1, size + 1))
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Exposed group")
        axis.invert_yaxis()
        axis.set_aspect("equal")
    axes[0][0].set_ylabel("Exposed group")
    figure.colorbar(image, ax=axes[0], label="Correlation", shrink=0.8)
    save(figure, name)
