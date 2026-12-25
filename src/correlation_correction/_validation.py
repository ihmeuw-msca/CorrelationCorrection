"""Input checks shared by the public functions."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

MEASURES = ("OR", "RR")


def check_measure(measure: str) -> None:
    """Raise if the measure is not "OR" or "RR"."""
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {MEASURES}, got {measure!r}.")


def as_vector(
    values: ArrayLike,
    name: str,
    size: int | None = None,
    positive: bool = False,
) -> NDArray:
    """Return a new finite, non-empty float vector, or raise a clear error."""
    vector = np.array(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")
    if size is not None and vector.size != size:
        raise ValueError(
            f"{name} must have length {size}, got {vector.size}. Check whether "
            "the reference group should be included."
        )
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite numbers.")
    if positive and np.any(vector <= 0):
        raise ValueError(f"{name} must contain only positive numbers.")
    return vector
