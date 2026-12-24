"""The original GL and Hamling algorithms, used only for comparison.

Unlike the package, these need starting values and can fail. They return plain
arrays, reference group first, because their counts can be negative.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize


def gl_newton(
    log_ratio: NDArray, cases: NDArray, subjects: NDArray, measure: str = "OR"
) -> NDArray:
    """GL by Newton's method without a line search, as in dosresmeta.

    Starts at the reported cases. Raises FloatingPointError if an iterate
    leaves the region where all counts are positive.
    """
    odds = measure == "OR"
    total = cases.sum()
    exposed = cases[1:].astype(float)
    for _ in range(100):
        fitted = np.append(total - exposed.sum(), exposed)
        denominator = subjects - fitted if odds else subjects
        if np.any(fitted <= 0) or np.any(denominator <= 0):
            raise FloatingPointError("Newton's method left the feasible region")
        log_rate = np.log(fitted / denominator)
        curvature = 1 / fitted + (1 / denominator if odds else 0)
        step = np.linalg.solve(
            np.diag(curvature[1:]) + curvature[0],
            log_ratio - (log_rate[1:] - log_rate[0]),
        )
        exposed = exposed + step
        if np.abs(step).max() < 1e-8:
            return np.append(total - exposed.sum(), exposed)
    raise FloatingPointError("Newton's method did not converge")


def hamling_two_variable(
    log_ratio: NDArray,
    variance: NDArray,
    p: float,
    z: float,
    start: NDArray,
    measure: str = "OR",
) -> tuple[NDArray, NDArray]:
    """Hamling by minimizing the squared errors in p and z over two counts.

    Returns the cases and the denominators (non-cases for odds ratios,
    subjects for relative risks).
    """
    ratio = np.exp(log_ratio)
    sign = 1 if measure == "OR" else -1

    def table(reference):
        a0, b0 = reference
        remaining = variance - 1 / a0 - sign / b0
        cases = (1 + sign * ratio * a0 / b0) / remaining
        denominator = (b0 / (ratio * a0) + sign) / remaining
        return np.append(a0, cases), np.append(b0, denominator)

    def error(reference):
        cases, denominator = table(reference)
        total = denominator.sum()
        return (denominator[0] / total / p - 1) ** 2 + (
            total / cases.sum() / z - 1
        ) ** 2

    return table(minimize(error, start).x)
