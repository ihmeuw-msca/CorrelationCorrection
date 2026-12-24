"""Hamling pseudo-counts."""

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, minimize_scalar

from correlation_correction._validation import as_vector, check_measure
from correlation_correction.counts import (
    Measure,
    NoSolutionError,
    PseudoCounts,
)

GRID_SIZE = 200


def fit_hamling(
    log_ratio: ArrayLike,
    variance: ArrayLike,
    p: float,
    z: float,
    measure: Measure = "OR",
) -> PseudoCounts:
    """Find the counts that match the log ratios, variances, p and z.

    No starting value is needed, and the counts are always positive. Odds
    ratios always have a solution. Relative risks can have none, one or several.

    Parameters
    ----------
    log_ratio
        Adjusted log odds ratios or log relative risks, without the reference
        group.
    variance
        Reported variances (not standard errors) of the log ratios.
    p
        For odds ratios, the share of all non-cases that is in the reference
        group. For relative risks, the same share of all subjects.
    z
        For odds ratios, the ratio of all non-cases to all cases. For relative
        risks, the ratio of all subjects to all cases.
    measure
        "OR" for odds ratios or "RR" for relative risks.

    Raises
    ------
    NoSolutionError
        If no valid table matches the inputs (relative risks only).

    Warns
    -----
    UserWarning
        If several tables match the inputs. The one with the lowest risk in
        the reference group is returned. Use :func:`hamling_solutions` to get
        all of them.
    """
    solutions = hamling_solutions(log_ratio, variance, p, z, measure)
    if not solutions:
        raise NoSolutionError(
            "No valid table matches these relative risks, variances, p and z."
        )
    if len(solutions) > 1:
        listing = "\n".join(
            f"  {i}. {fit.cases[0]:.4g} cases, {fit.denominator[0]:.4g} "
            f"{'non-cases' if measure == 'OR' else 'subjects'}"
            for i, fit in enumerate(solutions, start=1)
        )
        warnings.warn(
            f"{len(solutions)} tables match the inputs. Returning the first, "
            "which has the lowest reference risk. Compare the reference "
            f"groups with the study, and use hamling_solutions to choose "
            f"another:\n{listing}",
            stacklevel=2,
        )
    return solutions[0]


def hamling_solutions(
    log_ratio: ArrayLike,
    variance: ArrayLike,
    p: float,
    z: float,
    measure: Measure = "OR",
) -> list[PseudoCounts]:
    r"""Find all Hamling solutions, ordered by the risk in the reference group.

    The problem reduces to one equation, :math:`\rho(c) = 1 / z`, for the odds
    (or risk) :math:`c` in the reference group, where :math:`\rho(c)` is the
    overall odds (or risk). All solutions lie in a known interval, which is
    scanned on a grid before each root is refined.

    See :func:`fit_hamling` for the parameters. The list is empty if there is
    no solution.
    """
    check_measure(measure)
    log_ratio = as_vector(log_ratio, "log_ratio")
    variance = as_vector(
        variance, "variance", size=log_ratio.size, positive=True
    )
    if not 0 < p < 1:
        raise ValueError(f"p must be between 0 and 1, got {p}.")
    if not 0 < z < np.inf:
        raise ValueError(f"z must be positive and finite, got {z}.")
    if measure == "RR" and z <= 1:
        raise ValueError(
            f"For relative risks z is subjects per case, so it must exceed 1, "
            f"got {z}."
        )
    ratio = np.exp(log_ratio)
    sign = 1 if measure == "OR" else -1

    def gap(log_c: ArrayLike) -> NDArray:
        c = np.atleast_1d(np.exp(log_c))
        _, weights = _solve_reference(c, ratio, variance, p, sign)
        average_ratio = p + (1 - p) * (weights * ratio).sum(axis=1)
        return np.log(z * c * average_ratio)

    # The overall odds or risk is c times a weighted average of 1 and ratio.
    lower = 1 / (z * (p + (1 - p) * ratio.max())) * (1 - 1e-9)
    upper = 1 / (z * (p + (1 - p) * ratio.min())) * (1 + 1e-9)
    if measure == "RR":
        # Risks must stay below one in every group.
        upper = min(upper, min(1, 1 / ratio.max()) * (1 - 1e-12))
        if lower >= upper:
            return []

    grid = np.linspace(np.log(lower), np.log(upper), GRID_SIZE)
    if measure == "RR":
        # The overall risk can change quickly where a risk approaches one.
        near_upper = np.log(upper) + np.log1p(
            -np.geomspace(1e-9, 0.5, GRID_SIZE)
        )
        grid = np.union1d(grid, near_upper[near_upper > grid[0]])

    return [
        _counts(np.exp(log_c), ratio, variance, p, sign, measure)
        for log_c in _find_roots(gap, grid)
    ]


def _solve_reference(
    c: NDArray, ratio: NDArray, variance: NDArray, p: float, sign: int
) -> tuple[NDArray, NDArray]:
    r"""Match the variances and p for each reference odds or risk c.

    The variance :math:`w` of the reference group solves

    .. math::
        \sum_i k_i \frac{w}{V_i - w} = \frac{1 - p}{p} (1 \pm c),
        \quad k_i = 1 / R_i \pm c, \quad 0 < w < V_{\min}.

    With :math:`w = V_{\min} t / (1 + t)` the left side is increasing and
    concave in :math:`t`, so Newton's method started at zero cannot overshoot.

    Returns
    -------
    tuple[NDArray, NDArray]
        The values of t, and the share of each group in the non-reference
        denominator total (one row for each c).
    """
    smallest = variance.min()
    excess = variance - smallest
    k = 1 / ratio + sign * c[:, None]
    target = (1 - p) / p * (1 + sign * c)
    t = np.zeros_like(c)
    for _ in range(500):
        scaled = variance + excess * t[:, None]
        terms = k * smallest / scaled
        residual = target - t * terms.sum(axis=1)
        step = residual / (terms * variance / scaled).sum(axis=1)
        t = t + step
        # The residual test matters where the left side is almost flat in t.
        if np.all(
            (np.abs(step) <= 1e-14 * t) | (np.abs(residual) <= 2e-15 * target)
        ):
            break
    else:
        raise RuntimeError("The reference group variance did not converge.")
    weights = k / (variance + excess * t[:, None])
    return t, weights / weights.sum(axis=1, keepdims=True)


def _counts(
    c: float,
    ratio: NDArray,
    variance: NDArray,
    p: float,
    sign: int,
    measure: Measure,
) -> PseudoCounts:
    """Build the table for a given reference odds or risk c."""
    t = _solve_reference(np.array([c]), ratio, variance, p, sign)[0][0]
    smallest = variance.min()
    group_variance = np.append(
        smallest * t / (1 + t),
        (variance + (variance - smallest) * t) / (1 + t),
    )
    # Odds or risks in all groups, reference group first.
    rate = c * np.append(1.0, ratio)
    cases = (1 + sign * rate) / group_variance
    denominator = cases / rate
    noncases = denominator if measure == "OR" else denominator * (1 - rate)
    return PseudoCounts(cases, noncases, measure)


def _find_roots(function, grid: NDArray) -> list[float]:
    """Find the roots of a function that is vectorized over the grid."""

    def scalar(x: float) -> float:
        return function(x)[0]

    values = function(grid)
    positive = values >= 0
    brackets = [
        (grid[i], grid[i + 1])
        for i in np.flatnonzero(positive[1:] != positive[:-1])
    ]
    # Two roots can hide between grid points where the function turns back
    # just before reaching zero.
    size = np.abs(values)
    turns = (size[1:-1] <= size[:-2]) & (size[1:-1] <= size[2:])
    same_sign = (positive[1:-1] == positive[:-2]) & (
        positive[1:-1] == positive[2:]
    )
    for i in np.flatnonzero(turns & same_sign) + 1:
        side = 1 if positive[i] else -1
        turn = minimize_scalar(
            lambda x, side=side: side * scalar(x),
            bounds=(grid[i - 1], grid[i + 1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        if turn.fun < 0:
            brackets += [(grid[i - 1], turn.x), (turn.x, grid[i + 1])]
    return sorted(brentq(scalar, a, b, xtol=1e-14) for a, b in brackets)
