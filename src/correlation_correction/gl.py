"""Greenland and Longnecker (GL) pseudo-counts."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq
from scipy.special import expit, logit

from correlation_correction._validation import as_vector, check_measure
from correlation_correction.counts import (
    Measure,
    NoSolutionError,
    PseudoCounts,
)


def fit_gl(
    log_ratio: ArrayLike,
    subjects: ArrayLike,
    total_cases: float,
    measure: Measure = "OR",
) -> PseudoCounts:
    r"""Find the counts that match the log ratios and the reported totals.

    The solution is unique and needs no starting value. For relative risks it
    is a formula. For odds ratios it is one bracketed root search for the log
    odds :math:`\alpha` in the reference group,

    .. math:: \sum_i N_i \, \mathrm{expit}(\alpha + L_i) = M, \quad L_0 = 0.

    It is also the minimizer of the convex GL objective.

    Parameters
    ----------
    log_ratio
        Adjusted log odds ratios or log relative risks, without the reference
        group.
    subjects
        Number of subjects in each group, reference group first.
    total_cases
        Total number of cases over all groups.
    measure
        "OR" for odds ratios or "RR" for relative risks.

    Raises
    ------
    NoSolutionError
        If a relative risk solution has at least as many cases as subjects in
        some group. No valid table matches the inputs in that situation.
    """
    check_measure(measure)
    log_ratio = as_vector(log_ratio, "log_ratio")
    subjects = as_vector(
        subjects, "subjects", size=log_ratio.size + 1, positive=True
    )
    if not 0 < total_cases < subjects.sum():
        raise ValueError(
            "total_cases must be positive and below the number of subjects."
        )
    log_ratio = np.append(0.0, log_ratio)

    if measure == "RR":
        # Shifting by the maximum avoids overflow and cancels in the ratio.
        weights = subjects * np.exp(log_ratio - log_ratio.max())
        cases = total_cases * weights / weights.sum()
        if np.any(cases >= subjects):
            raise NoSolutionError(
                "No valid table matches these relative risks and totals: some "
                "group would have at least as many cases as subjects."
            )
        return PseudoCounts(cases, subjects - cases, measure)

    # The overall log odds bound the solution once shifted by the log ratios.
    center = logit(total_cases / subjects.sum())
    alpha = brentq(
        lambda alpha: subjects @ expit(alpha + log_ratio) - total_cases,
        center - log_ratio.max() - 1e-6,
        center - log_ratio.min() + 1e-6,
        xtol=1e-14,
    )
    return PseudoCounts(
        subjects * expit(alpha + log_ratio),
        subjects * expit(-alpha - log_ratio),
        measure,
    )
