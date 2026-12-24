"""Table of cases and non-cases, and the correlations it implies."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from correlation_correction._validation import as_vector, check_measure

Measure = Literal["OR", "RR"]


class NoSolutionError(ValueError):
    """No table of positive counts is consistent with the inputs."""


@dataclass(frozen=True, eq=False)
class PseudoCounts:
    """Cases and non-cases in each exposure group, reference group first.

    Returned by the fitting functions. It can also be created directly from
    reported (crude) counts.

    Parameters
    ----------
    cases
        Number of cases in each group.
    noncases
        Number of non-cases in each group.
    measure
        "OR" for odds ratios or "RR" for relative risks.
    """

    cases: NDArray
    noncases: NDArray
    measure: Measure

    def __post_init__(self) -> None:
        check_measure(self.measure)
        cases = as_vector(self.cases, "cases", positive=True)
        noncases = as_vector(
            self.noncases, "noncases", size=cases.size, positive=True
        )
        if cases.size < 2:
            raise ValueError("At least one non-reference group is required.")
        object.__setattr__(self, "cases", cases)
        object.__setattr__(self, "noncases", noncases)

    @property
    def subjects(self) -> NDArray:
        """Number of subjects in each group."""
        return self.cases + self.noncases

    @property
    def denominator(self) -> NDArray:
        """Non-cases for odds ratios, subjects for relative risks."""
        return self.noncases if self.measure == "OR" else self.subjects

    @property
    def p(self) -> float:
        """Share of the denominator total that is in the reference group."""
        return float(self.denominator[0] / self.denominator.sum())

    @property
    def z(self) -> float:
        """Ratio of the denominator total to the total number of cases."""
        return float(self.denominator.sum() / self.cases.sum())

    @property
    def log_ratio(self) -> NDArray:
        """Log odds ratios or log relative risks against the reference."""
        log_rate = np.log(self.cases) - np.log(self.denominator)
        return log_rate[1:] - log_rate[0]

    @property
    def group_variance(self) -> NDArray:
        """Contribution of each group to the variance of a log ratio."""
        if self.measure == "OR":
            return 1 / self.cases + 1 / self.noncases
        # Same as 1 / cases - 1 / subjects, without the cancellation.
        return self.noncases / (self.cases * self.subjects)

    @property
    def variance(self) -> NDArray:
        """Variances of the log ratios implied by the counts."""
        return self.group_variance[0] + self.group_variance[1:]

    def correlation(self) -> NDArray:
        """Correlation matrix of the log ratios.

        Log ratios are correlated because they share the reference group.
        """
        scale = np.sqrt(self.variance)
        correlation = self.group_variance[0] / np.outer(scale, scale)
        np.fill_diagonal(correlation, 1.0)
        return correlation

    def covariance(self, variance: ArrayLike) -> NDArray:
        """Covariance matrix with the reported variances on the diagonal.

        Parameters
        ----------
        variance
            Reported variances (not standard errors) of the log ratios,
            without the reference group.
        """
        variance = as_vector(
            variance, "variance", size=self.cases.size - 1, positive=True
        )
        scale = np.sqrt(variance)
        covariance = self.correlation() * np.outer(scale, scale)
        np.fill_diagonal(covariance, variance)
        return covariance
