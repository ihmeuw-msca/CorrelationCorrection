"""Published studies used in the paper, reference group first."""

import csv
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

from correlation_correction import PseudoCounts

DATA = Path(__file__).parents[1] / "data"
# For incidence rates, person-time takes the place of subjects. The variance of
# a log rate ratio does not depend on it, so we use very small units.
PERSON_TIME_UNIT = 1e8


@dataclass(frozen=True)
class Study:
    exposure: NDArray
    cases: NDArray
    subjects: NDArray
    log_ratio: NDArray  # without the reference group
    variance: NDArray  # without the reference group
    measure: str
    rate: bool = False  # whether subjects are person-time
    # For studies that give the reference group an interval of its own: the
    # covariance of the log ratios, and the length of that interval on the log
    # scale.
    covariance: float | None = None
    reference_interval: float | None = None

    @property
    def crude(self) -> PseudoCounts:
        """The reported counts, which also give p and z."""
        return PseudoCounts(
            self.cases, self.subjects - self.cases, self.measure
        )

    def as_rates(self) -> "Study":
        """The study as rate ratios, with subjects in place of person-time.

        This is the better model for hazard ratios, which compare rates.
        """
        return replace(
            self, subjects=self.subjects * PERSON_TIME_UNIT, rate=True
        )


def read_studies(name: str = "published_covariances") -> dict[str, Study]:
    """Read the data sets in a file of the folder data, by their id.

    In ``targeted_search`` the reference group has no interval, so the
    covariance is not known.
    """
    path = DATA / f"{name}.csv"
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return {
        key: _as_study(list(group))
        for key, group in groupby(rows, key=lambda row: row["id"])
    }


def _as_study(rows: list[dict[str, str]]) -> Study:
    def column(name: str) -> NDArray:
        return np.array([float(row[name] or "nan") for row in rows])

    # If the reference group has an interval, every interval describes one group,
    # and the variance of a log ratio is the sum of two variances.
    length = np.log(column("upper") / column("lower"))
    quantile = NormalDist().inv_cdf(0.5 + column("level")[0] / 200)
    variance = (length / (2 * quantile)) ** 2
    known = bool(rows[0]["lower"])
    rate = rows[0]["type"] == "ir"
    return Study(
        exposure=column("position"),
        cases=column("cases"),
        subjects=column("n") * (PERSON_TIME_UNIT if rate else 1),
        log_ratio=np.log(column("estimate")[1:]),
        variance=variance[1:] + (variance[0] if known else 0),
        measure="OR" if rows[0]["type"] == "cc" else "RR",
        rate=rate,
        covariance=variance[0] if known else None,
        reference_interval=length[0] if known else None,
    )


# The two standard examples, from the R package dosresmeta: ``cc_ex`` (odds
# ratios) and ``alcohol_crc`` with id "atm" (incidence rate ratios).
ALCOHOL_BREAST_CANCER = Study(
    exposure=np.array([0.0, 2, 6, 11]),
    cases=np.array([165.0, 74, 90, 122]),
    subjects=np.array([337.0, 167, 186, 212]),
    log_ratio=np.log([0.80, 1.16, 1.57]),
    variance=np.array([0.0542, 0.0563, 0.0563]),
    measure="OR",
)

ALCOHOL_COLORECTAL_CANCER = Study(
    exposure=np.array([0, 1.8286, 9.1992, 22.8571, 35.6667, 58.4257]),
    cases=np.array([28.0, 38, 43, 32, 16, 27]),
    subjects=PERSON_TIME_UNIT
    * np.array([22185.73, 43030.54, 53088.96, 45348.09, 19790.79, 19919.85]),
    log_ratio=np.array([-0.41673, -0.39555, -0.48842, -0.27903, 0.20232]),
    variance=np.square([0.2510976, 0.2456013, 0.2633819, 0.3208115, 0.2861643]),
    measure="RR",
    rate=True,
)
