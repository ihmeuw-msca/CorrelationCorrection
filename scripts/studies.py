"""Published studies used in the paper, reference group first.

The data are from the R package dosresmeta: ``cc_ex`` (odds ratios),
``alcohol_crc`` with id "atm" (relative risks), and the first study of
``alcohol_cvd`` (treated as odds ratios).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from correlation_correction import PseudoCounts


@dataclass(frozen=True)
class Study:
    exposure: NDArray
    cases: NDArray
    subjects: NDArray
    log_ratio: NDArray  # without the reference group
    variance: NDArray  # without the reference group
    measure: str

    @property
    def crude(self) -> PseudoCounts:
        """The reported counts, which also give p and z."""
        return PseudoCounts(
            self.cases, self.subjects - self.cases, self.measure
        )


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
    subjects=np.array(
        [22185.73, 43030.54, 53088.96, 45348.09, 19790.79, 19919.85]
    ),
    log_ratio=np.array([-0.41673, -0.39555, -0.48842, -0.27903, 0.20232]),
    variance=np.square([0.2510976, 0.2456013, 0.2633819, 0.3208115, 0.2861643]),
    measure="RR",
)

ALCOHOL_CARDIOVASCULAR = Study(
    exposure=np.array([0, 9.06, 27, 45, 64.8]),
    cases=np.array([126.0, 61, 69, 22, 19]),
    subjects=np.array([414.0, 261, 228, 44, 34]),
    log_ratio=np.array([-0.2231435, -0.0001, 0.5306283, 0.8754687]),
    variance=np.square([0.2233380, 0.2337519, 0.3765137, 0.4440046]),
    measure="OR",
)
