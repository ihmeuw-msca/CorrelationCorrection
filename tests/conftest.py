import numpy as np
import pytest

from correlation_correction import PseudoCounts


def random_table(rng, measure, max_groups=8):
    """Draw a table whose group sizes and risks vary widely."""
    size = rng.integers(2, max_groups + 1)
    subjects = 10 ** rng.uniform(1, 5, size)
    risk = rng.uniform(0.001, 0.99, size) ** rng.choice([1, 2])
    return PseudoCounts(subjects * risk, subjects * (1 - risk), measure)


@pytest.fixture
def odds_ratio_study():
    """Case-control study of alcohol and breast cancer (cc_ex)."""
    return {
        "exposure": np.array([2.0, 6.0, 11.0]),
        "log_ratio": np.log([0.80, 1.16, 1.57]),
        "variance": np.array([0.0542, 0.0563, 0.0563]),
        "cases": np.array([165.0, 74.0, 90.0, 122.0]),
        "subjects": np.array([337.0, 167.0, 186.0, 212.0]),
    }


@pytest.fixture
def relative_risk_study():
    """Alcohol and colorectal cancer, study atm (alcohol_crc)."""
    return {
        "log_ratio": np.array(
            [-0.41673, -0.39555, -0.48842, -0.27903, 0.20232]
        ),
        "subjects": np.array(
            [22185.73, 43030.54, 53088.96, 45348.09, 19790.79, 19919.85]
        ),
        "total_cases": 184.0,
    }
