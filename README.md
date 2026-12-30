[![build](https://img.shields.io/github/actions/workflow/status/ihmeuw-msca/CorrelationCorrection/build.yml?branch=main)](https://github.com/ihmeuw-msca/CorrelationCorrection/actions)
[![license](https://img.shields.io/badge/license-BSD--2--Clause-blue)](LICENSE)

# Correlation Correction

In a dose-response study, the log odds ratios (ORs) or log relative risks (RRs) of the exposed groups are correlated, because they share a reference group. Studies rarely report these correlations. This package reconstructs them from published summary data, with reliable versions of two standard methods:

| Method | Needs | Solution |
|---|---|---|
| Greenland and Longnecker (`fit_gl`) | subjects per group, total cases | ORs: always one. RRs: at most one |
| Hamling et al. (`fit_hamling`) | variances, `p`, `z` | ORs: always at least one. RRs: none, one or several |

Neither method needs starting values, and the counts are always positive. If no valid table exists, the functions raise an error. If several exist, `fit_hamling` warns and lists the reference group of each, to compare with the study, and `hamling_solutions` returns all of them.

For incidence rate ratios, use `"RR"` with person-time in place of subjects. The variance of a log rate ratio does not depend on person-time, so give it in very small units, for example by multiplying by `1e8`. A hazard ratio is a ratio of rates too. If a paper gives only the numbers of subjects, use these in place of person-time. For rates, both methods always have exactly one solution.

## Installation

```
pip install git+https://github.com/ihmeuw-msca/CorrelationCorrection
```

This requires Python 3.10 or later, `numpy` and `scipy`.

## Example

```python
import numpy as np
from correlation_correction import PseudoCounts, fit_gl, fit_hamling, gls_slope

# Alcohol and breast cancer. The reference group comes first.
exposure = np.array([0, 2, 6, 11])
cases = np.array([165, 74, 90, 122])
subjects = np.array([337, 167, 186, 212])
# Adjusted estimates, without the reference group.
log_ratio = np.log([0.80, 1.16, 1.57])
variance = np.array([0.0542, 0.0563, 0.0563])

gl = fit_gl(log_ratio, subjects, cases.sum(), measure="OR")
print(gl.cases)  # [160.5063  70.3304  95.4857 124.6776]
print(gl.correlation())

# p: share of the non-cases that is in the reference group.
# z: non-cases per case. (For RRs, use subjects instead of non-cases.)
crude = PseudoCounts(cases, subjects - cases, "OR")
hamling = fit_hamling(log_ratio, variance, crude.p, crude.z, measure="OR")

slope, slope_variance = gls_slope(
    exposure[1:] - exposure[0], log_ratio, gl.covariance(variance)
)
print(slope, slope_variance)  # 0.0454 0.000427
```

## Use from R

The R functions in [`r/correlation_correction.R`](r/correlation_correction.R) call the Python package through [reticulate](https://rstudio.github.io/reticulate/). In R, from a copy of this repository:

```r
install.packages("reticulate")
reticulate::py_require(
  "correlation-correction @ git+https://github.com/ihmeuw-msca/CorrelationCorrection"
)
source("r/correlation_correction.R")

fit <- fit_gl(log(c(0.80, 1.16, 1.57)), c(337, 167, 186, 212), 451)
covariance_matrix(fit, c(0.0542, 0.0563, 0.0563))
```

`py_require` needs reticulate 1.41 or later. To use a Python environment that already has the package, set `RETICULATE_PYTHON` to its Python instead.

[`r/example.R`](r/example.R) is a complete example, including how to pass the covariance matrix to `dosresmeta`.

## Published data sets

The paper uses 1118 published data sets: 181 from the package `dosresmeta`, and 937 from 269 open-access papers, which are in the folder [`data`](data) with their sources. For 196 of the 937, the covariances are known, because the paper also gives the reference group a confidence interval. The other 741 come from a search for small reference groups and common outcomes, where numerical failures are most likely.

## Results in the paper

```
pip install -e ".[paper]"
Rscript r/published_studies.R              # Tables 2-4 and 10
python scripts/correlation_figures.py      # Figures 1-2
python scripts/published_covariances.py    # Figure 3
python scripts/relative_risk_solutions.py  # Figure 4, Table 5
python scripts/reference_group_size.py     # Figure 5
python scripts/simulation.py               # Tables 6 and 9, Figure 6
Rscript r/simulated_studies.R              # Table 6, last rows
Rscript r/noisy_inputs.R                   # Table 7
```

The R scripts need the packages `reticulate` and `dosresmeta`. Run the scripts in this order, because some use the output of others. Tables are printed, and figures are saved in `scripts/output`. The simulation uses all processors and takes about three minutes on eight cores; add `--studies 4000` for a quick, less precise version. The other scripts take about two minutes together.

## Development

```
pip install -e ".[dev]"
pre-commit install
pytest
```

## References

- Greenland S, Longnecker MP. Methods for trend estimation from summarized dose-response data, with applications to meta-analysis. *American Journal of Epidemiology*. 1992;135(11):1301-1309.
- Hamling J, Lee P, Weitkunat R, Ambühl M. Facilitating meta-analyses by deriving relative effect and precision estimates for alternative comparisons from a set of estimates presented by exposure level or disease category. *Statistics in Medicine*. 2008;27(7):954-970.
