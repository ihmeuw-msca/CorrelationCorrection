# Published data sets with known covariances

These 196 data sets come from the tables of 40 open-access papers that also give the reference group a confidence interval. This shows the covariances of the estimates, which papers rarely report. A *data set* is one set of estimates that share a reference group, so a paper can have several.

| File | Contents |
|---|---|
| `published_covariances.csv` | The data sets |
| `papers.csv` | PubMed Central id, first author, year, title, journal and DOI of each paper |

The functions `read_studies` in `scripts/studies.py` and `r/studies.R` read the first file.

## Columns

Each row is one exposure group. The reference group comes first.

| Column | Meaning |
|---|---|
| `id` | The data set: PubMed Central id of the paper, and a number |
| `pmcid` | PubMed Central id |
| `exposure`, `outcome`, `subset` | What is studied, and in whom |
| `table` | Table of the paper that has the estimates |
| `type` | `cc`: odds ratios. `ir`: rate or hazard ratios with person-years. `ci`: risk or hazard ratios with numbers of people |
| `level` | Level of the confidence intervals in percent |
| `position` | Place of the group in the table, counted from the reference group |
| `cases` | Number of cases |
| `n` | `cc`: cases and controls. `ir`: person-years. `ci`: people |
| `estimate`, `lower`, `upper` | Ratio to the reference group, and the confidence interval of the group |

Each interval describes one group instead of a comparison of two. If the log-scale variances of the groups are `v[0]` for the reference group and `v[1], v[2], ...` for the others, log ratio `i` has variance `v[i] + v[0]`, and any two log ratios have covariance `v[0]` (Easton et al. 1991, Plummer 2004).

## Selection

We searched the open-access papers in Europe PMC for terms like "floating absolute risk", "group-specific confidence intervals" and "quasi-variances". Of the 490 papers found, 109 have a table with an interval for the reference group. We used all data sets for which the paper also prints the number of cases and the size of every group. We also looked through the open-access papers behind the Burden of Proof analyses, which added one paper, PMC4896382. Several papers come from the same cohort: 15 from the China Kadoorie Biobank, 5 from the Million Women Study, and 4 from a cohort of people with diabetes in Hong Kong.

All numbers were compared with the tables in the papers.

## Misprints

These numbers are misprinted in the paper. The file has the corrected value.

| Paper | Printed | Corrected | Reason |
|---|---|---|---|
| PMC8044222 | 496 cases | 6496 | Total of the groups |
| PMC3405513 | 2.87 (1.71 to 3.04) | 2.71 to 3.04 | Middle of the interval |
| PMC4896382 | 0.82 | 0.92 | Middle of the interval |
| PMC3502092 | 0.1 (0.7 to 1.9) | 1.1 | Middle of the interval |

## Numbers given indirectly

| Paper | Numbers |
|---|---|
| PMC8855545 (people with risk factors) | Person-years are cases divided by the printed rate |
| PMC4896382, PMC5342319, PMC6363974 | Group sizes are in another table |
| PMC6349919 | Group sizes are in the header of the table |
| PMC5887081 | Rural is total minus urban |
| PMC6753229 | Group size is negative plus positive |
| PMC7980059 | Group size is men plus women |

## References

- Easton DF, Peto J, Babiker AG. Floating absolute risk: an alternative to relative risk in survival and case-control analysis avoiding an arbitrary reference group. *Statistics in Medicine*. 1991;10(7):1025-1035.
- Plummer M. Improved estimates of floating absolute risk. *Statistics in Medicine*. 2004;23(1):93-104.
