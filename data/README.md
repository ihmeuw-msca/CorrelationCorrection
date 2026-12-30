# Published data sets

The folder has 937 published data sets from 269 open-access papers. The paper uses them together with the 181 data sets in the package `dosresmeta`. They come from two searches: one for data with known covariances, and one for small reference groups and common outcomes, where numerical failures are most likely.

## Data sets with known covariances

These 196 data sets come from the tables of 40 open-access papers that also give the reference group a confidence interval. This shows the covariances of the estimates, which papers rarely report. A *data set* is one set of estimates that share a reference group, so a paper can have several.

| File | Contents |
|---|---|
| `published_covariances.csv` | The data sets |
| `papers.csv` | PubMed Central id, first author, year, title, journal and DOI of each paper |

The functions `read_studies` in `scripts/studies.py` and `r/studies.R` read the first file.

### Columns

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

### Selection

We searched the open-access papers in Europe PMC for terms like "floating absolute risk", "group-specific confidence intervals" and "quasi-variances". Of the 490 papers found, 109 have a table with an interval for the reference group. We used all data sets for which the paper also prints the number of cases and the size of every group. One more paper, PMC4896382, was found outside this search. Several papers come from the same cohort: 15 from the China Kadoorie Biobank, 5 from the Million Women Study, and 4 from a cohort of people with diabetes in Hong Kong.

All numbers were compared with the tables in the papers.

### Misprints

These numbers are misprinted in the paper. The file has the corrected value.

| Paper | Printed | Corrected | Reason |
|---|---|---|---|
| PMC8044222 | 496 cases | 6496 | Total of the groups |
| PMC3405513 | 2.87 (1.71 to 3.04) | 2.71 to 3.04 | Middle of the interval |
| PMC4896382 | 0.82 | 0.92 | Middle of the interval |
| PMC3502092 | 0.1 (0.7 to 1.9) | 1.1 | Middle of the interval |

### Numbers given indirectly

| Paper | Numbers |
|---|---|
| PMC8855545 (people with risk factors) | Person-years are cases divided by the printed rate |
| PMC4896382, PMC5342319, PMC6363974 | Group sizes are in another table |
| PMC6349919 | Group sizes are in the header of the table |
| PMC5887081 | Rural is total minus urban |
| PMC6753229 | Group size is negative plus positive |
| PMC7980059 | Group size is men plus women |

## Targeted search

The original Hamling algorithm fails most easily when the reference group is small or the outcome is common. We searched for such data. The result is 741 data sets from 229 open-access papers, none of which is in the first collection.

| File | Contents |
|---|---|
| `targeted_search.csv` | The data sets |
| `targeted_search_papers.csv` | The papers, with the same columns as `papers.csv` |

The columns are the same as above, without `exposure`, `outcome` and `subset`. The column `group` has the name of the group in the table. The reference group has no interval, so the covariances are not known.

### How the search was done

**Papers.** On 29 December 2026 we searched Europe PMC for open-access papers in English with one of 40 terms in the title or abstract, and took at most 1000 papers for each term. This gave 7566 papers, whose full text we downloaded from PubMed Central.

- 35 terms for exposures whose reference group is often small, in abstracts that also have a ratio and a confidence interval: healthy lifestyle score(s), healthy lifestyle index, healthy lifestyle factors, combined lifestyle factors, low-risk lifestyle factors, lifestyle risk factors score, number of healthy lifestyle, Life's Simple 7, Life's Essential 8, ideal cardiovascular health (metrics), optimal risk factor, number of risk factors, risk factor burden, lifetime abstainers, never drinkers, nulliparous women, parity and, lactation duration, duration of breastfeeding, breastfeeding duration, visit-to-visit variability, deciles of, number of chronic conditions, number of comorbidities, (combined) healthy behaviours or behaviors, steps per day, nut consumption, fish consumption, coffee consumption, alcohol consumption.
- 5 terms for risk and prevalence ratios: prevalence ratio(s), modified Poisson, robust Poisson, log-binomial.

**Data sets.** A program read all tables and collected ratios with confidence intervals that share a reference group, with at least two other groups, and with the number of cases and the size of every group in the same table. If a paper has several models for the same groups, we used the last one that is not crude. We kept a data set if

- the reference group has less than 10% of the subjects or person-time, or
- the outcome occurs in at least 30% of some group (type `ci` only).

**Checks.** These do not use GL or Hamling.

- Every reported variance is between 0.8 and 3 times the variance from the counts, and every log ratio is within 1 of the crude one. This removes most misread tables and misprints, and some correct tables with strong adjustment.
- Estimates that equal the crude ratios are left out.
- We read the column labels of all data sets, and compared the numbers with the papers for 80 data sets drawn at random and for all data sets where an algorithm fails or the Hamling equations have no solution or two. Misread tables found in this way are left out. The other data sets were read by the program only.

## Study sizes

`study_sizes.csv` has the size of each of the 181 published studies in the R package `dosresmeta`: subjects or person-time (`n`), those in the reference group (`reference`), and cases. The simulated studies in `scripts/simulation.py` take these numbers over. The script `r/study_sizes.R` writes the file.

## References

- Easton DF, Peto J, Babiker AG. Floating absolute risk: an alternative to relative risk in survival and case-control analysis avoiding an arbitrary reference group. *Statistics in Medicine*. 1991;10(7):1025-1035.
- Plummer M. Improved estimates of floating absolute risk. *Statistics in Medicine*. 2004;23(1):93-104.
