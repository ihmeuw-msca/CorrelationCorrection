# Table 6, last rows: the Hamling method of dosresmeta on the simulated studies
# (Section 3.4). Run from the top folder of the repository, after
# scripts/simulation.py: Rscript r/simulated_studies.R

suppressMessages(library(dosresmeta))
source("r/studies.R")

d <- read.csv("scripts/output/simulated_studies.csv")
d$type <- "cc"
settings <- split(d, list(d$share, d$confounding), drop = TRUE)

# One study: NULL if dosresmeta returns a valid table. Otherwise, whether the
# table still matches p and z, its largest correlation, and whether the counts
# were already negative at the starting value.
check_study <- function(d) {
  table <- hamling(logrr, v, cases, n, type, data = d)
  noncases <- table[, 2] - table[, 1] # the second column is the group size
  if (min(table[, 1], noncases) > 0) return(NULL)
  reported <- d$n - d$cases
  p <- noncases[1] / sum(noncases) / (reported[1] / sum(reported))
  z <- sum(noncases) / sum(table[, 1]) / (sum(reported) / sum(d$cases))
  covariance <- covar.logrr(
    cases, n, logrr, v, type, data = d, covariance = "hamling"
  )
  data.frame(
    mismatch = max(abs(p - 1), abs(z - 1)),
    correlation = largest(to_correlation(covariance)),
    bad_start = 1 / d$cases[1] + 1 / reported[1] >= min(d$v[-1])
  )
}

# Whether the default analysis with these covariances stops with an error.
stops <- function(d) {
  model <- try(suppressWarnings(dosresmeta(
    logrr ~ dose, id = study, type = type, cases = cases, n = n, se = sqrt(v),
    data = d, covariance = "h"
  )), silent = TRUE)
  inherits(model, "try-error")
}

failed <- lapply(settings, function(d) {
  do.call(rbind, lapply(split(d, d$study), check_study))
})
cat("Percentage of studies with negative counts, and of meta-analyses of 20\n")
cat("studies that stop with an error\n")
print(t(sapply(names(settings), function(name) {
  d <- settings[[name]]
  c(
    studies = 100 * NROW(failed[[name]]) / length(unique(d$study)),
    meta_analyses = 100 * mean(sapply(split(d, d$study %/% 20), stops))
  )
})))

failed <- do.call(rbind, failed)
cat("\nOf", NROW(failed), "tables with negative counts:\n")
cat("match p and z within 0.1%:", sum(failed$mismatch < 0.001), "\n")
cat("have a correlation above one:", sum(failed$correlation > 1), "\n")
cat("started from negative counts:", sum(failed$bad_start), "\n")
