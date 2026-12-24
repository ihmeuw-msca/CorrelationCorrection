# The failures of Section 3.2 in the package dosresmeta, and the fixes.
# Requires dosresmeta (tested with 2.2.0). Run from the top folder of the
# repository: Rscript r/dosresmeta_comparison.R

library(dosresmeta)
source("r/correlation_correction.R")

data("alcohol_cvd", package = "dosresmeta")
study <- subset(alcohol_cvd, id == alcohol_cvd$id[1])
study$type <- "cc"
log_ratio <- study$logrr[-1]
total <- sum(study$cases)

# 1. GL when every group has only t non-cases.
fails <- function(t) {
  study$n <- study$cases + t
  fit_gl(log_ratio, study$n, total) # stops if it fails
  result <- try(suppressWarnings(
    grl(logrr, se^2, cases, n, type, data = study)
  ), silent = TRUE)
  inherits(result, "try-error") || any(!is.finite(result))
}
cat("dosresmeta GL fails for t =", Filter(fails, 1:20), "\n")

# 2. Hamling with small variances (Table 6).
study$v <- c(0, 0.001, 0.01, 0.2, 0.9)
noncases <- study$n - study$cases
original <- hamling(logrr, v, cases, n, type, data = study)
solved <- fit_hamling(
  log_ratio, study$v[-1], noncases[1] / sum(noncases), sum(noncases) / total
)
cat("\nPseudo-counts of cases with small variances\n")
print(round(rbind(dosresmeta = original[, "A"], solved = solved$cases), 1))
