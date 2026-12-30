# Table 7: what noise in the reported inputs does to the reconstructed
# correlations (Section 3.6). Run from the top folder of the repository:
# Rscript r/noisy_inputs.R
#
# Every published study is perturbed 40 times for each kind of noise. An
# argument changes this number.

suppressMessages(library(dosresmeta))
source("r/correlation_correction.R")
source("r/studies.R")

arguments <- commandArgs(trailingOnly = TRUE)
draws <- if (length(arguments)) as.integer(arguments[1]) else 40
set.seed(1)

# Standard deviations of the noise: for the estimates relative to their standard
# errors, and for the variances on the log scale.
noise <- list(
  "Estimates, 1 SE" = c(1, 0),
  "Variances, 10%" = c(0, 0.1),
  "Variances, 20%" = c(0, 0.2)
)

# Changes caused by one perturbation of a study. The slope uses the reported
# estimates and variances, so that only the correlations differ.
perturb <- function(d, reported, level) {
  y <- d$logrr[-1]
  v <- d$v[-1]
  noisy_y <- y + level[1] * sqrt(v) * rnorm(length(y))
  noisy_v <- v * exp(level[2] * rnorm(length(v)))
  solutions <- solve_hamling(d, noisy_y, noisy_v)
  fits <- list(GL = solve_gl(d, noisy_y), Hamling = solutions[[1]])
  changes <- sapply(names(fits), function(method) {
    slope <- slope_of(d, fits[[method]])[["slope"]]
    before <- reported[[method]]
    c(
      correlation = max(abs(fits[[method]]$correlation - before$correlation)),
      slope = abs(slope - before$slope[["slope"]]) /
        sqrt(before$slope[["variance"]])
    )
  })
  d$logrr[-1] <- noisy_y
  d$v[-1] <- noisy_v
  original <- hamling(logrr, v, cases, n, type, data = d)
  c(changes, solutions = length(solutions), negative = min(original) <= 0)
}
slope_of <- function(d, fit) {
  gls_slope(
    d$dose[-1] - d$dose[1], d$logrr[-1], covariance_matrix(fit, d$v[-1])
  )
}

studies <- published_studies()
reported <- lapply(studies, function(d) {
  fits <- list(GL = solve_gl(d), Hamling = solve_hamling(d)[[1]])
  lapply(fits, function(fit) c(fit, list(slope = slope_of(d, fit))))
})

cat("Table 7. Median and 95th percentile over", length(studies), "studies and")
cat("", draws, "draws: largest\nchange in a correlation of the study, and change")
cat(" in its slope in standard errors\n")
for (name in names(noise)) {
  results <- do.call(cbind, Map(function(d, before) {
    replicate(draws, perturb(d, before, noise[[name]]))
  }, studies, reported))
  rownames(results)[1:4] <- c(
    "GL, correlation", "GL, slope", "Hamling, correlation", "Hamling, slope"
  )
  cat("\n", name, "\n", sep = "")
  print(round(t(apply(results[1:4, ], 1, quantile, c(0.5, 0.95))), 3))
  cat("Hamling solutions per study:", range(results["solutions", ]), "\n")
  cat("Negative counts from dosresmeta Hamling:")
  cat(sprintf(" %.1f%%\n", 100 * mean(results["negative", ])))
}
