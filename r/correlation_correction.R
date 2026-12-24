# R interface to the Python package correlation_correction, using reticulate.
#
# Usage: source("r/correlation_correction.R"), then call fit_gl() or
# fit_hamling(). See r/example.R and the README for installation.

.correlation_correction <- function() {
  reticulate::import("correlation_correction")
}

# One-dimensional arrays stay arrays in Python, even when they have length one.
.vector <- function(x) as.array(as.numeric(x))

.as_fit <- function(table) {
  list(
    cases = as.numeric(table$cases),
    noncases = as.numeric(table$noncases),
    correlation = as.matrix(table$correlation())
  )
}

# Greenland and Longnecker pseudo-counts.
#
# log_ratio:   log odds ratios or log relative risks, without the reference.
# subjects:    number of subjects in each group, reference first.
# total_cases: total number of cases.
# measure:     "OR" or "RR".
#
# Returns a list with cases and noncases (reference first) and the correlation
# matrix of the log ratios.
fit_gl <- function(log_ratio, subjects, total_cases, measure = "OR") {
  .as_fit(.correlation_correction()$fit_gl(
    .vector(log_ratio), .vector(subjects), total_cases, measure
  ))
}

# All Hamling solutions, as a list of fits. It is empty if there is none.
#
# variance: reported variances of the log ratios (not standard errors).
# p:        share of the non-cases (OR) or subjects (RR) in the reference group.
# z:        total non-cases (OR) or subjects (RR) divided by total cases.
hamling_solutions <- function(log_ratio, variance, p, z, measure = "OR") {
  lapply(
    .correlation_correction()$hamling_solutions(
      .vector(log_ratio), .vector(variance), p, z, measure
    ),
    .as_fit
  )
}

# Hamling pseudo-counts. Stops if there is no solution, and warns if there are
# several, in which case the one with the lowest reference risk is returned.
fit_hamling <- function(log_ratio, variance, p, z, measure = "OR") {
  solutions <- hamling_solutions(log_ratio, variance, p, z, measure)
  if (length(solutions) == 0) {
    stop("No valid table matches these relative risks, variances, p and z.")
  }
  if (length(solutions) > 1) {
    reference <- vapply(solutions, function(fit) {
      noncases <- fit$noncases[1]
      if (measure == "OR") {
        sprintf("%.4g cases, %.4g non-cases", fit$cases[1], noncases)
      } else {
        sprintf("%.4g cases, %.4g subjects", fit$cases[1], fit$cases[1] + noncases)
      }
    }, "")
    warning(
      length(solutions), " tables match the inputs. Returning the first, ",
      "which has the lowest reference risk. Compare the reference groups with ",
      "the study, and use hamling_solutions() to choose another:\n",
      paste0("  ", seq_along(reference), ". ", reference, collapse = "\n")
    )
  }
  solutions[[1]]
}

# Covariance matrix with the reported variances on the diagonal.
covariance_matrix <- function(fit, variance) {
  covariance <- fit$correlation * sqrt(outer(variance, variance))
  diag(covariance) <- variance
  covariance
}

# Generalized least squares slope of the log ratios against exposure, where
# exposure is measured from the reference group. Returns the slope and its
# variance.
gls_slope <- function(exposure, log_ratio, covariance) {
  result <- .correlation_correction()$gls_slope(
    .vector(exposure), .vector(log_ratio), covariance
  )
  c(slope = result[[1]], variance = result[[2]])
}
