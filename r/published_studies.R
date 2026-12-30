# Sections 3.1 and 3.2 of the paper: the package dosresmeta and our solvers on
# published studies. Run from the top folder of the repository:
# Rscript r/published_studies.R
#
# Requires dosresmeta (tested with the CRAN release 2.2.0). Its own code and
# default settings are used throughout, also to estimate the pooled slopes.

suppressMessages(library(dosresmeta))
source("r/correlation_correction.R")
source("r/studies.R")
cat("dosresmeta", format(packageVersion("dosresmeta")), "\n")
options(width = 120)

# The value of an expression, or NULL if it stops with an error.
attempt <- function(expr) {
  tryCatch(suppressWarnings(expr), error = function(e) NULL)
}

# Both methods in both implementations, for one study with the reference first.
# A result is NULL if there is none.
compare <- function(d) {
  solutions <- solve_hamling(d)
  covariance <- function(method) {
    attempt(covar.logrr(cases, n, logrr, v, type, data = d, covariance = method))
  }
  list(
    solved_gl = attempt(solve_gl(d)),
    solved_hamling = if (length(solutions) > 0) solutions[[1]],
    solutions = length(solutions),
    gl = attempt(grl(logrr, v, cases, n, type, data = d)),
    hamling = attempt(hamling(logrr, v, cases, n, type, data = d)),
    gl_covariance = covariance("gl"),
    hamling_covariance = covariance("hamling"),
    # Whether dosresmeta has negative counts already at its starting value.
    bad_start = min(
      dosresmeta:::est.ps.h(c(d$cases[1], d$n[1]), d$v, d$logrr, d$type)
    ) < 0
  )
}

# Slope and standard error from dosresmeta, or NA if it stops with an error.
estimate_slope <- function(d, ...) {
  model <- tryCatch(
    dosresmeta(
      logrr ~ dose, id = study, type = type, cases = cases, n = n,
      se = sqrt(v), data = d, ...
    ),
    error = function(e) NULL
  )
  if (is.null(model)) return(c(slope = NA, se = NA))
  c(slope = coef(model)[[1]], se = sqrt(vcov(model)[[1]]))
}

# Section 3.1: two standard examples --------------------------------------

breast_cancer <- data.frame(
  study = "breast cancer", type = "cc", dose = c(0, 2, 6, 11),
  cases = c(165, 74, 90, 122), n = c(337, 167, 186, 212),
  logrr = log(c(1, 0.80, 1.16, 1.57)), v = c(0, 0.0542, 0.0563, 0.0563)
)
colorectal_cancer <- load_studies("alcohol_crc")
colorectal_cancer <- subset(colorectal_cancer, study == "alcohol_crc atm")

for (d in list(breast_cancer, colorectal_cancer)) {
  fit <- compare(d)
  row <- function(cases, ...) {
    slope <- estimate_slope(d, ...)
    c(
      cases = round(as.numeric(cases), 2), slope = signif(slope[["slope"]], 4),
      variance = signif(slope[["se"]]^2, 4)
    )
  }
  ours <- function(fit) {
    row(
      fit$cases, covariance = "user", Slist = covariance_matrix(fit, d$v[-1])
    )
  }
  cat("\nTable 2, type", d$type[1], "\n")
  print(rbind(
    Independent = row(NA * d$cases, covariance = "indep"),
    "GL, dosresmeta" = row(fit$gl[, 1], covariance = "gl"),
    "GL, new" = ours(fit$solved_gl),
    "Hamling, dosresmeta" = row(fit$hamling[, 1], covariance = "h"),
    "Hamling, new" = ours(fit$solved_hamling)
  ))
}

# Section 3.2: collections of published data sets --------------------------

collections <- list(
  "dosresmeta" = published_studies(),
  "Published covariance" = read_studies(),
  "Targeted search" = read_studies("data/targeted_search.csv")
)
studies <- unlist(unname(collections), recursive = FALSE)
collection <- factor(
  rep(names(collections), lengths(collections)), names(collections)
)
fits <- lapply(studies, compare)
get_each <- function(f) unname(mapply(f, studies, fits))

type <- get_each(function(d, fit) d$type[1])
cat("\nData sets by type\n")
print(addmargins(table(collection, type)))

# The new solvers.
gl_solved <- get_each(function(d, fit) !is.null(fit$solved_gl))
hamling_solved <- get_each(function(d, fit) !is.null(fit$solved_hamling))
solved <- gl_solved & hamling_solved
solutions <- get_each(function(d, fit) fit$solutions)
cat("\nSolved by the new solvers: GL", sum(gl_solved), "Hamling")
cat("", sum(hamling_solved), "of", length(studies), "\n")
cat("No GL solution:", names(studies)[!gl_solved], "\n")
cat("No Hamling solution:", names(studies)[!hamling_solved], "\n")
cat("Several Hamling solutions:", names(studies)[solutions > 1], "\n")
d <- studies[["PMC2948649-2"]]
fit <- fits[["PMC2948649-2"]]
risk <- fit$gl[, 1] / d$n
cat("What dosresmeta returns for PMC2948649-2, without a warning\n")
print(data.frame(
  ratio = exp(d$logrr), subjects = d$n, gl_cases = fit$gl[, 1],
  gl_ratio = risk / risk[1], hamling_cases = fit$hamling[, 1],
  hamling_subjects = fit$hamling[, 2]
), digits = 3)
undefined <- is.nan(fit$hamling_covariance)
cat("Undefined Hamling correlations:", sum(undefined[upper.tri(undefined)]))
cat("\n")

# dosresmeta fails if it stops with an error, or if it returns a count that is
# not positive or a correlation that is not below one.
fails <- function(counts, covariance) {
  if (is.null(counts) || any(counts <= 0)) return(TRUE)
  correlation <- to_correlation(covariance)
  !isTRUE(all(correlation[upper.tri(correlation)] < 1))
}
gl_fails <- get_each(function(d, fit) fails(fit$gl, fit$gl_covariance))
hamling_fails <- get_each(function(d, fit) {
  fails(fit$hamling, fit$hamling_covariance)
})
bad_start <- get_each(function(d, fit) fit$bad_start)
# Where Hamling fails.
share <- get_each(function(d, fit) d$n[1] / sum(d$n))
risk <- get_each(function(d, fit) {
  if (d$type[1] == "ci") max(d$cases / d$n) else NA
})
start <- bad_start & hamling_solved
cat("Starting value of dosresmeta has a negative denominator:", sum(start))
cat(" data sets with a solution,", sum(start & risk >= 0.3, na.rm = TRUE))
cat(" of them with a risk of at least 30% in some group. The search fails for")
cat("", sum(start & hamling_fails), "\n")
# For risks, dosresmeta leaves out the reciprocals of the group sizes.
complete <- get_each(function(d, fit) {
  min(d$v[-1]) - 1 / d$cases[1] + 1 / d$n[1] > 0
})
use <- start & hamling_fails & type == "ci"
cat("With the complete equations for risks, it would be valid for")
cat("", sum(use & complete), "of the", sum(use), "failures with risks\n")
groups <- list(
  All = TRUE, "Reference group under 10%" = share < 0.1,
  "Reference group under 5%" = share < 0.05,
  "Risk of at least 30%" = risk >= 0.3, "Risk of at least 50%" = risk >= 0.5,
  "Neither" = share >= 0.1 & (is.na(risk) | risk < 0.3)
)
cat("\nTable 3. Hamling failures of dosresmeta among data sets with a solution\n")
print(t(sapply(groups, function(group) {
  use <- which(group & hamling_solved)
  c(
    data_sets = length(use), failures = sum(hamling_fails[use]),
    valid_start = sum(hamling_fails[use] & !bad_start[use])
  )
})))

cat("\nTable 6. Data sets with a solution for which dosresmeta fails\n")
failures <- function(failed, counts, covariance) {
  do.call(rbind, lapply(which(failed), function(i) {
    d <- studies[[i]]
    fit <- fits[[i]]
    # Published covariances with a very short interval are too rounded to use.
    k <- nrow(d) - 1
    usable <- !is.null(d$shared) && !is.na(d$shared[1]) &&
      2 * qnorm(0.975) * sqrt(d$shared[1]) >= 0.1
    published <- if (usable) d$shared[1] + diag(d$v[-1] - d$shared[1], k)
    # The correlation that is largest in absolute value. It is undefined if an
    # implied variance is negative.
    top <- function(x) {
      if (is.null(x)) return(NA)
      x <- x[upper.tri(x)]
      x[order(-abs(x))][1]
    }
    correlation <- function(x) if (!is.null(x)) to_correlation(x)
    original <- correlation(fit[[covariance]])
    data.frame(
      study = paste(d$study[1], d$author[1]), type = d$type[1],
      reference_percent = 100 * share[i], highest_risk = 100 * risk[i],
      smallest_count = if (is.null(fit[[counts]])) NA else min(fit[[counts]]),
      dosresmeta = if (anyNA(original)) NA else top(original),
      new_hamling = top(fit$solved_hamling$correlation),
      new_gl = top(fit$solved_gl$correlation),
      published = top(correlation(published)), valid_start = !bad_start[i],
      definite = !is.null(fit[[covariance]]) &&
        all(is.finite(fit[[covariance]])) &&
        min(eigen(fit[[covariance]])$values) > 0
    )
  }))
}
cat("Hamling\n")
print(
  failures(hamling_fails & hamling_solved, "hamling", "hamling_covariance"),
  digits = 3, row.names = FALSE
)
cat("GL (NA: error)\n")
print(
  failures(gl_fails & gl_solved, "gl", "gl_covariance"),
  digits = 3, row.names = FALSE
)

# The first Newton step of GL, which dosresmeta returns for a large tolerance.
d <- studies[[which(gl_fails & solved)[1]]]
step <- grl(logrr, v, cases, n, type, data = d, tol = Inf)
cat("After the first step, the smallest numbers of cases and non-cases are")
cat("", round(c(min(step[, 1]), min(d$n - step[, 1]))), "\n")

# Matrices for Figure 2, which scripts/correlation_figures.py draws.
paul <- fits[["oc_breast 17"]]
dir.create("scripts/output", showWarnings = FALSE)
write.csv(
  rbind(
    data.frame(method = "dosresmeta", to_correlation(paul$hamling_covariance)),
    data.frame(method = "solved", paul$solved_hamling$correlation),
    data.frame(method = "gl", paul$solved_gl$correlation)
  ),
  "scripts/output/paul_1986.csv",
  row.names = FALSE
)

# Differences between dosresmeta and the new solvers where both succeed.
difference <- function(f, failed) {
  values <- rep(NA, length(studies))
  use <- which(solved & !failed)
  values[use] <- mapply(f, studies[use], fits[use])
  values
}
differences <- data.frame(
  gl_cases = difference(function(d, fit) {
    max(abs(fit$gl[, 1] / fit$solved_gl$cases - 1))
  }, gl_fails),
  hamling_cases = difference(function(d, fit) {
    max(abs(fit$hamling[, 1] / fit$solved_hamling$cases - 1))
  }, hamling_fails),
  gl_correlation = difference(function(d, fit) {
    max(abs(to_correlation(fit$gl_covariance) - fit$solved_gl$correlation))
  }, gl_fails),
  hamling_correlation = difference(function(d, fit) {
    max(abs(
      to_correlation(fit$hamling_covariance) - fit$solved_hamling$correlation
    ))
  }, hamling_fails)
)
cat("\nLargest differences where both succeed: relative for cases, absolute for")
cat(" correlations\n")
print(aggregate(differences, list(type = type), max, na.rm = TRUE), digits = 2)
far <- pmax(
  differences$gl_correlation, differences$hamling_correlation, na.rm = TRUE
) > 0.1
cat("Correlations differ by more than 0.1:", sum(far, na.rm = TRUE), "data sets")
cat(" of type", unique(type[which(far)]), "\n")
cat("  with a risk of at least 30% in some group:", sum(risk[which(far)] >= 0.3))
cat("\n")

# How much the choice between GL and Hamling matters, with the new solvers.
# Slopes use the groups whose exposure is known.
known <- function(d) which(!is.na(d$dose[-1]))
has_slope <- function(d) {
  !is.na(d$dose[1]) && length(known(d)) > 1 && !anyDuplicated(na.omit(d$dose))
}
slope_error <- function(d, fit) {
  if (!has_slope(d)) return(NA)
  use <- known(d)
  slope <- gls_slope(
    d$dose[-1][use] - d$dose[1], d$logrr[-1][use],
    covariance_matrix(fit, d$v[-1])[use, use]
  )
  sqrt(slope[["variance"]])
}
between_methods <- difference(function(d, fit) {
  max(abs(fit$solved_gl$correlation - fit$solved_hamling$correlation))
}, FALSE)
error_ratio <- difference(function(d, fit) {
  slope_error(d, fit$solved_gl) / slope_error(d, fit$solved_hamling)
}, FALSE)
cat("\nGL and Hamling: correlations differ by more than 0.1\n")
print(table(collection, between_methods > 0.1))
cat("Standard error of the slope, GL relative to Hamling\n")
quantiles <- function(x) quantile(x, c(0, 0.05, 0.5, 0.95, 1), na.rm = TRUE)
print(rbind(
  do.call(rbind, tapply(error_ratio, collection, quantiles)),
  All = quantiles(error_ratio)
), digits = 3)
cat("Within 2%, 5% and 10%:")
cat("", round(100 * sapply(c(0.02, 0.05, 0.1), function(x) {
  mean(abs(error_ratio - 1) <= x, na.rm = TRUE)
})), "percent of", sum(!is.na(error_ratio)), "\n")

# Small reference groups and strong adjustment.
adjustment <- get_each(function(d, fit) {
  crude <- log(d$cases) - log(if (d$type[1] == "cc") d$n - d$cases else d$n)
  max(abs(d$logrr - (crude - crude[1])))
})
cat("\nLess than 5% and 10% of subjects in the reference group, and adjustment")
cat(" that changes a log ratio by more than 0.5\n")
print(aggregate(
  data.frame(
    under_5 = share < 0.05, under_10 = share < 0.1, strong = adjustment > 0.5,
    strong_under_10 = share < 0.1 & adjustment > 0.5, data_sets = TRUE
  ),
  list(collection = collection), sum
))

# Pooled slopes ------------------------------------------------------------

# A meta-analysis with each within-study covariance matrix.
pool <- function(studies, fits) {
  d <- do.call(rbind, studies)
  covariances <- function(method) {
    Map(function(d, fit) {
      covariance_matrix(fit[[method]], d$v[-1])
    }, studies, fits)
  }
  rbind(
    Independent = estimate_slope(d, covariance = "indep"),
    "GL, dosresmeta" = estimate_slope(d, covariance = "gl"),
    "GL, new" = estimate_slope(
      d, covariance = "user", Slist = covariances("solved_gl")
    ),
    "Hamling, dosresmeta" = estimate_slope(d, covariance = "h"),
    "Hamling, new" = estimate_slope(
      d, covariance = "user", Slist = covariances("solved_hamling")
    )
  )
}

cat("\nPooled slopes of three meta-analyses, not in the paper (NA: error)\n")
for (name in c("oc_breast", "coffee_cvd", "coffee_cancer")) {
  use <- sub(" .*", "", names(studies)) == name
  cat(name, "with", sum(use), "studies\n")
  print(signif(pool(studies[use], fits[use]), 3))
}

# Correlations from adjusted prevalences ------------------------------------

# One of the papers with a failure also gives the adjusted prevalence in every
# group, with an interval on the logit scale. If these are independent, the
# variance of a log ratio is the sum of the variances of two log prevalences, and
# the variance for the reference group is the covariance.
name <- "PMC12553185-1"
prevalence <- c(0.706, 0.695, 0.677, 0.613)
lower <- c(0.614, 0.634, 0.613, 0.479)
upper <- c(0.783, 0.750, 0.735, 0.731)
group_variance <- (1 - prevalence)^2 *
  ((qlogis(upper) - qlogis(lower)) / (2 * qnorm(0.975)))^2
v <- studies[[name]]$v[-1]
cat("\nCorrelations for", name, "\n")
cat("Reported variances, relative to the sums of the group variances:")
cat("", round(v / (group_variance[-1] + group_variance[1]), 2), "\n")
pairs <- function(correlation) correlation[upper.tri(correlation)]
fit <- fits[[name]]
print(rbind(
  "From the prevalences" = pairs(
    to_correlation(group_variance[1] + diag(v - group_variance[1]))
  ),
  "Hamling, new" = pairs(fit$solved_hamling$correlation),
  "GL, new" = pairs(fit$solved_gl$correlation),
  "Hamling, dosresmeta" = pairs(to_correlation(fit$hamling_covariance))
), digits = 2)

# Computing time -----------------------------------------------------------

solvers <- list(
  "GL, dosresmeta" = function(d) grl(logrr, v, cases, n, type, data = d),
  "GL, new" = solve_gl,
  "Hamling, dosresmeta" = function(d) hamling(logrr, v, cases, n, type, data = d),
  "Hamling, new" = solve_hamling
)
timed <- studies[solved & !gl_fails]
cat("\nMilliseconds per data set, including the calls from R to Python\n")
print(sapply(solvers, function(solver) {
  time <- system.time(for (i in 1:5) lapply(timed, solver))
  round(1000 * time[["elapsed"]] / (5 * length(timed)), 2)
}))
