# Sections 3.1 and 3.2 of the paper: the package dosresmeta and our solvers on
# published studies. Run from the top folder of the repository:
# Rscript r/published_studies.R
#
# Requires dosresmeta (tested with the CRAN release 2.2.0). Its own code and
# default settings are used throughout, also to estimate every slope.

suppressMessages(library(dosresmeta))
source("r/correlation_correction.R")
source("r/studies.R")
cat("dosresmeta", format(packageVersion("dosresmeta")), "\n")

# Both methods in both implementations, for one study with the reference first.
compare <- function(d) {
  solutions <- solve_hamling(d)
  list(
    solved_gl = solve_gl(d),
    solved_hamling = solutions[[1]],
    solutions = length(solutions),
    gl = grl(logrr, v, cases, n, type, data = d),
    hamling = hamling(logrr, v, cases, n, type, data = d),
    gl_covariance = covar.logrr(cases, n, logrr, v, type, data = d),
    hamling_covariance = covar.logrr(
      cases, n, logrr, v, type, data = d, covariance = "hamling"
    ),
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

# Section 3.2: every published study with complete data in dosresmeta ------

studies <- published_studies()
fits <- lapply(studies, compare)
get_each <- function(f) unname(mapply(f, studies, fits))

type <- get_each(function(d, fit) d$type[1])
negative <- get_each(function(d, fit) min(fit$hamling) <= 0)
cat("\nStudies by type\n")
print(addmargins(table(type)))
cat("Largest number of Hamling solutions:")
cat(max(get_each(function(d, fit) fit$solutions)), "\n")
cat("Starting value has a negative denominator:")
cat(sum(get_each(function(d, fit) fit$bad_start)), "studies\n")
cat("Negative counts from dosresmeta Hamling:", sum(negative), "studies\n")

difference <- data.frame(
  gl_cases = get_each(function(d, fit) {
    max(abs(fit$gl[, 1] / fit$solved_gl$cases - 1))
  }),
  hamling_cases = get_each(function(d, fit) {
    max(abs(fit$hamling[, 1] / fit$solved_hamling$cases - 1))
  }),
  gl_correlation = get_each(function(d, fit) {
    max(abs(to_correlation(fit$gl_covariance) - fit$solved_gl$correlation))
  }),
  hamling_correlation = get_each(function(d, fit) {
    max(abs(
      to_correlation(fit$hamling_covariance) - fit$solved_hamling$correlation
    ))
  })
)
cat("\nLargest differences where dosresmeta gives positive counts:")
cat(" relative for\ncases, absolute for correlations\n")
print(
  aggregate(difference[!negative, ], list(type = type[!negative]), max),
  digits = 2
)

# How much the choice between GL and Hamling matters, with the new solvers.
slope_error <- function(d, fit) {
  slope <- gls_slope(
    d$dose[-1] - d$dose[1], d$logrr[-1], covariance_matrix(fit, d$v[-1])
  )
  sqrt(slope[["variance"]])
}
between_methods <- get_each(function(d, fit) {
  max(abs(fit$solved_gl$correlation - fit$solved_hamling$correlation))
})
error_ratio <- get_each(function(d, fit) {
  slope_error(d, fit$solved_gl) / slope_error(d, fit$solved_hamling)
})
reference_share <- get_each(function(d, fit) d$n[1] / sum(d$n))
cat("\nGL and Hamling: correlations differ by more than 0.1 in")
cat("", sum(between_methods > 0.1), "studies\n")
cat("Standard error of the slope, GL relative to Hamling\n")
print(quantile(error_ratio, c(0, 0.05, 0.5, 0.95, 1)), digits = 3)
cat("Studies with less than 5% and 10% of subjects in the reference group:")
cat("", sum(reference_share < 0.05), sum(reference_share < 0.1), "\n")

cat("\nTable 3. Studies with negative counts\n")
failed <- which(negative)
print(data.frame(
  study = sapply(studies[failed], function(d) paste(d$study[1], d$author[1])),
  smallest_count = sapply(fits[failed], function(f) min(f$hamling)),
  largest_correlation = sapply(fits[failed], function(f) {
    largest(to_correlation(f$hamling_covariance))
  }),
  solved = sapply(fits[failed], function(f) {
    largest(f$solved_hamling$correlation)
  }),
  gl = sapply(fits[failed], function(f) largest(f$solved_gl$correlation)),
  smallest_eigenvalue = sapply(fits[failed], function(f) {
    min(eigen(f$hamling_covariance)$values)
  }),
  row.names = NULL
), digits = 3)

# Matrices for Figure 2, which scripts/correlation_figures.py draws.
paul <- fits[[which(get_each(function(d, fit) d$study[1]) == "oc_breast 17")]]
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

# The meta-analyses that contain these studies ------------------------------

cat("\nTable 4. Pooled slopes\n")
for (name in c("oc_breast", "coffee_cvd", "coffee_cancer")) {
  d <- load_studies(name)
  covariances <- function(method) {
    lapply(split(d, factor(d$study, unique(d$study))), function(study) {
      ordered <- study[order(study$v != 0), ]
      covariance_matrix(compare(ordered)[[method]], ordered$v[-1])
    })
  }
  result <- rbind(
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
  cat(name, "with", length(unique(d$study)), "studies (NA: error)\n")
  print(signif(result, 3))
}

# GL with very few non-cases ------------------------------------------------

d <- load_studies("alcohol_cvd")
d <- subset(d, study == "alcohol_cvd 1")
fails <- function(t) {
  d$n <- d$cases + t
  fit_gl(d$logrr[-1], d$n, sum(d$cases)) # stops if it fails
  result <- try(suppressWarnings(
    grl(logrr, v, cases, n, type, data = d)
  ), silent = TRUE)
  inherits(result, "try-error") || any(!is.finite(result))
}
cat("\nWith t non-cases per group, dosresmeta GL fails for t =")
cat("", Filter(fails, 1:20), "\n")

# Computing time -----------------------------------------------------------

solvers <- list(
  "GL, dosresmeta" = function(d) grl(logrr, v, cases, n, type, data = d),
  "GL, new" = solve_gl,
  "Hamling, dosresmeta" = function(d) hamling(logrr, v, cases, n, type, data = d),
  "Hamling, new" = solve_hamling
)
cat("\nMilliseconds per study, including the calls from R to Python\n")
print(sapply(solvers, function(solver) {
  time <- system.time(for (i in 1:10) lapply(studies, solver))
  round(1000 * time[["elapsed"]] / (10 * length(studies)), 2)
}))
