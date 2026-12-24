# Sections 3.1 and 3.2 of the paper: the package dosresmeta and our solvers on
# published studies. Run from the top folder of the repository:
# Rscript r/published_studies.R
#
# Requires dosresmeta (tested with the CRAN release 2.2.0). Its own code and
# default settings are used throughout, also to estimate every slope.

suppressMessages(library(dosresmeta))
source("r/correlation_correction.R")
cat("dosresmeta", format(packageVersion("dosresmeta")), "\n")

# Load a data set of dosresmeta with common column names, one row per group.
load_studies <- function(name) {
  data(list = name, package = "dosresmeta", envir = environment())
  d <- as.data.frame(get(name))
  aliases <- c(
    case = "cases", peryears = "n", logor = "logrr", se_logor = "se",
    duration = "dose", bmi = "dose"
  )
  for (old in names(aliases)) {
    if (!aliases[[old]] %in% names(d)) {
      names(d)[names(d) == old] <- aliases[[old]]
    }
  }
  if (is.null(d$id)) d$id <- 1
  if (is.null(d$type)) d$type <- c(ir_ex = "ir", ci_ex = "ci", cc_ex = "cc")[name]
  if (is.null(d$author)) d$author <- name
  if (is.null(d$se)) d$se <- (log(d$ub) - log(d$lb)) / (2 * qnorm(0.975))
  d$type <- as.character(d$type)
  d$v <- ifelse(is.na(d$se), 0, d$se^2) # zero marks the reference group
  d$logrr[d$v == 0] <- 0
  d$study <- paste(name, d$id)
  d[c("study", "author", "type", "dose", "cases", "n", "logrr", "v")]
}

# Both methods in both implementations, for one study with the reference first.
compare <- function(d) {
  measure <- if (d$type[1] == "cc") "OR" else "RR"
  # For incidence rates (type "ir") person-time takes the place of subjects. The
  # variance of a log rate ratio does not depend on it, so we express it in very
  # small units, which removes its reciprocals from the formulas.
  subjects <- if (d$type[1] == "ir") d$n * 1e8 else d$n
  total <- if (measure == "OR") subjects - d$cases else subjects
  p <- total[1] / sum(total)
  z <- sum(total) / sum(d$cases)
  y <- d$logrr[-1]
  v <- d$v[-1]
  solutions <- hamling_solutions(y, v, p, z, measure)
  list(
    solved_gl = fit_gl(y, subjects, sum(d$cases), measure),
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

to_correlation <- function(covariance) {
  covariance / sqrt(outer(diag(covariance), diag(covariance)))
}
largest <- function(correlation) max(correlation[upper.tri(correlation)])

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

# The other data sets have no counts (coffee_mort_add), a continuous outcome
# (ari), or simulated data (sim_os).
datasets <- c(
  "alcohol_crc", "alcohol_cvd", "alcohol_esoph", "alcohol_lc", "bmi_rc",
  "cc_ex", "ci_ex", "coffee_cancer", "coffee_cvd", "coffee_mort",
  "coffee_stroke", "fish_ra", "ir_ex", "milk_mort", "milk_ov", "oc_breast",
  "process_bc", "red_bc"
)
studies <- list()
for (name in datasets) {
  d <- load_studies(name)
  for (study in split(d, factor(d$study, unique(d$study)))) {
    study <- study[order(study$v != 0), ] # reference first
    numbers <- study[c("cases", "n", "logrr", "v")]
    if (anyNA(numbers) || sum(study$v == 0) != 1 || nrow(study) < 3) next
    studies[[study$study[1]]] <- study
  }
}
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
