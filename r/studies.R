# Published studies for the other scripts, one data frame per study with the
# reference group first: from the package dosresmeta and from the folder data.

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

# Every published study with complete data, reference group first. The other
# data sets have no counts (coffee_mort_add), a continuous outcome (ari), or
# simulated data (sim_os).
published_studies <- function() {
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
  studies
}

# The data sets in data/published_covariances.csv, in the same format. There the
# reference group has an interval of its own, so the variance of a log ratio is
# the sum of two group variances, and the variance of the reference group is the
# covariance that all log ratios share. That covariance is in the column
# "shared", and the exposure is the position of the group in the table. Other
# files with these columns can have a column "dose" instead of "position", and no
# interval for the reference group. The level of the intervals is 95 by default.
read_studies <- function(file = "data/published_covariances.csv") {
  d <- read.csv(file, encoding = "UTF-8")
  if (is.null(d$level)) d$level <- 95
  if (is.null(d$dose)) d$dose <- d$position
  z <- qnorm(0.5 + d$level / 200)
  d$v <- ((log(d$upper) - log(d$lower)) / (2 * z))^2
  d$logrr <- log(d$estimate)
  lapply(split(d, factor(d$id, unique(d$id))), function(study) {
    study$study <- study$id
    study$author <- study$pmcid
    study$shared <- study$v[1]
    if (is.na(study$v[1])) study$v[1] <- 0
    study$v <- c(0, study$v[-1] + study$v[1])
    study[c(
      "study", "author", "exposure", "outcome", "type", "dose", "cases", "n",
      "logrr", "v", "shared"
    )]
  })
}

# Our two solvers for one study with the reference first. The estimates and
# variances can be replaced, to see what noise in them does.
solve_gl <- function(d, log_ratio = d$logrr[-1]) {
  inputs <- solver_inputs(d)
  fit_gl(log_ratio, inputs$subjects, sum(d$cases), inputs$measure)
}
solve_hamling <- function(d, log_ratio = d$logrr[-1], variance = d$v[-1]) {
  inputs <- solver_inputs(d)
  hamling_solutions(log_ratio, variance, inputs$p, inputs$z, inputs$measure)
}
solver_inputs <- function(d) {
  measure <- if (d$type[1] == "cc") "OR" else "RR"
  # For incidence rates (type "ir") person-time takes the place of subjects. The
  # variance of a log rate ratio does not depend on it, so we express it in very
  # small units, which removes its reciprocals from the formulas.
  subjects <- if (d$type[1] == "ir") d$n * 1e8 else d$n
  total <- if (measure == "OR") subjects - d$cases else subjects
  list(
    measure = measure, subjects = subjects,
    p = total[1] / sum(total), z = sum(total) / sum(d$cases)
  )
}

to_correlation <- function(covariance) {
  covariance / sqrt(outer(diag(covariance), diag(covariance)))
}
largest <- function(correlation) max(correlation[upper.tri(correlation)])
