# Correlation correction from R, on a case-control study of alcohol and breast
# cancer. Run from the top folder of the repository: Rscript r/example.R

source("r/correlation_correction.R")

study <- data.frame(
  dose = c(0, 2, 6, 11),
  cases = c(165, 74, 90, 122),
  n = c(337, 167, 186, 212),
  logrr = log(c(1, 0.80, 1.16, 1.57)),
  se = sqrt(c(0, 0.0542, 0.0563, 0.0563))
)
log_ratio <- study$logrr[-1]
variance <- study$se[-1]^2
noncases <- study$n - study$cases

# 1. GL uses the group sizes and the total number of cases.
gl <- fit_gl(log_ratio, study$n, sum(study$cases))
print(round(gl$cases, 4))

# 2. Hamling uses the variances and two summaries, p and z.
hamling <- fit_hamling(
  log_ratio, variance,
  p = noncases[1] / sum(noncases),
  z = sum(noncases) / sum(study$cases)
)
print(round(hamling$cases, 4))

# 3. Slopes with the corrected covariance matrices (Table 2 of the paper).
slopes <- rbind(
  Unadjusted = gls_slope(study$dose[-1], log_ratio, diag(variance)),
  GL = gls_slope(study$dose[-1], log_ratio, covariance_matrix(gl, variance)),
  Hamling = gls_slope(
    study$dose[-1], log_ratio, covariance_matrix(hamling, variance)
  )
)
print(slopes)

stopifnot(
  all.equal(gl$cases, c(160.5063, 70.3304, 95.4857, 124.6776), tolerance = 1e-6),
  all.equal(hamling$cases, c(96.2717, 50.9678, 57.2213, 67.7035), tolerance = 1e-6),
  all.equal(slopes[["GL", "slope"]], 0.04543, tolerance = 1e-4)
)

# 4. The covariance matrices can be passed to the package dosresmeta.
if (requireNamespace("dosresmeta", quietly = TRUE)) {
  model <- dosresmeta::dosresmeta(
    logrr ~ dose,
    se = se, data = study, covariance = "user",
    Slist = covariance_matrix(gl, variance)
  )
  print(summary(model))
  stopifnot(
    all.equal(unname(coef(model)), slopes[["GL", "slope"]], tolerance = 1e-6)
  )
}
