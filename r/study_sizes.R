# Sizes of the 181 published studies in dosresmeta, which the simulated studies
# of Section 3.4 take over. Writes data/study_sizes.csv. Run from the top folder
# of the repository: Rscript r/study_sizes.R

suppressMessages(library(dosresmeta))
source("r/studies.R")

studies <- published_studies()
total <- function(column) {
  round(sapply(studies, function(d) sum(d[[column]])))
}
write.csv(
  data.frame(
    id = names(studies),
    n = total("n"),
    reference = round(sapply(studies, function(d) d$n[1])),
    cases = total("cases")
  ),
  "data/study_sizes.csv",
  row.names = FALSE, quote = FALSE
)
