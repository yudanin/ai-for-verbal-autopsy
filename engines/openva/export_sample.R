# Write InterVA-5's sample input RandomVA5 as a WHO 2016 indicator CSV, for the engine's
# smoke test. The data comes from the InterVA5 package installed in the image; it is written to
# the mounted work folder, never into this repository. See docs/openva-engine.md.
#
#     Rscript export_sample.R /work/input/randomva5.csv

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) {
  message("ERROR: usage: Rscript export_sample.R <out.csv>")
  quit(save = "no", status = 2)
}

sample <- new.env()
utils::data("RandomVA5", package = "InterVA5", envir = sample)
data <- sample$RandomVA5
data[] <- lapply(data, as.character)
data[is.na(data)] <- "."

dir.create(dirname(args[[1]]), recursive = TRUE, showWarnings = FALSE)
write.csv(data, args[[1]], row.names = FALSE, fileEncoding = "UTF-8", eol = "\n")
message("wrote ", nrow(data), " records, ", ncol(data) - 1, " indicators")
