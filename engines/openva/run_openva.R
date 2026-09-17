# Run InterVA-5 (P1) or InSilicoVA (P2) through openVA and write every record's probabilities.
#
# Called inside the engine image by src/va/engines/openva.py; see docs/openva-engine.md.
# Based on the runner scripts Nilesh Joshi wrote in github.com/nileshvj2/openVA, recreated in
# this repository under its MIT licence.
#
#     Rscript run_openva.R /work/config.json
#
# config.json:
#     model        "InterVA5" or "InSilicoVA"
#     input        WHO 2016 indicator CSV: ID, then InterVA-5's 353 indicators, coded y / n / .
#     output_dir   folder for the files below
#     interva5     {"hiv": "h"|"l"|"v", "malaria": "h"|"l"|"v"}
#     insilicova   {"nsim", "burnin", "thin", "seed", "conv_csmf"}
#
# Writes to output_dir:
#     probabilities.csv   ID, then one column per engine cause: getIndivProb(), full precision
#     dropped_ids.csv     ID of every input record the engine returned no probabilities for
#     r_session.json      versions, settings, convergence, counts, timing. No record ids
#
# Exit status 0 on success, 2 on an input or configuration error, 1 on an engine error.
# Convergence is reported, not enforced here: the Python side decides what a failed check means.

suppressPackageStartupMessages({
  library(jsonlite)
  library(openVA)
})

fail <- function(...) {
  message("ERROR: ", ...)
  quit(save = "no", status = 2)
}

version_of <- function(package) {
  tryCatch(as.character(utils::packageVersion(package)), error = function(e) NA_character_)
}

java_version <- function() {
  tryCatch({
    rJava::.jinit()
    rJava::.jcall("java/lang/System", "S", "getProperty", "java.version")
  }, error = function(e) NA_character_)
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) fail("usage: Rscript run_openva.R <config.json>")
config <- fromJSON(args[[1]], simplifyVector = TRUE)

for (key in c("model", "input", "output_dir")) {
  if (is.null(config[[key]])) fail("config.json lacks '", key, "'")
}
if (!config$model %in% c("InterVA5", "InSilicoVA")) {
  fail("model must be 'InterVA5' or 'InSilicoVA', got '", config$model, "'")
}
if (!file.exists(config$input)) fail("input file not found: ", config$input)
dir.create(config$output_dir, recursive = TRUE, showWarnings = FALSE)

# Every cell as text, and no string read as NA: "." is a value, not a missing cell.
data <- read.csv(
  config$input,
  colClasses = "character",
  check.names = FALSE,
  na.strings = character(0),
  encoding = "UTF-8"
)
if (ncol(data) < 2 || names(data)[1] != "ID") fail("the input's first column must be 'ID'")
if (anyDuplicated(data$ID)) fail("the input has duplicate IDs")
values <- unique(unlist(data[-1], use.names = FALSE))
unexpected <- setdiff(values, c("y", "n", "."))
if (length(unexpected) > 0) {
  fail("the input has values other than y, n and '.': ", paste(head(unexpected, 5), collapse = ", "))
}

# codeVA() keeps its arguments as expressions (match.call) and evaluates them later, so every
# argument is passed as a value through do.call(). This is what makes `seed` reach InSilicoVA's
# Java sampler; set.seed() does not.
arguments <- list(data = data, data.type = "WHO2016", write = FALSE)
settings <- NULL
if (config$model == "InterVA5") {
  settings <- config$interva5
  for (key in c("hiv", "malaria")) {
    if (!isTRUE(settings[[key]] %in% c("h", "l", "v"))) fail("interva5.", key, " must be h, l or v")
  }
  arguments <- c(arguments, list(
    model = "InterVA", version = "5", HIV = settings$hiv, Malaria = settings$malaria
  ))
} else {
  settings <- config$insilicova
  for (key in c("nsim", "burnin", "thin", "seed", "conv_csmf")) {
    if (is.null(settings[[key]])) fail("insilicova.", key, " is required")
  }
  arguments <- c(arguments, list(
    model = "InSilicoVA",
    Nsim = as.integer(settings$nsim),
    burnin = as.integer(settings$burnin),
    thin = as.integer(settings$thin),
    seed = as.integer(settings$seed),
    conv.csmf = as.numeric(settings$conv_csmf),
    auto.length = FALSE
  ))
}

warnings_seen <- 0L
started <- Sys.time()
fit <- tryCatch(
  withCallingHandlers(
    do.call(codeVA, arguments),
    warning = function(w) {
      warnings_seen <<- warnings_seen + 1L
      message("WARNING: ", conditionMessage(w))
      invokeRestart("muffleWarning")
    }
  ),
  error = function(e) {
    message("ERROR: the engine failed: ", conditionMessage(e))
    quit(save = "no", status = 1)
  }
)
seconds <- as.numeric(difftime(Sys.time(), started, units = "secs"))

probabilities <- getIndivProb(fit)
if (is.null(rownames(probabilities))) {
  message("ERROR: getIndivProb() returned no record IDs")
  quit(save = "no", status = 1)
}

convergence <- NULL
if (config$model == "InSilicoVA") {
  # Heidelberger-Welch on each cause whose mean CSMF is above conv_csmf. A cause passes when both
  # the stationarity test (column 1) and the half-width test (column 4) pass. NA is a failure.
  # verbose = TRUE is what returns the per-cause table: csmf.diag ends with
  # `if (!verbose && test == "heidel") return(conv) else return(testout)`, so verbose = FALSE
  # returns one number and the columns below do not exist.
  diag <- as.matrix(InSilicoVA::csmf.diag(
    fit, conv.csmf = as.numeric(settings$conv_csmf), test = "heidel", verbose = TRUE
  ))
  if (ncol(diag) < 4) {
    message("ERROR: csmf.diag returned ", paste(dim(diag), collapse = "x"), ", not a cause table")
    quit(save = "no", status = 1)
  }
  passed <- diag[, 1] %in% 1 & diag[, 4] %in% 1
  convergence <- list(
    test = "heidel",
    conv_csmf = as.numeric(settings$conv_csmf),
    causes_tested = nrow(diag),
    causes_failed = as.list(rownames(diag)[!passed]),
    converged = nrow(diag) > 0 && all(passed)
  )
}

output <- file.path(config$output_dir, "probabilities.csv")
table <- data.frame(ID = rownames(probabilities), check.names = FALSE, stringsAsFactors = FALSE)
for (j in seq_len(ncol(probabilities))) {
  table[[colnames(probabilities)[j]]] <- sprintf("%.17g", probabilities[, j])
}
write.csv(table, output, row.names = FALSE, fileEncoding = "UTF-8", eol = "\n")

dropped <- setdiff(data$ID, rownames(probabilities))
write.csv(
  data.frame(ID = dropped, stringsAsFactors = FALSE),
  file.path(config$output_dir, "dropped_ids.csv"),
  row.names = FALSE, fileEncoding = "UTF-8", eol = "\n"
)

session <- list(
  model = config$model,
  settings = settings,
  versions = list(
    R = paste(R.version$major, R.version$minor, sep = "."),
    openVA = version_of("openVA"),
    InterVA5 = version_of("InterVA5"),
    InSilicoVA = version_of("InSilicoVA"),
    rJava = version_of("rJava"),
    jsonlite = version_of("jsonlite"),
    java = java_version()
  ),
  counts = list(
    input_records = nrow(data),
    output_records = nrow(probabilities),
    dropped_records = length(dropped),
    causes = ncol(probabilities),
    warnings = warnings_seen
  ),
  convergence = convergence,
  seconds = round(seconds, 1)
)
write_json(
  session, file.path(config$output_dir, "r_session.json"),
  auto_unbox = TRUE, pretty = TRUE, null = "null", digits = NA
)
message("done: ", nrow(probabilities), " records, ", ncol(probabilities), " causes, ",
        round(seconds, 1), " s")
