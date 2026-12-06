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
#     data_type    "WHO2016" (default) or "PHMRC"
#     input        the records to code. WHO2016: ID, then InterVA-5's 353 indicators, coded
#                  y / n / . — PHMRC: ID, then the PHMRC questionnaire's own columns
#     train        PHMRC only: the training records, ID, the cause column, then the same
#                  questionnaire columns. openVA converts train and test together, so the
#                  thresholds come from the training records
#     cause_column PHMRC only: the name of the cause column in `train`
#     phmrc_type   PHMRC only: "adult", "child" or "neonate"
#     cutoff       PHMRC only: "default", PHMRC's published thresholds. codeVA's own
#                  `convert.type` does not reach ConvertData.phmrc — that function's parameter is
#                  `cutoff`, so convert.type falls into `...` — which is why this is passed by name.
#                  convert.type itself goes to insilico.train / interVA_train as `type`, the
#                  letter-grade conversion of the learned probbase; pinned below to "quantile"
#     output_dir   folder for the files below
#     java_heap    InSilicoVA's Java heap, e.g. "4g"; applied before the JVM starts (see below)
#     interva5     {"hiv": "h"|"l"|"v", "malaria": "h"|"l"|"v", "seed"}
#     insilicova   {"nsim", "burnin", "thin", "seed", "conv_csmf", "auto_length"}
#                  `seed` seeds R's generator for either model, and is also given to InSilicoVA's
#                  Java sampler; on PHMRC input both models draw from R's generator (see below)
#
# auto_length is openVA's own default and is used on PHMRC input, where no fixed chain length
# converges on every fold. InSilicoVA then doubles the chain at most twice, continuing from the
# last state, and stops; if it still has not converged it only prints a message, so the check
# below still decides. Each doubling prints "Increase chain length", which this script counts to
# report the chain the fit actually used.
#
# On PHMRC input openVA trains: `model = "InterVA"` runs interVA_train, not the built-in knowledge
# base, so this mode is a fitted model and the caller must keep it inside one fold's training
# records (docs/decisions.md, phmrc-conventional-arms-train).
#
# Writes to output_dir:
#     probabilities.csv   ID, then one column per engine cause: getIndivProb(), full precision
#     dropped_ids.csv     ID of every input record the engine returned no probabilities for
#     r_session.json      versions, settings, convergence, counts, timing. No record ids
#
# Exit status 0 on success, 2 on an input or configuration error, 1 on an engine error.
# Convergence is reported, not enforced here: the Python side decides what a failed check means.
# The check is Heidelberger-Welch per cause above conv_csmf, with the stationarity p-values
# Holm-corrected across the causes tested in the fit (see the convergence block below).

suppressPackageStartupMessages(library(jsonlite))

fail <- function(...) {
  message("ERROR: ", ...)
  quit(save = "no", status = 2)
}

# rJava starts the JVM once per process and reads options(java.parameters) at that moment — and
# loading openVA loads InSilicoVA, whose package hook starts it. So the config is read and the heap
# set before openVA is loaded; insilico sets the same option to its own 1 GB default, but only if
# the JVM has not started yet. Every kept draw costs the sampler a probbase-sized block, so an
# unthinned 80,000-draw chain needs about 2.5 GB.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) fail("usage: Rscript run_openva.R <config.json>")
config <- fromJSON(args[[1]], simplifyVector = TRUE)
java_heap <- if (is.null(config$java_heap)) "1g" else config$java_heap
options(java.parameters = paste0("-Xmx", java_heap))

suppressPackageStartupMessages(library(openVA))

version_of <- function(package) {
  tryCatch(as.character(utils::packageVersion(package)), error = function(e) NA_character_)
}

java_version <- function() {
  tryCatch({
    rJava::.jinit()
    rJava::.jcall("java/lang/System", "S", "getProperty", "java.version")
  }, error = function(e) NA_character_)
}

for (key in c("model", "input", "output_dir")) {
  if (is.null(config[[key]])) fail("config.json lacks '", key, "'")
}
if (!config$model %in% c("InterVA5", "InSilicoVA")) {
  fail("model must be 'InterVA5' or 'InSilicoVA', got '", config$model, "'")
}
data_type <- if (is.null(config$data_type)) "WHO2016" else config$data_type
if (!data_type %in% c("WHO2016", "PHMRC")) {
  fail("data_type must be 'WHO2016' or 'PHMRC', got '", data_type, "'")
}
if (data_type == "PHMRC") {
  for (key in c("train", "cause_column", "phmrc_type", "cutoff")) {
    if (is.null(config[[key]])) fail("PHMRC input needs config.", key)
  }
  if (!file.exists(config$train)) fail("training file not found: ", config$train)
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
train <- NULL
if (data_type == "WHO2016") {
  values <- unique(unlist(data[-1], use.names = FALSE))
  unexpected <- setdiff(values, c("y", "n", "."))
  if (length(unexpected) > 0) {
    fail("the input has values other than y, n and '.': ",
         paste(head(unexpected, 5), collapse = ", "))
  }
} else {
  # The PHMRC questionnaire's own coding: numbers, words and blanks. openVA converts it, so this
  # script checks only the shape it needs — an ID column, the cause column, and no overlap in ids.
  train <- read.csv(
    config$train,
    colClasses = "character",
    check.names = FALSE,
    na.strings = character(0),
    encoding = "UTF-8"
  )
  if (ncol(train) < 3 || names(train)[1] != "ID") fail("the training file's first column must be 'ID'")
  if (anyDuplicated(train$ID)) fail("the training file has duplicate IDs")
  if (!config$cause_column %in% names(train)) {
    fail("the training file has no '", config$cause_column, "' column")
  }
  shared <- intersect(train$ID, data$ID)
  if (length(shared) > 0) {
    fail(length(shared), " record(s) are in both the training and the input file, first ",
         shared[[1]])
  }
  missing_columns <- setdiff(setdiff(names(data), "ID"), names(train))
  if (length(missing_columns) > 0) {
    fail("the training file lacks ", length(missing_columns), " column(s) the input has, first ",
         missing_columns[[1]])
  }
  if (any(is.na(train[[config$cause_column]]) | train[[config$cause_column]] == "")) {
    fail("every training record needs a cause")
  }
}

# codeVA() keeps its arguments as expressions (match.call) and evaluates them later, so every
# argument is passed as a value through do.call(). This is what makes `seed` reach InSilicoVA's
# Java sampler; set.seed() does not.
arguments <- list(data = data, data.type = data_type, write = FALSE)
if (data_type == "PHMRC") {
  arguments <- c(arguments, list(
    data.train = train,
    causes.train = config$cause_column,
    phmrc.type = config$phmrc_type,
    # Through codeVA's `...` into ConvertData.phmrc, whose parameter this is.
    cutoff = config$cutoff,
    # To insilico.train / interVA_train as `type`: openVA's default and its published example.
    convert.type = "quantile"
  ))
}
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
  auto_length <- isTRUE(settings$auto_length)
  arguments <- c(arguments, list(
    model = "InSilicoVA",
    Nsim = as.integer(settings$nsim),
    burnin = as.integer(settings$burnin),
    thin = as.integer(settings$thin),
    seed = as.integer(settings$seed),
    conv.csmf = as.numeric(settings$conv_csmf),
    auto.length = auto_length,
    java_option = paste0("-Xmx", java_heap)
  ))
}

# R's generator is seeded for both models. InSilicoVA's `seed` reaches the Java sampler
# (insilico.fit passes it to InsilicoSampler2.Fit), but on PHMRC input both models' R code draws
# from R's generator too — InSilicoVA before the sampler starts, InterVA inside interVA_train — and
# nothing seeds that. Measured 2026-09-28: the same fit twice, same inputs, same settings — every
# record's probabilities differed (InSilicoVA: 53 of 723 top causes changed; InterVA: 16 of 904);
# with set.seed() first, identical. On WHO 2016 input InterVA draws nothing and the seed is inert.
if (is.null(settings$seed)) fail(config$model, " settings need a seed")
set.seed(as.integer(settings$seed))
warnings_seen <- 0L
extensions <- 0L
started <- Sys.time()
fit <- tryCatch(
  withCallingHandlers(
    do.call(codeVA, arguments),
    warning = function(w) {
      warnings_seen <<- warnings_seen + 1L
      message("WARNING: ", conditionMessage(w))
      invokeRestart("muffleWarning")
    },
    # Each doubling under auto.length announces itself. Counted, not muffled: the log keeps it.
    message = function(m) {
      if (grepl("Increase chain length", conditionMessage(m), fixed = TRUE)) {
        extensions <<- extensions + 1L
      }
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
  # Heidelberger-Welch on each cause whose mean CSMF is above conv_csmf, exactly as
  # InSilicoVA::csmf.diag(test = "heidel") selects and tests them — the chain is fit$csmf with the
  # external causes dropped, the causes are those whose mean is above the threshold, and the test
  # is coda::heidel.diag at its defaults (p-value 0.05, half-width within 10% of the mean). It is
  # written out here rather than called, because the correction below needs one thing csmf.diag
  # does not return: heidel.diag withholds the half-width (NA) for a cause whose own stationarity
  # test failed, and a cause the correction rescues still needs its half-width judged.
  conv_csmf <- as.numeric(settings$conv_csmf)
  chain <- fit$csmf
  if (isTRUE(fit$external)) chain <- chain[, -fit$external.causes, drop = FALSE]
  tested <- which(colMeans(chain) > conv_csmf)
  one <- coda::mcmc(chain[, tested, drop = FALSE])
  diag <- as.matrix(coda::heidel.diag(one))
  if (ncol(diag) < 6) {
    message("ERROR: heidel.diag returned ", paste(dim(diag), collapse = "x"), ", not a cause table")
    quit(save = "no", status = 1)
  }
  # heidel.diag's columns are stest, start, pvalue, htest, mean, halfwidth.
  #
  # Stationarity is decided after Holm across the causes tested in this fit, on the p-values
  # heidel.diag reports (docs/decisions.md, insilicova-convergence, addendum of 2026-09-28).
  # heidel.diag's own verdict (stest) tests every cause at 0.05 and a fit fails on any one, which
  # over 16-22 causes and 31 fits is an uncorrected multiple test: measured on PHMRC, the half-width
  # test never came near its limit while the same fold failed on a different cause each time. A
  # cause that heidel.diag passes still passes here (its p-value is at least 0.05, and Holm never
  # lowers one). A cause with no p-value fails. The half-width test is unchanged.
  stationarity_alpha <- 0.05
  halfwidth_eps <- 0.1
  pvalues <- suppressWarnings(as.numeric(diag[, 3]))
  adjusted <- stats::p.adjust(pvalues, method = "holm")
  stationary <- !is.na(adjusted) & adjusted >= stationarity_alpha
  means <- suppressWarnings(as.numeric(diag[, 5]))
  halfwidths <- suppressWarnings(as.numeric(diag[, 6]))
  halfwidth_ok <- diag[, 4] %in% 1
  # For a cause heidel.diag gave up on (stest 0) but the correction keeps, judge the half-width
  # as heidel.diag would have: on the last window it tried, which starts at the last of
  # seq(start, end / 2, by = niter / 10), with coda's own spectral estimate. Its p-value in the
  # table is from that same window, so the two tests read the same draws.
  rescued <- which(!(diag[, 1] %in% 1) & stationary)
  if (length(rescued) > 0) {
    starts <- seq(from = stats::start(one), to = stats::end(one) / 2, by = coda::niter(one) / 10)
    for (j in rescued) {
      y <- stats::window(one[, j, drop = TRUE], start = starts[length(starts)])
      s0 <- coda::spectrum0.ar(y)$spec
      means[j] <- mean(y)
      halfwidths[j] <- 1.96 * sqrt(s0 / coda::niter(y))
      halfwidth_ok[j] <- !is.na(halfwidths[j]) && abs(halfwidths[j] / means[j]) <= halfwidth_eps
    }
  }
  passed <- stationary & halfwidth_ok
  # The whole table, per cause, so a failure says which of the two tests failed and by how much.
  # Cause names only — no record is in it.
  column <- function(values) lapply(values, function(v) if (is.na(v)) NULL else v)
  start <- column(suppressWarnings(as.numeric(diag[, 2])))
  causes <- lapply(seq_len(nrow(diag)), function(i) list(
    cause = rownames(diag)[i],
    stationary = stationary[[i]],
    stationary_uncorrected = diag[i, 1] %in% 1,
    start = start[[i]],
    pvalue = column(pvalues)[[i]],
    pvalue_adjusted = column(adjusted)[[i]],
    halfwidth_passed = halfwidth_ok[[i]],
    halfwidth_rescued = i %in% rescued,
    mean = column(means)[[i]],
    halfwidth = column(halfwidths)[[i]]
  ))
  convergence <- list(
    test = "heidel",
    stationarity = list(correction = "holm", alpha = stationarity_alpha),
    halfwidth = list(eps = halfwidth_eps),
    conv_csmf = as.numeric(settings$conv_csmf),
    causes_tested = nrow(diag),
    causes_failed = as.list(rownames(diag)[!passed]),
    causes_failed_uncorrected = as.list(rownames(diag)[!(diag[, 1] %in% 1 & halfwidth_ok)]),
    causes = causes,
    converged = nrow(diag) > 0 && all(passed),
    auto_length = auto_length,
    # InSilicoVA doubles the chain each time, from the last state, at most twice.
    chain_extensions = extensions,
    nsim_requested = as.integer(settings$nsim),
    nsim_effective = as.integer(settings$nsim) * bitwShiftL(1L, extensions)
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
  data_type = data_type,
  phmrc = if (data_type == "PHMRC") list(
    phmrc_type = config$phmrc_type,
    cutoff = config$cutoff,
    convert_type = "quantile",
    cause_column = config$cause_column,
    training_records = nrow(train),
    training_causes = length(unique(train[[config$cause_column]]))
  ) else NULL,
  settings = settings,
  java_heap = java_heap,
  java_heap_mb = tryCatch(
    round(rJava::.jcall("java/lang/Runtime", "Ljava/lang/Runtime;", "getRuntime")$maxMemory() / 1048576),
    error = function(e) NA
  ),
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
