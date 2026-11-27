# Inference tool: design

**Status:** draft for Michael's approval. Nothing here is built yet. It builds on PR #16
(`feature/pipeline-runner-cli`: the local UI, `va model fit-p3`, `va predict`) after that PR is
rebased onto `main` (section 12).

## 1. What the tool does

A user runs the tool in a container on a Mac or a Windows PC and opens a local web page. They
choose a pipeline, download its template, and upload adult verbal autopsies in that template's
layout, the exact layout of the training files. The tool checks the files against that layout,
then predicts a cause for each death
or abstains. It explains each prediction and saves the results. The user sees the results on the
page, now and in later sessions.

Not in scope: training or evaluating models in the UI (the harness does that), WHO 2012 or other
instruments, child and neonatal deaths, hosting for more than one user.

## 2. Pipelines offered

| | P3 | P6.1.3 |
|---|---|---|
| What it is | XGBoost on the coded questionnaire | Learned fusion: P3 + P4.1 (e5-large-v2 embeddings of the narrative, with a classifier) + P6.2.2 (Claude Opus 5.5 reading the raw questionnaire and the narrative), combined by penalised multinomial regression |
| Runs | CPU only, offline | CPU, plus one Claude call per death |
| Input files (section 3) | the main file | the main file and the raw-answers file |
| Needs from the user | nothing else | their Claude key, and a confirmation that the files may be sent to Anthropic |
| Cost | none | about 2 cents a death with the batch API, about 4 cents without (estimated from the P6.2.2 run) |
| Results (PHMRC outer folds) | agreement 0.487 | agreement 0.588 |

Each pipeline is a **model package** (section 4), so further pipelines are added by loading a
package, not by changing the tool.

## 3. Input, templates and verification

**The input is the exact layout of the training files** (D9). The tool converts nothing: the user
supplies files with the same columns, in the same order, with the same coding as the files the
models were trained on.

| File | Training file it copies | Columns | Needed by |
|---|---|---|---|
| Main file | `phmrc_harness.csv` | 176: `sid`, `study`, `site`, `module`, `physician_reviewed`, `physician_cause`, `year`, `sex`, `age_years`, the 166 questions coded `yes` / `no` / `dk` / blank, `narrative` last | P3 and P6.1.3 |
| Raw-answers file | `phmrc_raw_questionnaire.csv` | 163: `sid`, then the 162 a1-a5 answers as given (110 yes/no, 29 numbers, 19 categories, 4 short texts) | P6.1.3 only: P6.2.2 reads these answers, which the 0/1 questions cannot rebuild |

`physician_reviewed` and `physician_cause` stay in the layout so the file is exactly the training
layout. For prediction they may be blank, and they are never read (PR #16's `for_inference`).
`site` and `year` are in the layout but are not model inputs (`va/features.py` reads the questions,
sex and age band only), so any value is accepted there.

**Templates** (D10). For each pipeline, the tool offers a download of:

- a header-only CSV for each file the pipeline needs (no records), written from the package's
  stored schema, so the template always matches the model it is used with;
- the data dictionary for each file: column, question, type, allowed values or unit. These come from
  the training codebooks (`phmrc_harness_codebook.csv`, `phmrc_raw_codebook.csv`), which are built
  from the public GHDx codebook;
- a one-page "how to fill it in": one row per death, the coding, which columns may be blank.

The templates are generated at run time from the package and never committed (the data guard
blocks `.csv`). Getting raw PHMRC data into this layout is the user's step, done before using the
tool. For PHMRC, the export scripts in the Drive pack (`harness_export/`) do it.

**Checks, in order.** File-level failures stop the run before any model or Claude call.
Record-level failures exclude that record and give the reason, and the other records go on.

| # | Check | On failure |
|---|---|---|
| F1 | Each file parses as CSV (UTF-8), with a header, at least one row, no duplicate column names | file refused |
| F2 | The header equals the template's header exactly: same names, same order, nothing missing, nothing extra. Missing, extra and misplaced columns are named | file refused |
| F3 | `sid` filled and unique in each file; for P6.1.3, both files hold the same `sid`s | file refused |
| F4 | `study` = `phmrc` and `module` = `adult` in every row | file refused |
| F5 | Each column's values fit the training coding: `sex` within {male, female, blank}; `age_years` a number; questions within {yes, no, dk, blank}; raw yes/no, number, category and text columns as the raw dictionary gives them, numbers within the range seen in training, categories within the values seen in training. Each failing column is reported with how many records fail, not with the values | file refused if every record fails a column; otherwise R1 |
| R1 | The record's own cells pass F5 | record excluded |
| R2 | Adult: `age_years` known and 15 or over, as in training | record excluded |
| R3 | For P6.1.3: the narrative has at least 3 content words, the rule that admitted training records | record excluded |
| C1 | The encoded questions equal the package's stored schema (PR #16's check, kept as a last guard) | file refused |

Before anything runs, the page shows a check report: what was read, what was refused and why, and
how many records will be predicted. For P6.1.3, the user then confirms sending those records to
Anthropic.

## 4. Model packages

A package is a **folder**. The user adds one in the UI. The tool copies it into the mounted `models/`
folder, checks it, and lists it as a pipeline choice.

**`package.yaml`:** name, format version, label space and its hash, input schema (each input
file's exact header and its hash, the allowed values and ranges F5 checks, and the data dictionary
the templates are written from), components (each with its kind, files and SHA-256),
the combiner and the order of its inputs, the abstention threshold, the metrics card (outer-fold
agreement, CSMF accuracy, ECE), provenance (data hash, fold scheme, code commit), requirements
(hosted service, GPU, memory).

**Component kinds.** One adapter per kind, with `load`, `predict` and `explain`:

| Kind | Used by | Files |
|---|---|---|
| `classifier` (XGBoost JSON, or scikit-learn in skops) | P3, P4.1's classifier | PR #16 for P3 |
| `embedder` | P4.1 | Hugging Face id and revision, with a checksum of the weights |
| `hosted-prompt` | P6.2.2 | provider, model id, prompt file and hash, effort, token budget, answer parsing |
| `combiner` | P6.1.x | soft vote, regression, random forest, XGBoost or MLP, input order |
| `lora-classifier` | later: P6.1.7 (E2B), P6.1.4 (P4.2) | base model and revision, adapter, classification layer |

**One process per component.** XGBoost and torch crash together on macOS (`va/classifiers.py`
refuses to fit XGBoost once torch is loaded), and importing `skops.io` loads torch wherever torch is
installed. So the tool runs the embedder (torch) and the classifiers in separate processes and
passes probabilities between them as files in the run folder.

**On load:** every hash, the label space, the schema and the library versions are checked. skops
loads only the types on its allow-list, and nothing is loaded with pickle. A failed check refuses
the package and says which check failed. Hashes catch damage, not tampering, so packages must come
from a trusted source.

**Making a package from a stored run:** `va model export --run <run> --out <folder>`. It refits the
run's final model with the run's own stored selections, on all non-holdout records, then checks that
the refit reproduces the run's stored holdout predictions. That check is the release test for every
package. For P6.1.3 it uses the stored P6.2.2 answers, so it needs no Claude calls. One smoke test
of the live Claude path follows, at no more than $2, with Michael's approval.

## 5. Running P6.1.3: Claude

- **Key:** typed into the page, held in server memory for the session, passed to the Python process
  as an environment variable. It is never written to disk, the job file, logs or the manifest. The
  image holds no key.
- **Frozen call:** the package fixes the model id, prompt, effort, token budget and parsing. The
  tool refuses any other model. If Anthropic retires the model, the package is marked unusable.
- **Calls:** live calls for small files, the batch API for large ones (the user sees the cost
  estimate and the expected wait before confirming). Every Claude answer is stored with the results,
  because a second call on the same death can give a different answer.
- **A failed call:** that death gets **no result**. The page and the results show an error
  message and the error Claude returned (type, HTTP status, message, request id). No fallback to P3.

## 6. Interpretation of each prediction

From the final pipeline and its components:

| Part | What is shown | How |
|---|---|---|
| Combiner (P6.1.3) | How much each input (P3, P4.1, Claude) adds to the score of the assigned cause and of the next two | Exact: the combiner is linear in its inputs, so its score splits into one term per input |
| Each component | Its top cause and probability, so agreement and disagreement between inputs are visible | Stored predictions of the run |
| P3 | The questions that moved its score for the assigned cause most | XGBoost's own contribution output: an exact split of the model's score, which describes the model, not the death |
| P4.1 | The narrative sentences whose removal changes the assigned cause's probability most | Each sentence removed in turn, the narrative embedded again, the classifier applied again |
| Claude | Its stated reason | Shown as what the model said, not as evidence of how it decided |

P3 run alone shows the P3 row only.

## 7. Saved results

One folder per run in the mounted `runs/` folder. It is record-level data, kept outside the
repository under the same rules as the input.

| File | Content |
|---|---|
| `check_report` | The section 3 report: what was read, ignored, refused, and why |
| `predictions.csv` | Per death: assigned cause or "Undetermined", top 3 causes with probabilities, the abstain flag, all 34 probabilities, or the error for a failed Claude call |
| `interpretation.csv` | Per death: the section 6 content |
| `claude_answers` | P6.1.3 only: each answer as returned |
| `report.html` | A batch summary and one readable page per death |
| `manifest` | Package name and hash, input file hash, code version, time, records checked/predicted/excluded/failed, whether data went to Anthropic, model id, calls, cost. Never the key |

## 8. The UI

- **New run:** choose a pipeline (from the loaded packages) → download its templates if needed →
  upload the file(s) → check report → (P6.1.3) key, cost estimate and the sharing confirmation →
  run with progress.
- **Results:** a list of every run in `runs/`, newest first: date, pipeline, file name, records
  predicted, abstained, excluded, failed, and whether data went to Anthropic. Open a run to see
  its summary, a table of deaths (filter by cause, abstained, failed), and each death's page with
  probabilities and interpretation. Download any file. Deleting a run asks for confirmation.
  Because the folder is mounted, results survive closing and restarting the container.
- **Models:** the loaded packages with their cards and template downloads; add a package.

The page binds to `127.0.0.1` only. PR #16's same-origin checks stay.

## 9. The container

One image for amd64 (Windows) and arm64 (Apple Silicon): Python with the `va` package, Node with
the UI, and the P3 and P6.1.3 packages and the e5 weights built in. No R: the tool converts nothing. It starts with
`docker run -p 127.0.0.1:3000:3000 -v <folder>:/work`, where `/work` holds `runs/` and any added
`models/`. The explainer chat and `va workflow chat`, which call Claude, are left out of this image.

## 10. Acceptance tests

1. The export check: each package's refit reproduces its run's stored holdout predictions.
2. Verification: the training files themselves pass; files with a missing, extra, renamed or
   moved column, a wrong coding, a duplicate id, `sid`s that differ between the two files, a child
   record, or a too-short narrative fail with the right message.
3. Templates: each downloaded template's header equals its training file's header, column for
   column, and its dictionary covers every column.
4. P3 end to end on a PHMRC file, no network.
5. P6.1.3 end to end with a test double for Claude, including a failed call (no result, error
   shown).
6. Results: a run appears in the list, opens, survives a container restart, and is deleted only
   after confirmation.
7. No key in any file the tool writes.
8. The image builds and runs on macOS (Apple Silicon) and Windows 11 with WSL.

## 11. Data handling

The input, results and Claude answers are record-level data: they stay in the mounted folder,
never in the repository (the data guard covers the repository). P6.1.3 sends records to Anthropic
only after the user confirms, and the manifest records that it did. PHMRC is public; other data
should be sent only where its owner allows it.

## 12. Order of work

0. Merges: #12 (retargeted to `main`), #14, #15; then #16 rebased onto `main` with its own
   data-guard change dropped; #13 and `chore/docker-va-csv-explainer` closed, since their files
   are already in #16.
1. Package format; the P3 adapter on the current P3; `va model export` with the release check.
2. Templates and input verification, with acceptance tests 2 and 3.
3. P4.1, the combiner and the `hosted-prompt` adapter; P6.1.3 package.
4. Interpretation.
5. UI: new run, results, models.
6. The image; acceptance tests 6-8.
7. The analyst manual.

## 13. Decisions (Michael)

| # | Decision |
|---|---|
| D1 | Two pipelines: P3, and P6.1.3 with the user's Claude key |
| D2 | New pipelines come as model packages, each a **folder** |
| D3 | The input must be in the PHMRC format the models were trained on, and is checked before any run |
| D9 | That format is the exact layout of the training files (no conversion in the tool) |
| D10 | The user downloads the template from the tool |
| D4 | Results, with interpretation, are saved and shown in the UI, including past runs |
| D5 | P3 explanation: XGBoost's contribution output |
| D6 | P4.1 narrative evidence: sentence deletion, embedded again on the CPU |
| D7 | Claude: live calls for small files, the batch API for large ones |
| D8 | A failed Claude call: no result, an error message, and the error Claude returned |

| D11 | A category value not seen in training: the record is refused (R1) |
| D12 | P6.1.3 uses the shared 0.4 abstention rule |

## 14. What is reused from PR #16

| PR #16 part | In the tool |
|---|---|
| `lib/pipeline.ts`: jobs, uploads, size limits, subprocess with fixed arguments and no shell, loopback and same-origin checks, private run folders, `job.json`, log tail, downloads | reused; extended with the new run steps and the results views |
| `app/pipeline` page and API routes | reused as the base of the New run page; the model-folder text box becomes a package chooser |
| `va/deployment.py`: skops with a type allow-list, XGBoost JSON, hashes and version checks, private writes, metadata written last, nothing inside the repository | reused as the P3 `classifier` adapter and the base of the package loader |
| `va predict` and `load_dataset(for_inference=True)` | reused; `predict` takes a package instead of a P3 folder |
| `ThresholdPolicy` (0.4) | reused unchanged |
| The UI Dockerfile (multi-stage Node build, non-root user) and the runner Dockerfile | merged into the one image of section 9 |
| `tests/test_deployment.py`, `lib/pipeline.test.mjs`, the `web-ui` CI job | reused and extended |
| `va model fit-p3` | replaced in the tool by `va model export`. `fit-p3` runs a new selection, whereas the package must be the stored run's own final model, checked against its holdout predictions. It can stay as a developer command |
| The `--explain` sentence | replaced by the interpretation of section 6 |
| `implementation_sha256` (the artifact refuses to load after any change to eight source files) | kept as information; loading checks the package format and adapter versions instead, so that a later fix in `ingest.py` does not lock out every package |
| Fit and evaluate in the UI, `va workflow`, the ReAct agent, the CSV explainer and its Claude chat | not in the tool image; they stay in the repository as developer features |
| The data-guard exception | taken from PR #15, which has the tests; #16's copy is dropped |
