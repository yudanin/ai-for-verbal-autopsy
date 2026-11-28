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

**A small image** (D13: everything but the e5 weights; about 1.5 GB to download, to be
measured), published to GitHub's container registry (D15), one for amd64 (Windows) and arm64 (Apple Silicon): Python with the `va`
package and the CPU-only builds of its libraries, Node with the built UI, and the P3 and P6.1.3
packages (classifiers, combiner, prompt: a few MB). No R: the tool converts nothing. No CUDA: the
standard Linux PyTorch package brings about 4 GB of GPU libraries the tool does not use.

**e5 is downloaded on first use** (D13). The first P6.1.3 run fetches `intfloat/e5-large-v2` at
the pinned revision `f169b11e22de13617baa190a028a32f3493550b6` (`model.safetensors`, 1.3 GB, plus
its tokenizer and configuration files) into `/work/cache/`, checks every file's SHA-256 against
the package, and refuses to run if any differs. Later runs use the cached copy, offline for this
step. P6.1.3 needs the internet anyway, for Claude. e5 is never converted to 16-bit or ONNX: the
embeddings would change and the package would no longer reproduce its stored holdout predictions.

**Sizes** (measured where marked, otherwise estimates):

| Part | Size | Where |
|---|---|---|
| Python base, numpy, scipy, scikit-learn, XGBoost (CPU build), `va` | about 350 MB | image |
| Node runtime and the built UI | about 150-250 MB | image |
| P3 and P6.1.3 packages | a few MB | image |
| PyTorch, CPU-only build | about 0.6-0.8 GB (583 MB measured for the Mac build) | image (D14) |
| transformers, sentence-transformers | about 120 MB | image |
| e5-large-v2 weights | 1.3 GB (measured) | `/work/cache/`, first P6.1.3 run |

It starts with `docker run --rm -p 127.0.0.1:3000:3000 -v <folder>:/work <image>`, where `/work`
holds `runs/`, `cache/` and any added `models/`. The explainer chat and `va workflow chat`, which
call Claude, are left out of this image.

## 9a. Development and manual testing without reinstalling

Michael tests by hand and asks for changes, so a change must not mean a new install or a new
download (D17).

**Dev container** (`docker compose -f compose.dev.yaml up`), used while the tool is being built:

| What | Where it lives | After a code change |
|---|---|---|
| Python code (`src/`) | the repository, mounted into the container | next run picks it up (each run is a new Python process) |
| UI code (`va-csv-explainer/`) | the repository, mounted; Next.js dev server | the page reloads by itself |
| Python libraries, `node_modules` | Docker volumes, built once | nothing; rebuilt only when `pyproject.toml`, `uv.lock` or `package-lock.json` change |
| e5 weights, model packages, results | the `va-tool` work folder, mounted | nothing; kept |

It runs Node 22 and the image's Python, so this Mac's Node 20 does not matter, and `node_modules`
stays out of the Google Drive folder.

**Release image**: layers ordered from least to most often changed: base system, Python
libraries, Node libraries, model packages, then the code. A new version pulled from the registry
downloads only the layers that changed: a code fix is a few MB, not the whole image. e5, results
and added packages are in the user's work folder and are never downloaded again.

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
| D13 | A small image; e5 is downloaded on first use of P6.1.3 |
| D14 | PyTorch (CPU build) is in the image |
| D15 | Users get the image from GitHub's container registry |
| D16 | The start scripts `start-va-tool.command` (Mac) and `start-va-tool.bat` (Windows) are shipped |
| D17 | Changes during testing need no reinstall or new download: a dev container with the code mounted, and a release image whose updates download only the changed layers |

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

## 15. Facts for the install guide and the user guide

Kept here so both guides can be written from one place. Each fact is to be checked on a real Mac
and a real Windows PC before it goes into a guide (acceptance test 8).

**Install guide**

| Topic | Mac | Windows |
|---|---|---|
| Computer | macOS on Apple Silicon or Intel | Windows 10 or 11, 64-bit; virtualization on in the BIOS (usually already on) |
| Memory and disk | 16 GB RAM; about 4 GB free disk (image, e5, results) | the same |
| Before Docker | nothing | WSL 2: `wsl --install` in an administrator PowerShell, then restart |
| Docker | Docker Desktop for Mac (admin rights) | Docker Desktop for Windows, WSL 2 back end (admin rights) |
| Docker memory | Docker Desktop settings, Resources: at least 8 GB | WSL 2 takes up to half the RAM by default: enough with 16 GB |
| Start script | `start-va-tool.command`; the first time, right-click, Open (unsigned script) | `start-va-tool.bat`; SmartScreen may ask once |
| Results folder | `~/va-tool` | `%USERPROFILE%\va-tool` |
| Command without the script | `docker run --rm -p 127.0.0.1:3000:3000 -v "$HOME/va-tool:/work" <image>` | PowerShell: `-v "${env:USERPROFILE}\va-tool:/work"` |

- First start: the start script pulls the image from GitHub's container registry (about 1.5 GB, to
  be measured; a sign-in is needed if the package is private). The first P6.1.3 run
  also downloads e5 (1.3 GB) into the results folder's `cache/`; it is checked and kept.
- Admin rights are needed only for WSL and Docker. Using, updating and adding model packages need
  none.
- Docker Desktop's licence: free for personal use, education, and organisations under 250 staff and
  $10M revenue; larger organisations need a paid plan, or a free alternative that runs the same
  image (Rancher Desktop or Podman Desktop; one of them to be tested).
- Update: the start script pulls the newest image version from the registry. Results and the e5
  cache stay.
- Uninstall: remove the image in Docker Desktop; delete the `va-tool` folder to remove results.

**User guide**

- Start Docker Desktop, then the start script; the page opens at `http://127.0.0.1:3000`. It is
  reachable from this computer only.
- Choose a pipeline: P3 (offline, free) or P6.1.3 (needs a Claude key and the internet; about 2
  cents a death with the batch API, about 4 cents without; records are sent to Anthropic after a
  confirmation).
- Download the template (header-only CSVs and data dictionaries) and fill one row per death in the
  exact layout: P3 needs the main file, P6.1.3 the main file and the raw-answers file.
- Upload, read the check report (refused files and records and the reasons), confirm, run.
- Results: the list of runs (past runs too), a run's summary and table, each death's page with the
  assigned cause or "Undetermined" (top probability below 0.4), the top 3 causes, and the
  interpretation. Downloads: predictions, interpretation, report, manifest.
- A failed Claude call: that death has no result; the page shows the error Claude returned.
- The key is kept only while the tool runs and is never saved.
- Adding a model package: Models page, add the folder; the tool checks it before listing it.
- What the results are for: surveillance and research, not certifying an individual death.
  Agreement with the PHMRC reference on the outer folds: P3 0.487, P6.1.3 0.588.

**Settled for the guides:** PyTorch is in the image (D14); the image comes from GitHub's
container registry (D15); the two start scripts are shipped (D16). Still to decide: whether the
registry package is public or needs a sign-in.

## 16. Implementation status and deviations

Built on branch `tool/inference-cli` (2026-11-27). Where the build departs from the sections above:

| Topic | Design | As built, and why |
|---|---|---|
| Processes (§4) | one process per component | `va/worker.py`. Needed in practice: XGBoost and torch in one process deadlock (two OpenMP runtimes); the first P6.1.3 export hung that way |
| Release check (§4) | refit reproduces the stored holdout predictions | P3: difference 0. P6.1.3: part 1, every refit difference 0; part 2, end to end through the live e5: largest difference 4.5e-7, no top cause changed in 1,131 records. e5's last bits change with the batch mix, so part 2 has a tolerance (1e-4, no top cause changed; Michael to confirm) |
| R3 (§3) | at least 3 content words for P6.1.3 | the check is built; its counter needs the training rule's Porter stemmer (NLTK, not a dependency yet). Until then the P6.1.3 package asks for no minimum |
| Site (§3) | not read | read for P6.1.3 (P6.2.2's prompt names the site), limited to the six PHMRC sites (D11); not read for P3 |
| Dev mode (§9a) | a dev container with the code mounted | `scripts/tool_dev.sh` in a terminal: the repository's own .venv, the UI copied out of Google Drive and kept in step every 2 seconds. Google Drive's folder cannot be read by a container or by the desktop app's own processes |
| PyTorch in the image (§9) | CPU build | installed from PyTorch's CPU index; it reports `2.14.0+cpu`, so the embedder compares releases |
| Failed Claude call (§5) | no result, the error | as designed; the error now carries the service's request id |
| The image (§10, test 8) | built and run on Mac and Windows | not built yet: needs Docker's VM (Colima) started and buildx installed on this Mac, and a Windows PC |

Guides and cards: `docs/tool/install-guide.md`, `docs/tool/user-guide.md`, `docs/tool/model-card-P3.md`,
`docs/tool/model-card-P6.1.3.md`. Acceptance tests on real data: `tests/test_acceptance_phmrc.py`
(run with `VA_PHMRC_DIR` and `VA_PACKAGES` set).
