# AI for Verbal Autopsy

Multi-modal (structured + narrative) cause-of-death assignment for verbal autopsy data,
built as a pre-registered A1–A7 ablation behind a single evaluation harness.

Purdue MSAI capstone; openVA team (OSU) advising.
All language is *agreement*, never *accuracy* — the reference standard is physician coding,
itself ~45% chance-corrected concordant with clinical gold standards.

## Status: M2 — folds

What exists:

- `va/contract.py` — the output contract every arm emits, and its validator
- `va/labels.py` — hash-pinned label spaces
- `va/pipelines/base.py` — the plugin interface, `Capabilities`, and the A6/A7 guard
- `va/pipelines/null.py` — the two null pipelines (the arms that must lose)
- `va/metrics/` — agreement, CSMF accuracy, CCCSMF, calibration, and the comparison layer
  (paired bootstrap, Holm–Bonferroni, the three-way H1 rule)
- `va/policy.py` — the single abstention policy; the 0.4 cutoff lives here, not in an engine
- `va/folds.py` — cause-stratified, group-aware, nested fold construction, hashed
- `va/ingest.py` — the one loader every pipeline reads the data file through; labels are the
  physician causes of reviewed deaths, never Undetermined ones (HARNESS.md §8)
- `va/cv.py` — the cross-validation runner: outer-fold, out-of-fold and holdout sets, with the
  fold boundaries checked
- `va/store.py` — prediction sets on disk, outside the repository
- `va/score.py` — scoring in both runs, the comparator pick, and the H1 and H5 decisions
- `va/classifiers.py` — the four-family classifier selector P3 and P4.1 share: random search,
  selected inside each fold
- `va/embeddings.py` — frozen e5-large-v2 narrative embeddings, cached outside the repository
- `va/pipelines/openva_base.py` — what P1 and P2 share: the cause map, and one engine run
  sliced into the folds
- `va/pipelines/p1_openva.py` and `va/pipelines/p2_insilicova.py` — P1 (InterVA-5) and P2
  (InSilicoVA), mapped to the study's causes
- `va/pipelines/p3_structured.py` — P3, the supervised baseline on the coded responses
- `va/pipelines/p4_1_embedding.py` — P4.1, frozen embeddings plus the selected classifier
- `va/features.py` and `va/explain.py` — the coded responses as indicators, and what a fit
  leaned on: grouped permutation importance and McFadden's pseudo-R²
- `va/report.py` and `va/site.py` — run summaries (aggregates only) and the run viewer, a web
  page locked with a code ([docs/run-viewer.md](docs/run-viewer.md))
- `va/convert/who2016.py` — the WHO 2012 answers converted to the WHO 2016 indicators P1 and P2
  read, with pyCrossVA's pinned mapping ([docs/who2016-conversion.md](docs/who2016-conversion.md))
- `label_spaces/study34.yaml` — the study's 34 causes (Table 3), unverified
- `cause_maps/who2016_to_study34.yaml` — the 61 WHO 2016 causes to the study's 34, for
  both P1 and P2, from the anchor study's S1 and S3 tables
  ([docs/cause-maps.md](docs/cause-maps.md))
- `engines/openva/` and `va/engines/openva.py` — the openVA engine behind P1/P2: a Docker image
  and a config-driven R script, with the seed passed to InSilicoVA and a convergence check
  ([docs/openva-engine.md](docs/openva-engine.md)). Tested with a stand-in for `docker`; the
  image itself is not yet smoke-tested
- data policy enforced by a pre-commit hook and a CI job

Next: **M3** — the P1 and P2 pipeline classes over the engine output, the map from the engines'
causes to `study34`, and `va run p1` / `va run p2`.

## Layout

```
data/            fold files and small synthetic fixtures; everything else excluded
docs/
engines/openva/  the openVA engine image and R scripts behind P1/P2 (docs/openva-engine.md)
cause_maps/      one engine's causes to a label space's — hash-pinned
label_spaces/    cause lists — hash-pinned
results/         run outputs. Gitignored: a prediction set is record-level data
scripts/
src/va/          the package. `src/` is a build-layout directory and is never imported
  contract.py    the output contract and its validator
  labels.py      hash-pinned label spaces
  population.py  the study population: adults 15+, and the anchor study's age bands
  folds.py       cause-stratified, group-aware, nested fold construction
  ingest.py      the one data-file loader, and what counts as a label
  cv.py          the cross-validation runner
  store.py       prediction sets on disk, outside the repository
  score.py       scoring, the comparator pick, and the H1 and H5 decisions
  classifiers.py the classifier selector P3 and P4.1 share
  features.py    the coded responses as indicator columns
  explain.py     permutation importance and pseudo-R², measured on held-out folds
  embeddings.py  frozen narrative embeddings and their cache
  convert/       who2016.py: WHO 2012 answers to the WHO 2016 indicators P1 and P2 read
  engines/       openva.py: builds and runs the openVA engine image, reads its output
  paths.py       refuses record-level output inside the repository
  policy.py      the single abstention policy
  report.py      run summaries: aggregates only
  site.py        the run viewer: the page (site_page.html) and the encrypted summaries
  cli.py
  metrics/       csmf, agreement, calibration, inference
  synth/         stand-in generators: the format twin (docs/stand-ins/format-twin.md)
  pipelines/     base.py, null.py, openva_base.py, p1_openva.py, p2_insilicova.py,
                 p3_structured.py, p4_1_embedding.py — one file per arm
tests/
```

`engines/openva/` holds the Dockerfile and R scripts behind P1/P2. It is separate because it
is not Python and is built and hashed on its own; the pipeline files will be small classes over
its output.

One directory will appear when it has something in it, rather than as an empty placeholder:

- `prompts/` — P5 and P6.2 prompt files. `prompt_hash` is a provenance field, so a prompt
  must be hashable independently of the code that sends it.

**One file per arm, not one directory.** Seven arms are not seven codebases (see below). An
arm is a class declaring `Capabilities` and implementing `predict`, on the order of 100-250
lines. A directory per arm invites each one to grow its own thresholding, its own metric
call and its own idea of what a probability vector is — which is the drift the harness
exists to prevent.

## Setup

```bash
uv sync --extra dev             # add --extra classifiers --extra embed to run P4.1; --extra openva for P1/P2
# P1/P2 also need Docker Desktop: va openva build, then va openva smoke (docs/openva-engine.md)
./scripts/install-hooks.sh    # once per clone; git does not transfer hooks
uv run pytest
uv run va selfcheck
uv run va folds show <path>/folds_v1.csv       # once a fold file exists
uv run va embed download                       # P4.1's embedder, about 1.34 GB, once
uv run va run p4.1 --data <data file> --label-space study34 --folds <file> --results <folder>
uv run va site build --data <data file> --label-space study34 --folds <file> --results <folder> --out <folder>
```

`va site build` needs Node.js 18 or newer; see [docs/run-viewer.md](docs/run-viewer.md).

The project needs Python 3.12 or newer.

`install-hooks.sh` is not optional. It installs the data guard described in
[DATA_POLICY.md](DATA_POLICY.md): record-level VA data never enters git history.

## Reading order

| Document | What it settles |
|---|---|
| [HARNESS.md](HARNESS.md) | The output contract, evaluation tiers, folds, abstention policy, metrics, hypotheses and decision rules, reproducibility |
| [docs/running.md](docs/running.md) | **What to type to run each arm**, how long it takes, how to see the result, and what to do when it fails |
| [docs/decisions.md](docs/decisions.md) | The decision register: what was decided, when, why, and what it replaced |
| [docs/pipelines.md](docs/pipelines.md) | The P1–P7 table, the A6/A7 boundary, and the five pre-registration decisions with their reasoning |
| [DATA_POLICY.md](DATA_POLICY.md) | What may be committed, and what enforces it |
| [docs/data.md](docs/data.md) | The study population (adults 15+), the stand-in datasets, and how each was built |
| [docs/run-viewer.md](docs/run-viewer.md) | The run viewer: what it shows, how to build and publish it, and its limits |
| [docs/cause-maps.md](docs/cause-maps.md) | How an engine's causes become the study's, and the one map P1 uses |
| [docs/who2016-conversion.md](docs/who2016-conversion.md) | The WHO 2012 → WHO 2016 conversion for P1 and P2: rules, pinned inputs, what it loses, verification status |
| [docs/openva-engine.md](docs/openva-engine.md) | The openVA engine for P1 and P2: build, smoke test, run, output, seed, convergence, versions, licence, Windows and macOS |

## The one design idea

Seven arms are not seven codebases. They are plugins that declare what they are —

```python
Capabilities(trains=False, is_conventional=True, consumes=frozenset({"structured"}))
```

— and the harness reads that declaration. `trains=False` is why an untrained arm needs no
out-of-fold treatment: a model that never saw a label cannot leak. `is_conventional=True` is what
makes the A6/A7 boundary mechanical instead of a convention someone remembers.

The declaration belongs to the arm *and its data*. P1 and P2 are untrained on WHO-instrument data,
where InterVA-5's built-in knowledge base needs no labels. On PHMRC data openVA has no such mode —
its PHMRC path fits `interVA_train` on training records — so there they declare `trains=True` and
the runner fits them inside every fold, out-of-fold sets included. They stay conventional: nothing
is tuned and no configuration is selected (docs/decisions.md, `phmrc-conventional-arms-train`).

## Closed, and now binding

The five decisions that blocked pre-registration were taken on 2026-09-05. The operative
rules are in [HARNESS.md §6](HARNESS.md#6-hypotheses-and-decision-rules); the reasoning is in
[docs/pipelines.md](docs/pipelines.md#decisions-taken--2026-09-05).

| Decision | Choice |
|---|---|
| Which A6 variant is primary | Both. H1 family corrected with Holm–Bonferroni at a family-wise 0.05, two-sided; 97.5% intervals |
| H1 margin | 3 percentage points of individual-level agreement (Chu 2025) |
| A6 selection metric | Individual-level agreement picks each variant's configuration inside each outer fold, subject to a 5-point CSMF constraint (H5: 97.5% interval) |
| P1/P2 knowledge base | Built-in, following the anchor study |
| P4.2 search cap | 4 configurations compared on one inner split per outer fold; the chosen one fit on all 5 inner folds, with a fixed epoch count, for out-of-fold predictions; the same search once more on all non-holdout records for the holdout model; 55 fits (2 configurations and 43 fits if the timing gate fires) |

None of these may be revisited after the first confirmatory run. The diff that closed them
is the audit trail.

Still open, and not ours to close: the 876/236 labelled-*n* arithmetic (the data partner), and the
processing-environment ruling that decides whether a hosted LLM backend is in the design
space at all.

The shipped 34-cause label space `phmrc_adult_gs34` is verified (v0.2.0, 2026-09-27): its names
were read off IHME's published adult file, which corrected one of them. To check it again, on
this or another release:

```bash
uv run va labels verify phmrc_adult_gs34 --data <path-to-IHME-csv> --column gs_text34
```

The column is `gs_text34` in the 2013 GHDx release and `gs_reporting` in the 2020 IMMCMC one.
The file is read as `latin-1`, which the IMMCMC codebook needs; pass `--encoding` for
anything else. A UTF-8 byte-order mark on the header is handled.


## Pipeline workflow extension

`va workflow plan`, `va workflow run`, and `va workflow status` orchestrate the existing
P1/P2/P3/P4.1 evaluation commands with per-stage logs and durable status. An optional
`va workflow chat` adds a bounded ReAct tool loop. See [docs/workflow-cli.md](docs/workflow-cli.md)
for setup, privacy boundaries, examples, and the distinction from saved-model inference.

`va model fit-p3` exports a fitted P3 model; `va predict` applies it to new unlabelled
records without refitting. Install the `classifiers` and `deploy` extras; see the same guide
for the model artifact format, output schema and remaining validation requirements.

## License

MIT; see [LICENSE](LICENSE). The licence covers this repository's code and documentation, not
the PHMRC data or the models and services it calls, which keep their own terms.
