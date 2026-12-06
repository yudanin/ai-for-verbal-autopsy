# Workflow CLI

`va workflow` runs the existing evaluation commands in order, with stage logs and a
manifest. It supports P1, P2, P3, and P4.1 on this branch. The existing commands and CSV
explainer are independent and do not need to be replaced.

## Install and preview

Use Python 3.12 or newer and the repository setup. For P3:

```bash
uv sync --extra dev --extra classifiers
uv run va workflow plan --data /data/records.csv --label-space rakai_study34 --folds /data/folds_v1.csv --out /data/workflows --arms p3
```

`plan` validates inputs and shows the exact stage arguments. It makes no output directories,
starts no models, and calls no hosted API. Paths with spaces are passed as individual arguments,
not interpolated into a shell. Output must be outside the repository, including for synthetic data.
Use local absolute paths appropriate to your machine; on Windows, quote paths containing spaces.

## Run selected arms

```bash
uv run va workflow run --data /data/records.csv --label-space rakai_study34 --folds /data/folds_v1.csv --out /data/workflows --arms p3 --jobs 1
uv run va workflow status /data/workflows/RUN_ID
uv run va workflow status /data/workflows/RUN_ID --json
```

The order is optional fold construction → selected arms in the supplied order → scoring.
Omit `--folds` to build a new five-outer/five-inner fold scheme using the existing registered
configuration; `--seed` only controls this new fold construction. Reuse the approved fold file
for comparisons. Do not regenerate folds for an established confirmatory run.

- `--arms p1 p2 p3 p4.1` selects multiple implemented arms.
- `--codebook PATH` enables the existing column-order checks.
- `--timeout SECONDS` limits each stage (exit 124 on timeout); default is no timeout.
- `--no-score` omits scoring. It does not turn evaluation into deployment inference.
- P1/P2 need the existing Docker openVA image and pinned conversion resources. Build and
  smoke-test it with `va openva build` / `va openva smoke` first. The workflow does not install
  Docker, download the engine image, or change its settings for you.
- P4.1 needs the `embed` extra and the pinned embedder downloaded with `va embed download`.
  Its per-workflow embedding cache is kept in that run's external directory.

Each invocation creates a unique directory; it never overwrites a prior run. The directory
contains `manifest.json`, numbered stage logs, `results/`, and any generated fold/engine/cache
files. The manifest pins input SHA-256 hashes, supplied fold metadata, label-space hash,
package version, timestamps, arguments, stage exit codes and durations. Model configuration
and fold provenance remain in the existing result store. Inputs must stay unchanged while
running; the manifest hashes are provenance, not a filesystem snapshot or lock.

A failed stage stops execution; remaining stages become `skipped`. The process exits nonzero
and leaves its manifest/logs for inspection. Ctrl+C records cancellation and returns 130.
On POSIX, timeout/cancellation stops the child process group; on Windows the direct child is
terminated, and engine/worker cleanup may need manual attention. If the launcher is killed
externally, status can remain `running`; check the process before rerunning. There is no
automatic retry/resume because a failed fit may have left partial artifacts. Rerun into a fresh
workflow directory after fixing the cause.

Logs can contain record identifiers or errors echoing input values. Keep the entire run folder
under the same access and retention policy as the input data. The runner creates private run
folders and logs on POSIX; check Windows ACLs separately. Never commit or upload these outputs.

## Optional ReAct agent

The optional terminal agent uses Claude tool calls to operate the same fixed workflow. It has
three tools: `plan_pipeline`, `run_pipeline`, and `get_run_status`. It cannot change paths or
arguments, read files/logs, execute shell text, or run an arbitrary model. One workflow execution
is allowed per session. The local CLI remains usable without an API key or network connection.

Set `ANTHROPIC_API_KEY` in your local environment and set `ANTHROPIC_MODEL` to a tool-capable
model available to your account; never put keys in the repository. Then:

```bash
uv run va workflow chat --data /data/records.csv --label-space rakai_study34 --folds /data/folds_v1.csv --out /data/workflows --arms p3 --allow-hosted-agent
```

Example terminal requests:

```text
va> Show the configured stages.
va> Run the configured pipeline.
va> Did every stage succeed?
va> quit
```

`--allow-hosted-agent` explicitly opts into sending typed chat and sanitized tool summaries
to Anthropic. Use this mode only where the project's processing-environment approval permits
hosted services. The agent does not receive data rows, narratives, identifiers, file paths,
per-record predictions, raw logs, or model artifacts through its tools. Text you type is sent
as typed: do not paste records, logs, paths or secrets. Chat is held in memory, not persisted by
this CLI; the provider's own retention terms still apply. Tests use a simulated API; no paid
provider calls are made during automated verification.

## What this does and does not deliver

This is a pipeline orchestration extension over the existing cross-validation harness. It
trains/selects models as the registered arms already do and scores their held-out predictions.
The evaluation workflow itself does not perform saved-model inference or add P5–P7 from
other branches. The separate P3 deployment commands below provide the saved-model path. P3's existing aggregate
`importance.json` and `selection.json` outputs are preserved. Assess the RHSP inference-tool deliverable against the separate deployment path below and its
validation in RHSP’s environment, rather than claiming completion from evaluation runs alone.

Tool-loop reference: [Claude client tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview).

## Saved model inference for new records

The separate P3 deployment path fits once and saves the estimator plus its feature schema:

```bash
uv sync --extra classifiers --extra deploy
uv run va model fit-p3 --data /data/training.csv --label-space rakai_study34 --folds /data/folds_v1.csv --out /data/models/p3-v1
uv run va predict --model /data/models/p3-v1 --data /data/new-records.csv --out /data/predictions/run-001 --explain
```

Model selection and refitting use only the approved non-holdout training records. The saved
artifact omits training records, narratives, record IDs and out-of-fold arrays. It includes the
ordered question schema, fitted feature mask, training-prior fallback, estimator, label space,
configuration and exact dependency versions. Use the same environment when loading it. Scikit-
learn estimators use skops with a fixed reviewed type allow-list (including sklearn's compiled
tree state), not pickle; XGBoost uses its native JSON format. Only load model directories from
approved sources. The estimator SHA-256 checks accidental corruption; it is not a signature
against an attacker who can replace both metadata and estimator.

`va predict` requires the existing input layout (`sid`, `site`, `sex`, `age_years`, `narrative`
and the exact training question columns/order), except that `physician_reviewed` and
`physician_cause` may be absent and are ignored if supplied. The new data do not need reference
labels. The input validation, adult study-population filter and existing yes/no/dk/ref/empty
answer encoding still apply. Missing/extra/reordered questions are rejected. Prediction uses
only stored preprocessing/model state and never calls fit. Records with no answered questions
receive the stored training-prior probabilities; records outside the study population are
counted and dropped. A batch with no in-scope records fails rather than reporting empty success.

The fresh external output directory holds `predictions.csv` and a successful-run manifest.
The CSV includes record ID, assigned cause (or `Undetermined` under the shared 0.4 policy),
top cause/probability, abstention flag, and all cause probabilities. `--explain` adds a plain
model-output summary; it does not claim feature attribution or a clinical rationale and does
not call an LLM. The existing CSV explainer can be used separately, subject to its input format
and processing-environment approval. Direct integration with that separately developed CLI is
not included here. Outputs are record-level sensitive data and cannot enter git.

The deployment path is implemented for P3 only. Running other evaluation arms does not export
loadable deployment models for them. An unverified label space remains marked unverified in
model metadata and prediction manifests; this implementation does not validate the taxonomy,
clinical performance or RHSP's operational environment for you.

## Container entry points

Build the P3 runner image from the repository root:

```bash
docker build -f engines/runner/Dockerfile -t va-runner .
docker run --rm va-runner --help
```

The image runs as UID 10001. Mount approved data read-only at `/data` and an output directory
writable by that UID at `/work`. Its default entry point is `va workflow`; for example:

```bash
docker run --rm -v /approved/data:/data:ro -v /approved/work:/work va-runner run --data /data/training.csv --label-space rakai_study34 --folds /data/folds_v1.csv --out /work/workflows --arms p3
```

Override the entry point to fit or predict:

```bash
docker run --rm --entrypoint va -v /approved/data:/data:ro -v /approved/work:/work va-runner model fit-p3 --data /data/training.csv --label-space rakai_study34 --folds /data/folds_v1.csv --out /work/p3-model
docker run --rm --entrypoint va -v /approved/data:/data:ro -v /approved/work:/work va-runner predict --model /work/p3-model --data /data/new-records.csv --out /work/predictions
```

This image includes P3's classifier/deployment dependencies. It does not bundle a Docker daemon
for openVA or the large P4.1 embedding runtime. Docker image build/run requires verification on
the target machine; the automated Python tests do not substitute for that check.

## Integrated web UI

The existing React CSV explainer now includes `/pipeline`, with upload forms for P3 prediction,
P3 model fitting and multi-arm evaluation, status polling, local logs and result downloads.
See [the web UI setup](../va-csv-explainer/README.md#run-pipelines-in-the-web-ui) for PowerShell
commands. It invokes the same Python commands documented here, without requiring a ReAct agent
or API key. The web forms do not send pipeline input or logs to Claude.
