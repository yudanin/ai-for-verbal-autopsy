# Running the arms

One page per question: what do I type to run an arm, how long will it take, and how do I see the
result. The reasoning behind each arm is in [pipelines.md](pipelines.md); the decisions behind the
settings are in [decisions.md](decisions.md). This page is only the how.

## What a run needs

| | |
|---|---|
| A **data file** | one row per death, read by `va.ingest`. Record-level data, so never in this repository ([DATA_POLICY.md](../DATA_POLICY.md)) |
| A **fold file** | cut once, shared by every arm, so all comparisons are paired. Build it before the first run |
| A **label space** | `phmrc_adult_gs34` for the PHMRC data, `study34` for the partner's WHO 2012 data |
| A **results store** | one folder for every arm's runs. They must share one fold scheme, or the viewer and the scorer will not put them side by side |
| For P1 and P2 on PHMRC | the **questionnaire file**, IHME's own adult CSV, because openVA's converter looks for PHMRC's column names |
| For P1 and P2 | **Docker**, and the engine image built once: `va openva build` |

### Two virtual environments, and why

- **P1 and P2** need only the engine. The worktree's own `.venv` is enough.
- **P3 and P4.1** need scikit-learn and XGBoost, which are installed in the main checkout's venv,
  not the worktree's. So they run with that interpreter and `PYTHONPATH` pointing at the worktree's
  `src`, which gives you those libraries with this branch's code.

Once the branches are merged and the main checkout has the `classifiers` and `embed` extras, all
four run from one interpreter and the `PYTHONPATH` dance goes away.

## Setup, once per terminal

```bash
export CAPSTONE="<path to your Capstone folder>"   # the folder that holds Data/phmrc-ghdx
export PACK="$CAPSTONE/Data/phmrc-ghdx"
export DATA="$PACK/harness_export/out/phmrc_harness.csv"
export CODEBOOK="$PACK/harness_export/out/phmrc_harness_codebook.csv"
export QUEST="$PACK/data/raw/IHME_PHMRC_VA_DATA_ADULT_Y2013M09D11_0.csv"
export RESULTS="$PACK/runs/2026-09-27/results"
export WT="$CAPSTONE/Code/ai-for-verbal-autopsy"   # the repository
export FOLDS="$WT/data/folds/folds_v1.csv"
export MAIN="$CAPSTONE/Code/ai-for-verbal-autopsy/.venv/bin/python"
```

## The fold file, first

Already built and committed for the PHMRC data, because `phmrc_adult_gs34` is a public label space.
To cut one for another data file:

```bash
cd "$WT" && ./.venv/bin/python -m va.cli folds build --data "$DATA" --label-space phmrc_adult_gs34 --out "$FOLDS"
```

For a private label space the fold file must be written outside the repository, and the command
refuses anything else.

## The arms

Times are on the 5,650-record PHMRC file, on a 12-core Mac. ✅ means measured end to end.

| Arm | Time | Interpreter | Notes |
|---|---|---|---|
| P1 | **1.6 min** ✅ | worktree | 31 engine fits |
| P3 | ~1–1.5 h with `--jobs 8` (~8 h at `--jobs 1`) | main + PYTHONPATH | 2,000 fits; XGBoost is most of it |
| P2 | ~3–4 h | worktree | 31 engine fits at a 40,000 base chain, 1 draw in 5 kept, each extending its own chain; one inner fold failing refuses the run |
| P4.1 | ~2–4 h with `--jobs 8`, **estimated, not measured** | main + PYTHONPATH | an embedding pass first, then 2,000 fits |
| P5 | 87 min for the whole run (measured 2026-09-30, prompt v1, 16 requests in flight on one A100; about $2.50 of GPU) | worktree | one request per narrated record, on a rented GPU; the OOF pass costs nothing (cache); more requests in flight should cut the time |
| P6.2.2 | 138 min for the whole run (measured 2026-10-01: R1 and R3 passes, 48 requests in flight on one A100; about $3.70 of GPU) | worktree | as P6.2.1; R3 prompts are the longest in the project, and R3 answers slowest (~56 a minute against R1's ~96) |
| P6.2.1 | 124 min for the whole run (measured 2026-10-01: V1 and V3 passes, 48 requests in flight on one A100; about $3.30 of GPU) | worktree | the rule is chosen inside each fit from the cached answers; the OOF sets and the holdout model's selection cost nothing more |
| P4.2 | about 11 H100-hours of training plus loading, from the smoke test of 2026-10-05 (2,000 tokens/s); 3–5 h on a 4-H100 pod | worktree | 55 fits on the training pod |
| P6.3 | about 40 H100-hours of training plus loading, from the smoke test (4,900 tokens/s); 11–13 h on a 4-H100 pod | worktree | 30 fits (no out-of-fold set); the V3 texts are about 1,900 tokens each |

Run them in that order: the cheap and certain ones first. **Do not run P2 at the same time as P3 or
P4.1** — P2 is a Java sampler, the others would be holding 8 cores, and both sides would suffer.

### P1 — InterVA through openVA

```bash
cd "$WT" && ./.venv/bin/python -m va.cli run p1 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS" --work "$HOME/va-tmp/p1-phmrc" --phmrc-questionnaire "$QUEST"
```

`--phmrc-questionnaire` is what puts the arm in PHMRC mode, where it **trains** per fold. Without it
the arm expects WHO 2016 indicators and its built-in knowledge base
([decisions.md](decisions.md), `phmrc-conventional-arms-train`).

### P3 — structured supervised

```bash
cd "$WT" && PYTHONPATH="$WT/src" "$MAIN" -m va.cli run p3 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS" --jobs 8
```

`--jobs N` runs N candidate fits at once, in separate processes. It cannot change the answers: every
fit's seed comes from the search seed, the candidate and the fold, so nothing depends on the order
fits run in. Each fit is single-threaded, so N workers means N busy cores; leave a couple free.

### P2 — InSilicoVA through openVA

```bash
cd "$WT" && ./.venv/bin/python -m va.cli run p2 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS" --work "$HOME/va-tmp/p2-phmrc" --phmrc-questionnaire "$QUEST" --nsim 40000 --thin 5 --allow-imprecise Pneumonia --allow-imprecise COPD --reuse
```

`--allow-imprecise` accepts a fit in which the named cause alone fails the half-width test while
its stationarity passes — InSilicoVA cannot pin Pneumonia's or COPD's CSMF on PHMRC adults at any
affordable chain length, and the run says so in `p2.json` and at the end (`insilicova-phmrc-chain`,
last addendum, with the reporting obligation that comes with it). Any other failure still refuses
the run. `--reuse` reads back any finished fit in the work folder whose configuration and inputs
match instead of running it again (fits are seeded, so it would come out identical), and judges a
refused fit afresh under the current allowance; a refusal then costs only the fits after it.

On PHMRC the base chain is 40,000 draws with 1 draw in 5 kept, with openVA's `auto.length`, so a
fold that has not converged doubles its own chain, at most twice, to 160,000
(`insilicova-phmrc-chain` in [decisions.md](decisions.md), with the probes behind both numbers).
At the 10,000 default the run was refused at its fifth fit, and at 20,000 with openVA's 1-in-20
thinning at its eleventh. `p2.json` beside the stored run records which folds extended, and the
chain each ended up running. The convergence check is Heidelberger–Welch per cause with the
stationarity p-values Holm-corrected across the causes tested in each fit
(`insilicova-convergence`, addendum of 2026-09-28); the per-cause table is in each fit's
`r_session.json`. The sampler's Java heap is 4 GB, set by the engine (docs/openva-engine.md). A
fold that still fails fails the run; `--allow-unconverged` stores it marked as not a result.

### P4.1 — frozen narrative embeddings

```bash
cd "$WT" && PYTHONPATH="$WT/src" "$MAIN" -m va.cli run p4.1 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS" --jobs 8
```

The first run embeds every narrative with e5-large-v2 and caches the vectors in
`~/.cache/va/embeddings`, so a second run skips that pass. `--cache` moves the cache.

## What you see while an arm runs

Every arm prints one timestamped line per milestone to stderr, so `tail -f` on a log shows where
it is. The runner announces each outer fold's fit, its scoring, its out-of-fold set and its end,
with the minutes each took; P1 and P2 announce each of the five inner engine fits; P3 and P4.1
announce every tenth of their selection fits, with a rough estimate of the minutes left:

```
[13:15:02] outer-0: fitting on 3616 records (5 selection folds), fold 1 of 5
[13:19:40] outer-0: selection: 200 of 2000 fits (10%), 4.6 min so far, about 41 min left
...
[14:01:12] outer-0: fitted in 46.2 min; scoring 904 test records
[14:01:13] outer-0: out-of-fold set built in 0.0 min
[14:01:25] outer-0: done in 46.4 min
```

For P1 and P2 the inner lines read `outer-0/inner-3: fitting on 2892 records for the out-of-fold
set, inner fit 4 of 5`. A line names counts, times and fold ids, never a record. Each P3 and P4.1
fit also records its own wall-clock in `selection.json` (`seconds`: the selection and the refit),
and the viewer shows it as a "Minutes" column in the selection table.

### The three models, and the pod from the command line

Every prompted command takes `--llm ministral3-14b | medgemma-27b | gemma4-26b-a4b` (default
`ministral3-14b`), which pins the model id and revision from `MODELS` in `va/llm.py`. The stored
run's id carries the tag (`P5-medgemma-27b`). `--cache-only` re-runs an arm from its cached
answers without a server; a record not cached is an error, never a silent fallback.

`scripts/runpod_pod.py` drives the pod through RunPod's API with the keys in
`~/.config/va/llm.env` (`RUNPOD_API_KEY`; `HF_TOKEN` for MedGemma, which is gated: accept the
model's terms on Hugging Face first):

```bash
python scripts/runpod_pod.py status                       # the account's pods
python scripts/runpod_pod.py command gemma4-26b-a4b       # the start command (key masked)
python scripts/runpod_pod.py create medgemma-27b --name va-medgemma --volume <network volume id>
python scripts/runpod_pod.py serve <pod id> gemma4-26b-a4b   # point a pod at another model (restarts it)
python scripts/runpod_pod.py wait <pod id>                # until /health answers; prints the base URL
```

MedGemma runs on the pinned `v0.29.0` image; Gemma 4 needs `v0.30.0`, so `serve` switches the
image too. `stop` and `terminate` refuse without `--yes`: a stopped pod often cannot be started
again (decision `pod-control`). `~/work/llm-sweep.sh` strings the models and arms together for an
unattended sweep; it never stops the pod unless asked.

### The hosted backend (Claude): public PHMRC data only

`AnthropicBackend` in `va/llm.py` serves the models in `HOSTED_MODELS` (`--llm claude-opus-5-5 |
claude-fable-5-1`) through Anthropic's Messages API. It takes the same calls and returns the same
answers as the vLLM backend, so every prompted arm runs on it unchanged: P5, P6.2.1, P6.2.2 and
P3.2, and `va llm smoke` and `va llm repeat`. The fine-tuned arms (P4.2, P3.3, P6.3) cannot: the
API offers no fine-tuning of these models.

**Which data may go.** Records of a public label space only (`phmrc_adult_gs34`;
`hosted-llm-phmrc` in `docs/decisions.md`). Any other label space waits on the data owner's ruling
(`partner-processing-environment`); `VA_ALLOW_HOSTED_LLM=yes` is the switch for that day and must not
be set before it.

**The key.** Create an API key in the Claude Console (platform.claude.com, API keys). It is billed
to that organization's API credits, apart from any claude.ai subscription; a monthly spend limit
in the Console is worth setting. Add it to `~/.config/va/llm.env`, which lives in your home folder,
outside every repository, and is read with `source` before a run:

```bash
echo 'export ANTHROPIC_API_KEY=<your key>' >> ~/.config/va/llm.env
```

The harness never writes the key anywhere, and error messages never show it.

**A run.** Smoke-test first; the smoke test fails when more than 5% of its answers fail:

```bash
source ~/.config/va/llm.env
va llm check --llm claude-opus-5-5
va llm smoke --arm p5 --llm claude-opus-5-5 --effort high --temperature 1 \
  --prompt prompts/p5_v2.txt --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS"
va run p5 --llm claude-opus-5-5 --effort high --temperature 1 --prompt prompts/p5_v2.txt --batch ...
```

How the hosted models differ from the served ones, all recorded in the run's configuration:

* **No greedy decoding, no seed.** These models accept only temperature 1.0 (no top-p or top-k),
  and the API has no seed. A run must say `--temperature 1`; anything else is refused. The
  repeatability check (`va llm repeat`) carries more weight for them.
* **They always think.** Adaptive thinking cannot be turned off on Opus 5.5 or Fable 5.1, and the
  thinking counts against `max_tokens`. So each model has its own budget (16,000 tokens on Opus
  5.5, 32,000 on Fable 5.1), asked once, and its effort level is pinned explicitly: the API's own
  default unless `--effort` says otherwise (medium on Opus 5.5, high on Fable 5.1). Thinking and
  effort are part of the configuration hash and of the answer cache's key, and the viewer shows
  them in the Thinking column.
* **A failing run stops.** Any prompted run stops once more than a quarter of at least 50
  answers have failed: that is a budget or server fault, and every further answer would be a
  uniform vector paid for. Answers so far stay cached.
* **The schema, less its bounds.** The server enforces the answer schema (`output_config.format`)
  with the cause list as an enum, but not `minItems`, `maxItems`, `minimum` or `maximum`; those are
  removed from what is sent. `parse_answer` still refuses a negative probability or a cause
  outside the list.
* **A refusal is not an answer.** `stop_reason` `refusal` gives the record the uniform vector,
  counted as failed.

The smoke test reads development records only, never the confirmation set: it takes the
first `--n` records outside the holdout of the fold file it is given (`holdout-confirmation-set`).

**A batched run can be restarted.** Each batch sent and each batch collected is written to
`anthropic-batches.jsonl` beside the answer cache. A request is named by its content, so a run
stopped while a batch was still out, then started again, collects that batch's answers instead of
sending them again. A batch already collected is never reused, so the repeatability check still
gets fresh answers. Stopping a run mid-batch still lets that batch finish at Anthropic and be
billed once.

**Cost.** Every record repeats the same system prompt, so it is marked for the prompt cache
(cached reads cost 5% of the input price on Opus 5.5, 2.5% on Fable 5.1). `--batch` sends the
requests through the Message Batches API at half price; the requests in flight (1,000 by default
with `--batch`) go as one batch, and most batches end within an hour, so a batched run takes
longer. Without `--batch`, 4 requests are in flight, and a rate-limited request waits as long as
the server's `retry-after` asks. Each run record (`backend.usage`) and the end of each run give the
tokens and the estimated price, at the prices of 2026-10-08 (Opus 5.5: $4 input, $20 output per
million tokens; Fable 5.1: $10 and $50). Answers read from the harness's own cache cost nothing.

### P6.1 — learned fusion of stored arms (P6.1.1 to P6.1.4)

P6.1 runs on this Mac, CPU only, and needs no pod or API key: its inputs are stored arms, read
through their out-of-fold, outer-fold and confirmation-set predictions
(`va/pipelines/p6_1_fusion.py`, `docs/decisions.md` `p6-1-options`). Each option names its
inputs in the order their columns are joined; an arm stored under several configurations is
named with `@<config hash>`:

```bash
cd "$WT"
COMMON=(--data "$DATA" --codebook "$CODEBOOK" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS" --jobs 8)
./.venv/bin/python -m va.cli run p6.1 --name P6.1.4 --inputs P3 P4.2 "P6.2.1-gemma4-26b-a4b@5d65c01db72367cf" "${COMMON[@]}"
./.venv/bin/python -m va.cli run p6.1 --name P6.1.1 --inputs P3 P5-claude-opus-5-5 "${COMMON[@]}"
./.venv/bin/python -m va.cli run p6.1 --name P6.1.2 --inputs P3 P6.2.2-claude-opus-5-5 "${COMMON[@]}"
./.venv/bin/python -m va.cli run p6.1 --name P6.1.3 --inputs P3 P4.1 P6.2.2-claude-opus-5-5 "${COMMON[@]}"
```

`~/work/p6-1-runs.sh` runs the four in turn. Each takes about 20–30 minutes at `--jobs 8`: 81
combiners (soft voting, then P3's 20 settings for each of four families) × 5 selection folds ×
6 fits. The comparator constraint comes from the stored P1–P3 runs. Each run prints the
combiner each fit chose and how much agreement each input carries, and writes
`selection.json` and `importance.json` beside the stored run. An input that makes no
out-of-fold set (P3.3, P6.3) or a conventional algorithm (P1, P2) is refused.

The confirmation-set predictions are stored with the run and not read until the H1 and Claude
tests are written up: compare the options on the `outer` lines of `va score` only.

### P6.2.1 — data-level fusion on the coded questionnaire

The same pod and environment as P5. The codebook is required: the question texts come from it.

```bash
cd "$WT" && ./.venv/bin/python -m va.cli llm smoke --arm p6.2.1 --rule V1 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --codebook "$PACK/harness_export/out/phmrc_harness_codebook.csv" --n 5
cd "$WT" && ./.venv/bin/python -m va.cli run p6.2.1 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --codebook "$PACK/harness_export/out/phmrc_harness_codebook.csv" --results "$RESULTS"
```

`--rules V1 V3` (the default) names the rules the A6 rule chooses between; the comparator
constraint comes from the P1, P2 and P3 runs stored under the same fold file, and the command
says which it found. The run writes `prompted.json` and `selection.json` beside the stored run.

### P6.2.2 — data-level fusion on the raw questionnaire

Needs the raw export (`harness_export/export_phmrc_raw_for_p6_2_2.py` in the data pack writes
`out/phmrc_raw_questionnaire.csv`, `out/phmrc_raw_codebook.csv` and `out/raw_manifest.yaml`).

```bash
cd "$WT" && ./.venv/bin/python -m va.cli llm smoke --arm p6.2.2 --rule R1 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --raw-answers "$PACK/harness_export/out/phmrc_raw_questionnaire.csv" --raw-codebook "$PACK/harness_export/out/phmrc_raw_codebook.csv" --n 5
cd "$WT" && ./.venv/bin/python -m va.cli run p6.2.2 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --raw-answers "$PACK/harness_export/out/phmrc_raw_questionnaire.csv" --raw-codebook "$PACK/harness_export/out/phmrc_raw_codebook.csv" --results "$RESULTS" --concurrency 48
```

### P5 — the prompted model

P5 needs a model server. The one it is built against is a RunPod pod running vLLM 0.29.0 with the
pinned checkpoint on one A100 80 GB (about $1.59 an hour while it runs; stop it between sessions,
the weights stay on the pod's network volume). The harness reads the server's address and key from
two environment variables, `VA_LLM_BASE_URL` and `VA_LLM_API_KEY`, kept in `~/.config/va/llm.env`
(owner-readable only, sourced by the shell profile, never in a repository or in Drive).

```bash
cd "$WT" && ./.venv/bin/python -m va.cli llm check
```

says whether the server answers and serves the pinned model. Then a smoke test on a few records,
which prints record ids, top causes and token counts to the terminal only:

```bash
cd "$WT" && ./.venv/bin/python -m va.cli llm smoke --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --n 5
```

The run, the repeatability check, and development-fold scoring:

```bash
cd "$WT" && ./.venv/bin/python -m va.cli run p5 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS"
```

```bash
cd "$WT" && ./.venv/bin/python -m va.cli llm repeat --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS"
```

```bash
cd "$WT" && PYTHONPATH="$WT/src" "$MAIN" -m va.cli score --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS" --stage oof
```

`--prompt` names another prompt file (the default is `prompts/p5_v1.txt`); `--max-tokens`,
`--retry-max-tokens`, `--concurrency` and `--cache` have the pinned defaults. Every answer is
cached outside the repository, so a pass interrupted by the pod being pre-empted resumes where it
stopped, and a repeated pass asks nothing. While a prompt is being developed, read only the
`--stage oof` figures; the outer and holdout figures are read once the prompt is frozen.

**Browsing the cases.** `scripts/phmrc_browser.html` is a local page for reading the PHMRC
adult records one at a time with the arrow keys: demographics, the reference cause, the
narrative with its redaction tokens marked, and the questionnaire, as the actual answers
(durations, categories) when `phmrc_raw_questionnaire.csv` and `phmrc_raw_codebook.csv` are
loaded. `scripts/phmrc_browser.sh` opens it with the data loaded: it serves the page and links
to the files from a temporary folder on 127.0.0.1 only, opens the browser, and the page loads
the files itself and shows the first case (Ctrl-C stops it; a data folder other than the Drive
pack's can be passed as the first argument). Opened directly as a file, the page asks you to
choose the files instead. Either way it parses them in the browser and uploads nothing. Filters: cause, site, sex, fold, and a text search in the narrative. The
position is kept in the address (`#sid=`). The joined outputs are internal to the team, so the
page stays local; it holds no data itself.

**Thinking mode (Gemma 4 only).** `va run p5|p6.2.1|p6.2.2 --llm gemma4-26b-a4b --thinking on`
lets the model reason privately before it answers (Google's description:
<https://ai.google.dev/gemma/docs/capabilities/thinking>); the default, and the only setting the
other two models have, is off. It is its own configuration: the request extras change, so the
config hash changes, and the cache keeps thinking answers apart from plain ones. The pod must
serve Gemma 4 with `--reasoning-parser gemma4` (the pod script adds it), so the JSON schema is
enforced on the answer after the reasoning. Thinking tokens count against the budgets; the
sweep's `--thinking on` sets 3,000 and a 4,000 retry, which keeps the longest raw-questionnaire
prompt inside the 8,192-token window. The viewer shows the mode in its own column: n/a, on, off.

**Unattended sweeps.** `~/work/llm-sweep.sh POD [--models ...] [--arms ...] [--prompt-version v2]`
runs the prompted arms model after model on one pod: it points the pod at each model
(`scripts/runpod_pod.py serve`), waits for the server, runs the arms with `--overwrite` (a run
already stored is re-stored from the cache in minutes, so a restart never fails on finished
work), tries a failed arm once more, and points the pod at a model a second time if its server
does not come up within an hour. The weights live on the pod's 200 GB network volume
(`/workspace/hf`), so a switch loads a model rather than downloading it; the Hugging Face token
goes with every model, because the Hub throttles anonymous downloads. The pod is never stopped
by the script. What still needs a person: a pod that RunPod takes away, and the laptop the
sweep runs from.

The harness asks for each answer as a stream and joins it (`va/llm.py`, `read_stream`). The
request and the answer are unchanged; only the transport differs. The reason is RunPod's proxy:
it drops a request that stays silent for about 100 seconds with HTTP 524, and a long answer
stays silent that long when many requests share the GPU (measured 2026-10-02 on MedGemma 27B:
the same 4,000-token request failed at 125 s unstreamed and finished in 148 s streamed). A
stream that breaks off before its finish reason and `[DONE]` is sent again, never taken for a
short answer.

### P4.2 and P6.3 — Gemma 4 fine-tuned on a training pod

Both arms fine-tune Gemma 4 26B-A4B (the checkpoint the prompted arms use) with 16-bit LoRA
through Unsloth, and read their 34 cause probabilities from a classification layer on the last
token's hidden state: one forward pass, nothing to parse (`finetune-gemma4-lora16`,
`finetune-classification-head` in [decisions.md](decisions.md)). P4.2 reads the narrative; P6.3
reads what P6.2.1 writes under rule V3 and makes no out-of-fold set (`p6-3-arm`, `p6-3-no-oof`).

**The pod is yours to start and stop** (`training-pod`). The harness never does either. To see
what to enter in the RunPod console — four H100s, the pinned Unsloth image, a 120 GB container
disk holding the weights (about 52 GB; `HF_HOME=/root/hf`, because the volume disk loaded them at
about 95 MB/s), port 8001 only, three environment variables, and the start command. Deploy from
a template made with these values, not from a vLLM template: a vLLM image's entry point is
`vllm serve`, so it cannot run the worker.

```bash
cd "$WT" && ./.venv/bin/python -m va.cli finetune pod-settings
```

The start command runs a small bootstrap (its full text is printed with the settings) that waits
for the harness to upload the worker, `src/va/finetune_worker.py`: the repository is private, so
the pod cannot fetch it. Two values go in `~/.config/va/llm.env`, never in a repository or Drive:
`VA_TRAIN_TOKEN` (any long random string; the same value goes in the pod's environment) and,
once the pod is up, `VA_TRAIN_URL=https://<pod id>-8001.proxy.runpod.net`. Then:

```bash
cd "$WT" && ./.venv/bin/python -m va.cli finetune health
```

uploads the worker if the pod runs the bootstrap or an older copy, and prints the GPUs. The
timing gate of [pipelines.md](pipelines.md) §5 comes next — one P4.2 search fit in full, and 150
P6.3 steps projected to a whole fit:

```bash
cd "$WT" && ./.venv/bin/python -m va.cli finetune smoke --arm p4.2 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS"
```

```bash
cd "$WT" && ./.venv/bin/python -m va.cli finetune smoke --arm p6.3 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --codebook "$CODEBOOK"
```

Each prints the speed, the peak memory, how many texts were cut, where the adapters went (it says
plainly if none reached the expert layers), the versions, and the projected GPU-hours per fit
against the proposed gate. The P4.2 smoke fit is the full run's first search job, so the run reads
it from the cache. The runs:

```bash
cd "$WT" && ./.venv/bin/python -m va.cli run p4.2 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS"
```

```bash
cd "$WT" && ./.venv/bin/python -m va.cli run p6.3 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --codebook "$CODEBOOK" --results "$RESULTS"
```

**What happens.** Each fit is a job on the pod, one per GPU at a time. In each outer fold the
four search candidates run together; P4.2's out-of-fold fits start as soon as the search ends and
run beside the final fit. The harness polls every 20 seconds and prints a line per finished job
and a summary every five minutes. Every result is cached in `~/.cache/va/finetune`, keyed by
everything that defines the fit, so a stopped run, a lost pod or a laptop that went to sleep
resumes with the finished fits read back; `--cache-only` re-stores a run from the cache with no
pod at all. A job that fails on the pod stops the run with the pod's error. Labels leave the
laptop only for the records a job trains on; the text set on the pod has none. Beside the stored
run go `finetune.json` (settings, what each search found, what each job cost — no record) and
`selection.json`; the viewer shows both under "Fine-tuned model".

**Stopping a job without touching the pod.** `va finetune cancel <key>` (or `--all` for every
queued and running job) marks the job cancelled, so the worker never requeues it, and ends its
training process; the pod, its GPUs and the weights stay. `va finetune health` lists the running
keys. A worker that predates this command has no cancel; the pod takes the new worker the next
time it is idle (an update is refused while jobs run, and the harness then carries on with the
running worker).

**RunPod's proxy refuses Python's default User-Agent** (Cloudflare error 1010); the client sends
its own. The smoke tests of 2026-10-05 are in [pipelines.md](pipelines.md) under "P4.2 and P6.3".
The tests run everything but the GPU trainer through the real worker on the CPU with a stand-in
trainer (`--trainer fake`).

### P3.2 and P3.3 — the questionnaire alone, prompted and fine-tuned

P3.2 is P6.2.1 without the narrative and runs on the same serving pod; P3.3 is P6.3 without the
narrative and runs on the training pod (cards: [cards/P3.2.md](cards/P3.2.md),
[cards/P3.3.md](cards/P3.3.md)). P3.2's prompt, `prompts/p3_2_v1.txt`, was frozen on 2026-10-06 after the
five-record smoke test (`p3-2-prompt-frozen`).

```bash
cd "$WT" && ./.venv/bin/python -m va.cli llm smoke --arm p3.2 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --codebook "$CODEBOOK" --n 5
```

```bash
cd "$WT" && ./.venv/bin/python -m va.cli run p3.2 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --codebook "$CODEBOOK" --results "$RESULTS" --llm gemma4-26b-a4b
```

```bash
cd "$WT" && ./.venv/bin/python -m va.cli run p3.3 --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --codebook "$CODEBOOK" --results "$RESULTS"
```

### Memorization probes — has a model seen the PHMRC data before?

`va probe` asks one model whether it remembers the public PHMRC data (`va/probes.py`, after Bordt et al.
2024; the write-up is `Docs/memorizations_test.md` in the capstone folder and the decision is
`memorization-probes`). It trains nothing and stores no run; it writes one JSON file per probe and model to
`--out`, which must lie outside the repository, because the rows are record-level data.
Development records only, drawn with seed 0; the confirmation set is never asked.

- **Probe 1, `completion`:** the first half of a narrative, as published, to be continued word
  for word. It needs the published narratives, `probes/phmrc_narratives_source.csv` in the
  data pack (the OSF file's adult rows: `newid`, `open_response`).
- **Probe 2, `recall`:** the record's public ID (`--variant id`), or the ID with site, sex and
  age (`--variant demographics`), to name the cause without the narrative.

```bash
cd "$WT"
PROBES="$PACK/probes"
COMMON=(--data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --out "$PROBES/results")
./.venv/bin/python -m va.cli probe completion --llm gemma4-26b-a4b --source "$PROBES/phmrc_narratives_source.csv" "${COMMON[@]}"
./.venv/bin/python -m va.cli probe recall --variant id --llm gemma4-26b-a4b "${COMMON[@]}"
./.venv/bin/python -m va.cli probe recall --variant demographics --llm gemma4-26b-a4b "${COMMON[@]}"
```

The open models need the A100 serving pod with the model loaded (`VA_LLM_BASE_URL`); Claude
needs the API key and is best sent with `--batch`. `--n 5` makes a smoke test. Each command
prints the paired difference with its 95% interval and says `EVIDENCE` only when the interval's
lower bound is above zero; anything else is "no evidence at this test", not proof of absence.
Answers are cached like every other model answer, so a repeated command asks nothing.

## Seeing the results

In the terminal, for every arm in the store:

```bash
cd "$WT" && PYTHONPATH="$WT/src" "$MAIN" -m va.cli score --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS"
```

In the browser – the run viewer. Its summaries are open to anyone with the link (`--open`,
decision `viewer-open-summaries`); the build asks for the access code only to encrypt the
per-record tables (`--records`). **Whoever runs this types the code; it is never passed on a
command line or to an assistant:**

```bash
cd "$WT" && PYTHONPATH="$WT/src" "$MAIN" -m va.cli site build --data "$DATA" --label-space phmrc_adult_gs34 --folds "$FOLDS" --results "$RESULTS" --out "$HOME/work/va-site-phmrc" --overwrite --records --open
```

What the page shows per arm is in [run-viewer.md](run-viewer.md). P1 and P2 show their metadata and
scores; they write no selection log and no importance log, because nothing is selected and their
features have no names, so those sections stay empty for them.

## Running the same arms on the partner's data

The data file and the label space change, and P1/P2 drop `--phmrc-questionnaire`: on WHO 2012
answers they convert to WHO 2016 indicators and use the built-in knowledge base, untrained. The
conversion is a separate step, documented in [who2016-conversion.md](who2016-conversion.md):

```bash
cd "$WT" && ./.venv/bin/python -m va.cli convert who2016 --data <data file> --label-space study34
```

Then `va run p1 --data <data file> --label-space study34 --folds <file> --results <folder> --work <folder>`, with `--indicators` if the file is not beside the data file.

## When something fails

| Symptom | Cause | Fix |
|---|---|---|
| `the image … was built from other R scripts than engines/openva/ holds now` | the R scripts or the Dockerfile changed | `va openva build` |
| `bind source path does not exist` | Colima shares `$HOME`, not macOS's `/private/var/folders` | keep work folders under `$HOME`; for the Docker-gated tests, `TMPDIR="$HOME/va-tmp"` |
| `Cannot connect to the Docker daemon` | Colima is not running | `colima start` |
| `No module named 'sklearn'` | P3 or P4.1 run from the worktree's venv | use `$MAIN` with `PYTHONPATH`, as above |
| `… is inside the repository` or `… is inside the git working tree` | a results, folds or work path under version control | write it outside any checkout ([DATA_POLICY.md](../DATA_POLICY.md)) |
| `has no answers for N of the … labelled records` | the questionnaire is another release or another module | check `--phmrc-id-column`, or pass `--allow-missing-records` to accept the loss |
| `the fold file was cut under label space X` | the fold file and `--label-space` disagree | cut the folds under the label space you are running |
