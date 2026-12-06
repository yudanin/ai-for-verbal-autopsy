# The openVA engine (P1 and P2)

P1 runs InterVA-5 and P2 runs InSilicoVA, both through the openVA R package. The engine is a
Docker image with R, Java and openVA, and one R script. Python calls it; nobody needs R installed.

Status: the engine and its Python adapter are written and tested with a stand-in for `docker`.
The image has not yet been built and smoke-tested (see "Building on a network with TLS
inspection"). The P1 and P2 pipeline classes, the cause map and `va run p1` / `va run p2` come next.

## Files

| File | Contents |
|---|---|
| `engines/openva/Dockerfile` | The image: `rocker/r-ver:4.5.1` pinned by digest, a headless JDK, rJava, jsonlite, InterVA5, InSilicoVA, openVA, from a dated package snapshot |
| `engines/openva/run_openva.R` | Runs one model over a WHO 2016 indicator file, or trains it on PHMRC questionnaire records, and writes every record's probabilities |
| `engines/openva/export_sample.R` | Writes InterVA-5's `RandomVA5` sample for the smoke test |
| `src/va/engines/openva.py` | Builds the image, runs the container, checks and reads the output |
| `tests/test_openva_engine.py` | Adapter tests with a stand-in for `docker`; one real-image test |

## Use

Requires Docker Desktop, running. The steps are the same on Windows (PowerShell) and macOS
(Terminal); only the path style differs.

```bash
uv run va openva build
uv run va openva smoke --out ~/va-work/openva-smoke
uv run va convert who2016 --data <data file> --label-space rakai_study34
uv run va openva run --model interva5 --indicators <folder>/who2016_indicators.csv --out ~/va-work/p1-run
uv run va openva run --model insilicova --indicators <folder>/who2016_indicators.csv --out ~/va-work/p2-run
```

```powershell
uv run va openva build
uv run va openva smoke --out $HOME\va-work\openva-smoke
uv run va convert who2016 --data <data file> --label-space rakai_study34
uv run va openva run --model interva5 --indicators <folder>\who2016_indicators.csv --out $HOME\va-work\p1-run
uv run va openva run --model insilicova --indicators <folder>\who2016_indicators.csv --out $HOME\va-work\p2-run
```

- **Build** takes several minutes the first time (it downloads R packages). Rebuild after any
  change to the R scripts **or to the Dockerfile**: the image's script label hashes all three, and
  a run refuses an image built from an older copy. Without the Dockerfile in that hash, a change to
  the packages or the JDK left an old image passing as current.
- **Smoke test** runs InterVA-5 twice and InSilicoVA three times on `RandomVA5` (200 synthetic
  records shipped with InterVA5). It checks that InterVA-5 repeats exactly, that InSilicoVA repeats
  exactly with the same seed, and that a different seed changes the output. Its chains are short,
  so its convergence result means nothing.
- **An InSilicoVA run on the full data can take hours.** Ask before starting one.

`va openva run` options:

| Option | Model | Default |
|---|---|---|
| `--hiv`, `--malaria` | InterVA-5 | `h`, `h` |
| `--nsim` | InSilicoVA | 10000 |
| `--burnin` | InSilicoVA | nsim / 2 |
| `--thin` | InSilicoVA | 20 when nsim ≥ 10000, else 10 |
| `--seed` | InSilicoVA | 1 |
| `--conv-csmf` | InSilicoVA | 0.02 |
| `--overwrite` | both | Replace an earlier run in `--out` |
| `--allow-unconverged` | InSilicoVA | Keep a run that fails the convergence check. Never for a result |
| `--image` | both | `va-openva:local` |

**The defaults are openVA's, not the anchor study's.** The anchor study's settings (HIV and
malaria levels, the InSilicoVA chain, and whether sites ran together) are still to be obtained
from RHSP (docs/pipelines.md). Until then, no P1 or P2 run is confirmatory.

## Output

Everything is written in the `--out` work folder, which must be outside the repository.

| File | Contents | Record-level |
|---|---|---|
| `input/who2016_indicators.csv` | A copy of the input | Yes |
| `config.json` | The model and settings the container read | No |
| `output/probabilities.csv` | `ID`, then one column per engine cause (`getIndivProb`), full precision | Yes |
| `output/dropped_ids.csv` | Input records the engine returned no probabilities for | Yes |
| `output/r_session.json` | Versions, settings, counts, convergence, seconds | No |
| `engine.log` | Everything R printed, including openVA's warnings | May name records |
| `engine.json` | Config and its hash, script and Dockerfile hash, image id and platform, input and output hashes, counts (records, dropped, rows summing to 0 or not to 1, rows not finite), R session, convergence | No |

The engine output is over the engine's own causes: 61 for InterVA-5. Mapping them to
`rakai_study34` and applying any cutoff belong to the P1 and P2 pipelines and the policy layer
(HARNESS.md §4), not to the engine.

`load_engine_output()` reads a finished run back and refuses it if `probabilities.csv` changed.

### PHMRC mode: the engine trains

With `data_type: "PHMRC"` the input file is the PHMRC questionnaire rather than WHO 2016
indicators, and `codeVA` **fits a model**: it requires `data.train` and, for `model = "InterVA"`,
calls `interVA_train` instead of the built-in knowledge base. The adapter therefore takes two files
and a cause column:

```python
run_engine(
    test_csv, EngineConfig.for_phmrc("InterVA5"), work, train=train_csv, cause_column="Cause"
)
```

What the adapter enforces, because openVA does not:

- **The two frames may not share a record.** A fit that sees a record it will be scored on is a
  leak, and the run is refused before the container starts.
- **`cutoff = "default"`**, PHMRC's published thresholds. `adapt` picks thresholds from the causes
  of every record passed in, test records included, so it cannot be used inside a fold.
- **`cutoff` is passed by name through `codeVA`'s `...`.** `codeVA`'s own `convert.type` argument
  does not reach `ConvertData.phmrc`, whose parameter is `cutoff`; `convert.type` falls into `...`
  on this path. It is not dead (corrected 2026-09-28): `codeVA` hands it to `insilico.train` and
  `interVA_train` as `type`, the letter-grade conversion of the learned probbase, so the script pins
  it to `"quantile"` — openVA's default and the choice in its published PHMRC example — and records
  it (`convert_type` in `r_session.json`).

What openVA itself requires, and the frames therefore look like:

- The first column is taken as the record id unless it is called `site`, so `ID` comes first.
- `phmrc_adult_convert` stops unless the two frames have **identical column names**, so both carry
  a `Cause` column. The records being scored carry `(withheld)` there — a value that is not a cause
  — so no label crosses into the container.
- The converter finds age by `g1_07a`, sex by `g1_05`, and the symptom block from `a1_01_1` to
  `a5_04` **by position**, so the questionnaire's own column order is preserved.

`engine.json` gains a `training` block: the training file's name and SHA-256, its record count and
the cause column. `r_session.json` records the module, the cutoff and how many training records and
causes the fit saw. The arm that drives this mode is `va/pipelines/openva_phmrc.py`, and why it
trains is in [decisions.md](decisions.md) under `phmrc-conventional-arms-train`.

**A probability that cannot be read fails the run.** A cell R wrote that is not a number becomes
NaN when the adapter parses it. Such a row would otherwise reach a pipeline as a record with no
usable probability, counted only in `engine.json`, so any row that is not finite stops the run and
the message names the work folder to inspect.

## P1 and P2: the arms over the engine

`va run p1` does the whole of P1: it converts the data file's answers to WHO 2016 indicators,
runs InterVA-5 once over every record, maps the engine's causes to the study's, and stores the
run the way every other arm does.

```bash
uv run va run p1 --data <data file> --label-space rakai_study34 --folds <fold file> \
    --results <result store> --work <engine folder outside the repository>
```

One engine run covers every fold. InterVA-5 does not train on our labels, so a fold cannot
leak, and each fold's prediction is a slice of that run (HARNESS.md §2). `--indicators` reuses
an indicator file instead of converting again; `--hiv` and `--malaria` set InterVA-5's levels
(both `h` until the anchor study's settings are known).

The arm writes `p1.json` beside the stored run: the engine's configuration and versions, the
cause map's id, hash and `verified` flag, and the mapping counts. Three rules are the arm's,
not the engine's:

- **Mapping happens before any cutoff.** Probabilities of engine causes that share a study
  cause are added, and the policy layer sees the mapped vector.
- **Neonatal and stillbirth causes are dropped.** The study population is adults 15+. Those
  columns are removed and the rest renormalised; the mass dropped is printed and logged.
- **A record with no row of its own** — dropped by the engine, or left with no probability —
  gets the run's own cause fractions (decision D1), and the count is logged.

`va run p2` is the same for InSilicoVA, with the sampler's settings:

```bash
uv run va run p2 --data <data file> --label-space rakai_study34 --folds <fold file> \
    --results <result store> --work <engine folder> [--nsim 10000 --seed 1]
```

**A run that has not converged is not stored** — the result store never receives it, though the
work folder keeps it. The engine writes `probabilities.csv` and `engine.json` first, then checks
each cause whose mean CSMF is above `--conv-csmf` with the Heidelberger-Welch diagnostic, and the
command stops if the check fails. The output stays on disk on purpose, so the chain can be
inspected; what stops is the run becoming a result. `--allow-unconverged` stores it anyway and
marks it: use that to look at a chain, never for a result. A longer chain is a new configuration, not a repair of the old one. `p2.json`
records the settings, the seed and which causes failed.

Both arms share `cause_maps/who2016_to_rakai_study34.yaml`, transcribed from the anchor study's
S1 and S3 tables and checked against them on 2026-09-16: the two engines emit the same 61 causes,
and S1's InterVA and InSilicoVA columns never disagree. [cause-maps.md](cause-maps.md) documents
every pair. A run over an unverified map prints a warning.

## Decisions built in

Each item answers a problem found in Nilesh's openVA fork (2026-09-16).

### Seed (both models)

One `seed` per model, and `run_openva.R` seeds R's generator with it before `codeVA()`.
InSilicoVA's is also passed to `codeVA()`, which passes it to `insilico()` and on to the Java
sampler `InsilicoSampler2.Fit`. `codeVA()` stores its arguments as expressions and evaluates them
later, so the script calls it through `do.call()` with plain values.

**Seeding R is required on PHMRC input, for both models** (added 2026-09-28). Nothing in openVA
seeds R, and on the trained path both models draw from R's generator: InSilicoVA's R code before
the sampler starts, and InterVA inside `interVA_train` — openVA's `extract.prob` replaces every
conditional probability that is exactly 0 or 1 with a `runif` jitter before the quantile binning
that builds the letter-grade probbase, so the jitter can move cells across bins. Measured on one
PHMRC fit each: without `set.seed`, two InSilicoVA runs with the same seed and a fixed 2,000-draw
chain differed on every record and changed 53 of 723 top causes; two InterVA runs differed on 897
of 904 records and 16 top causes. With `set.seed`, identical to the last digit, chain extensions
included; another seed differed. Every P1 and P2 run made before this date on PHMRC data was
therefore one unrepeatable draw — which is also why the same fold could fail the convergence check
in one run and pass in the next with nothing changed. On WHO 2016 input InterVA draws nothing and
its seed is inert. Each seed is part of the config hash. The smoke test checks that the seed works
on the untrained path (RandomVA5), which is why it never caught this.

### Java heap (InSilicoVA)

The sampler keeps a probbase-sized block, about 35 KB, for every draw it keeps, so a chain of
80,000 draws kept unthinned needs about 2.5 GB; openVA's own default heap is 1 GB, which is why it
thins by 10 or 20. rJava starts the JVM once per R process and reads `options(java.parameters)`
at that moment — and loading openVA loads InSilicoVA, whose package hook starts it, before
`insilico` ever sets its 1 GB. So the JVM's own default applied, which in the engine image is
**512 MB** (measured 2026-09-28), and every run before that date had that heap. `run_openva.R`
now reads `java_heap` from `config.json` (`openva.JAVA_HEAP`, 4 GB) and sets the option before
openVA is loaded, and passes the same value to `insilico`. It is an execution resource,
not a setting: it is not part of the configuration hash, and the run records the heap the JVM
actually got (`java_heap_mb` in `r_session.json`). The Docker VM must have room for it; Colima on
this Mac has 8 GB. A chain that outgrows the heap fails the run with `OutOfMemoryError` in
`engine.log` (measured 2026-09-28: `thin = 1` at 40,000 draws under the 1 GB default).

### Convergence (InSilicoVA)

InSilicoVA averages random draws. The average is valid only when the draws have stopped changing,
and a chain that is too short writes the same files as one that is long enough. After every run
the script calls `InSilicoVA::csmf.diag(test = "heidel")`. It tests each cause whose mean cause
fraction is above `--conv-csmf`. A cause passes when both the stationarity test and the half-width
test pass.

If any cause fails, `va openva run` exits with an error after writing its output, `engine.json`
says `converged: false`, and `load_engine_output()` refuses to read that output back. Rerun with a
longer chain; that is a new configuration with a new hash.

The check is **two tests per cause**, and the record keeps both. Heidelberger-Welch tests
stationarity (a Cramér-von Mises p-value) and then the half-width: the 95% interval of the mean
must be within 10% of the mean. **The stationarity p-values are Holm-corrected across the causes
tested in the fit, at 0.05** (since 2026-09-28; docs/decisions.md, `insilicova-convergence`,
addendum): `csmf.diag`'s own verdict tests every cause at 0.05 and fails the fit on any one, which
over ~18 causes and 31 fits is an uncorrected multiple test. A cause `csmf.diag` passes still
passes; the half-width test is unchanged. One consequence of doing the correction on
`heidel.diag`'s output: it withholds the half-width (NA) for a cause whose own stationarity test
failed, so for a cause the correction keeps the script judges the half-width itself, on the last
window `heidel.diag` tried (the one its p-value comes from), with coda's spectral estimate — the
same arithmetic, and `halfwidth_rescued` marks the row. The script therefore selects and tests the
causes as `csmf.diag(test = "heidel")` does rather than calling it. `convergence.causes` in
`r_session.json` lists every tested cause with `stationary`, `stationary_uncorrected`, `start`,
`pvalue`, `pvalue_adjusted`, `halfwidth_passed`, `halfwidth_rescued`, `mean` and `halfwidth`, and
`convergence.stationarity` and `convergence.halfwidth` name the rule; runs before 2026-09-28 record
only the names of the failed causes. The error message names the test each
failed cause failed, because the two call for different remedies: a chain that wanders needs a
longer burn-in or a different diagnostic, one that is merely imprecise needs more draws. Cause
names only — no record is in the table.

Note that openVA's `auto.length` decides its own extensions with the uncorrected check, so a chain
may be doubled for a cause the corrected rule would have passed. That costs time, not correctness:
the corrected check runs once, on the chain as it finished.

**A cause the model cannot pin down can be accepted as imprecise, by name.** `run_engine(...,
allow_imprecise=("Pneumonia",))` — `va run p2 --allow-imprecise Pneumonia` — accepts a run in which
the named causes alone fail the half-width test with their stationarity passing; a stationarity
failure, another cause's half-width failure, or a cause with no test result still refuses it, and
runs recorded before the per-cause table existed are never accepted this way. `engine.json` keeps
`converged: false` (the check's verdict) and lists the causes under `accepted_imprecise`;
`load_engine_output` needs the same allowance to read the run back. Why this exists, and what a
report must then say, is in docs/decisions.md under `insilicova-phmrc-chain`.

**`auto.length` is off on WHO-instrument data and on for PHMRC.** Off, InSilicoVA never lengthens a
chain on its own, so a run has one stated chain length. On, it doubles the chain **at most twice**,
continuing from the last state, and if it still has not converged it only prints a message — so the
check above still decides. PHMRC mode uses it because no fixed length converges on every fold
there: measured on the holdout fit, 10,000 draws failed for Malaria, 20,000 passed, and 50,000
failed for Pneumonia, while the arm's answers barely moved (holdout agreement 0.326, 0.332, 0.329).
Each fold therefore records what it ran: `chain_extensions` and `nsim_effective` in
`r_session.json`, and the same in the arm's per-fold log (docs/decisions.md,
`insilicova-auto-length-on-phmrc`).

### What is pinned

Two pins, so that a rebuild installs what the first build installed:

- **The base image by digest**, not only by tag: `rocker/r-ver:4.5.1@sha256:03b023fb…`. A tag can
  be moved; a digest cannot.
- **The package snapshot by date**: `CRAN=https://p3m.dev/cran/__linux__/noble/2025-10-30`, Posit's
  dated CRAN mirror. openVA, InterVA5, InSilicoVA, rJava and jsonlite resolve to the versions that
  were current on that date, on any day the image is built. That date is the one the pinned base
  image already carries; the Dockerfile restates it so the pin is visible and does not depend on a
  base image's default.

The headless JDK comes from the base image's apt repositories and is not pinned to a version.

Pins can still be wrong about what a container actually loaded, so every run records the versions
it found (R, openVA, InterVA5, InSilicoVA, rJava, jsonlite, Java) and the image id in
`engine.json`. Compare them before comparing two runs. To move to newer packages, change the
snapshot date and rebuild: the script label changes with the Dockerfile, so old images are refused
rather than silently reused.

### Licence

The Dockerfile and R scripts are based on the ones Nilesh Joshi wrote in
`github.com/nileshvj2/openVA`. They are recreated in this repository under its MIT licence, as
Nilesh's contribution. openVA, InterVA5 and InSilicoVA are GPL-licensed: they are installed into
the image and never copied into this repository. Nothing from the fork's `R/`, `data/` or `input/`
folders is copied.

### Data

- The work folder must be outside the repository.
- The container runs with `--network none`, so record-level data cannot leave it.
- Only the work folder is mounted. Data is never written into another repository's folder.
- `engine.json` and `r_session.json` hold no record ids.

### Windows and macOS

| Issue | What the adapter does |
|---|---|
| `-v C:\path:/work` splits at the drive letter's colon | Uses `--mount type=bind,source=…,target=/work` |
| Quoting paths with spaces differs by shell | Calls `docker` with an argument list, no shell |
| A comma in the path breaks `--mount` | Refuses the path with a clear message |
| A Windows checkout turns LF into CRLF, which breaks scripts in the Linux container and changes the script hash | `.gitattributes` keeps `*.R`, `*.sh` and `Dockerfile` LF |
| The default text encoding on Windows is cp1252 | Every file is read and written as UTF-8 |
| Docker Desktop maps file ownership; Linux does not | Adds `--user` on Linux only |
| Windows builds an amd64 image; Apple-silicon Macs build arm64 | `engine.json` records the image architecture. Run each confirmatory engine run on one machine |

CI runs the adapter and converter tests on Windows and macOS (`engine-adapter` job) with a
stand-in for `docker`.

## Building on a network with TLS inspection

On a network that inspects TLS (for example Zscaler), the build stops at the R packages step with
`cannot open URL 'https://p3m.dev/…'`. The host trusts the proxy's certificate; the container does
not. This happened on 2026-09-16 on Michael's Mac.

How to handle it is not decided yet. The options:

1. Build on a network without TLS inspection.
2. Build on another machine, push the image to a private registry, and pull it by digest.
3. Pass the proxy's CA certificate into the build (not implemented).

## Tests

Under Colima, run the Docker tests with a temp folder inside the home directory
(`TMPDIR="$HOME/va-work/pytest-tmp"`), or start Colima with an extra mount: Colima shares the
home directory with its virtual machine, but not macOS's `/private/var/folders`, where pytest
puts its temporary folders. Docker Desktop shares `/private` already.


- **CI:** `tests/test_openva_engine.py` runs with a stand-in for `docker`. It checks settings,
  config hashes, the docker command on each platform, output checks, dropped records, convergence
  handling, the work folder rules, the R script's seed and convergence calls, and the CLI.
- **Local, real image:** build the image, then
  `VA_DOCKER_TESTS=1 uv run pytest tests/test_openva_engine.py` runs the smoke test through pytest.
  In PowerShell, set `$env:VA_DOCKER_TESTS = "1"` first.
  On Colima, point pytest's temporary folder inside your home directory as well
  (`TMPDIR="$HOME/va-tmp"`): the VM shares `$HOME`, not macOS's `/private/var/folders`, and the
  smoke test's mount fails with "bind source path does not exist" without it.
