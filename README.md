# AI for Verbal Autopsy

Multi-modal (structured + narrative) cause-of-death assignment for verbal autopsy data,
built as a pre-registered A1–A7 ablation behind a single evaluation harness.

Purdue MSAI capstone with the Rakai Health Sciences Program; openVA team (OSU) advising.
All language is *agreement*, never *accuracy* — the reference standard is physician coding,
itself ~45% chance-corrected concordant with clinical gold standards.

## Status: M0 — harness scaffold

What exists:

- `va/contract.py` — the output contract every arm emits, and its validator
- `va/labels.py` — hash-pinned label spaces
- `va/pipelines/base.py` — the plugin interface, `Capabilities`, and the A6/A7 guard
- `va/pipelines/null.py` — the two null pipelines (the arms that must lose)
- data policy enforced by a pre-commit hook and a CI job

Empty until their milestone: `ingest/` `folds/` `store/` `policy/` `metrics/` `report/`.

Next: **M1** — the metric layer (agreement, CSMF accuracy, CCCSMF, ECE) with the null
pipelines as its acceptance test: random assignment must give CCCSMF ≈ 0 and CSMF
accuracy ≈ 0.632.

## Setup

```bash
uv sync --extra dev
./scripts/install-hooks.sh    # once per clone; git does not transfer hooks
uv run pytest
uv run va selfcheck
```

`install-hooks.sh` is not optional. It installs the data guard described in
[DATA_POLICY.md](DATA_POLICY.md): record-level VA data never enters git history.

## Reading order

| Document | What it settles |
|---|---|
| [HARNESS.md](HARNESS.md) | The output contract, evaluation tiers, folds, abstention policy, metrics, reproducibility |
| [docs/pipelines.md](docs/pipelines.md) | The P1–P7 table, the A6/A7 boundary, and the open decisions blocking pre-registration |
| [DATA_POLICY.md](DATA_POLICY.md) | What may be committed, and what enforces it |

## The one design idea

Seven arms are not seven codebases. They are plugins that declare what they are —

```python
Capabilities(trains=False, is_conventional=True, consumes=frozenset({"structured"}))
```

— and the harness reads that declaration. `trains=False` is why P1/P2 need no out-of-fold
treatment: an untrained model cannot leak. `is_conventional=True` is what makes the A6/A7
boundary mechanical instead of a convention someone remembers.

## Open, and blocking

Tracked in [docs/pipelines.md](docs/pipelines.md#open-decisions--must-be-closed-before-any-confirmatory-run):
which A6 variant is primary, the H1 margin, the A6 selection metric, the P1/P2
built-in-vs-trained knowledge base, and the P4.2 search cap.

The shipped 34-cause label space is marked `verified: false`. It was transcribed from the
literature, not read off the data. Before it is used for anything reportable:

```bash
uv run va labels verify phmrc_adult_gs34 --data <path-to-IHME-csv> --column gs_reporting
```
