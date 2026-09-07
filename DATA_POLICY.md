# Data policy

Record-level verbal autopsy data does not enter this repository. Not in a branch, not in
a notebook output, not "temporarily". A commit is permanent in every clone and every fork.

This applies to the RHSP Rakai/Kyamulibwa extracts, and — because the same habits have to
hold before the real data arrives — to the public PHMRC/IMMCMC gold-standard file as well.
The OSU advisors receive no record-level data at all.

## What may be committed

| Path | Contents | Limit |
|---|---|---|
| `data/fixtures/` | Small synthetic records written for tests. No real records, ever. | 256 KB per file |
| `data/folds/` | Fold assignment files: record id, group id, fold numbers, and an **opaque stratum code**. No symptoms, no narrative, no cause name. | 256 KB per file |
| `label_spaces/` | Cause lists. Public taxonomies only. | — |

Everything else with a data-shaped extension (`.csv`, `.parquet`, `.xlsx`, `.dta`, `.json`,
archives, pickles, databases, `.npy`) is blocked.

## Fold files and the stratum column

Folds are cause-stratified, so the stratum *is* the cause. A fold file carrying cause names
is a table of record id to cause of death — the labelled dataset, and the most sensitive
artifact in the project. So `va/folds.py` writes the stratum as an opaque integer, and
writes the code-to-cause map into the meta file only when the caller passes
`public_strata=True`.

True for the public PHMRC work. **False for the RHSP extract, whose fold file is not
committed at all** — it lives beside the data, outside the working tree. The size limit
above is not the control here; the control is that the file never contains a cause name.

## Results are data

`results/` holds run outputs and is excluded in full. A prediction set is a per-record
probability vector over causes, keyed by record id, so it is record-level data and this
policy applies to it exactly as it applies to the RHSP extract. "Just numbers" is not an
exemption: a row that can be joined back to a death is the thing being protected.

Anything that leaves the machine — a report for the team, a table for RHSP or the OSU
advisors — carries aggregates, never rows.

## Where the real data lives

Outside the working tree, at a path given in a local config file that is itself gitignored.
Pipelines take the data path from config; nothing in `src/` hard-codes a location. This is
also what makes the RHSP swap a config change rather than a rewrite.

## Enforcement

Two mechanisms, because one is bypassable:

1. **Pre-commit hook** — `scripts/install-hooks.sh` points `core.hooksPath` at `.githooks/`.
   Run it once per clone. Hooks are not transferred by `git clone`.
2. **CI job `data-guard`** — runs `scripts/check-no-data.sh --tracked` on every push and
   pull request, and fails the build. `--no-verify` gets past the hook, not past this.

Both call the same script, so there is one definition of the rule.

## If data is committed anyway

Do not just `git rm` it — the blob stays in history. Stop, tell the team, and rewrite
history (`git filter-repo`) before the branch is pushed anywhere else. If it already
reached GitHub, treat the data as disclosed and notify RHSP; deleting the repository does
not undo a fetch.

## Fixtures

Prefer generating synthetic records in code (`tests/`) over committing files. A fixture
file is justified only when the format itself is what is under test — a malformed header,
an encoding quirk, an odd missingness pattern. The IMMCMC codebook is `latin-1`, not UTF-8;
that is exactly the kind of thing worth a fixture.
