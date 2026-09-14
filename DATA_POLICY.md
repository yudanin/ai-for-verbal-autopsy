# Data policy

Record-level verbal autopsy data does not enter this repository. Not in a branch, not in
a notebook output, not "temporarily". A commit is permanent in every clone and every fork.

This applies to the RHSP Rakai/Kyamulibwa extracts, and — because the same habits have to
hold before the real data arrives — to the public PHMRC/IMMCMC gold-standard file as well.
The OSU advisors receive no record-level data at all.

**One exception.** A fold file for a public label space (below) may be committed, although
record ids and causes can be read back from it. It is the only record-level artifact the
repository allows, and only for public data.

## What may be committed

| Path | Contents | Limit |
|---|---|---|
| `data/fixtures/` | Small synthetic records written for tests. No real records, ever. | Below 256 KB per file |
| `data/folds/` | Fold files for **public label spaces only**: record id, group id, fold numbers and a stratum code, with a `.meta.yaml` that names the label space. No symptoms, no narrative. | Below 1 MB per CSV, 64 KB per meta file — room for a full public dataset; the allow-list, not size, is the control |
| `label_spaces/` | Cause lists. Public taxonomies only. | — |

Everything else with a data-shaped extension is blocked: tabular and columnar files (`.csv`,
`.parquet`, `.xlsx`, `.dta`, …), `.json`, archives, pickles and R serialised data (`.rds`,
`.RData`), databases (`.sqlite`, `.h5`, …) and arrays (`.npy`). The exact list is
`EXTENSIONS` in `scripts/check-no-data.sh`.

## Fold files and the stratum column

Folds are cause-stratified, so the stratum *is* the cause. `va/folds.py` writes the stratum
as an integer code rather than a name, and writes the code-to-cause map into the meta file
only when the caller passes `public_strata=True` — which it allows only for a public label
space.

**The code is a pseudonym, not a protection.** It is the cause's position among the causes
that occur in the data, sorted by name, so anyone who knows or can guess that list can turn it
back into the cause. A fold file for private data is therefore a table of record id to cause
of death — the labelled dataset, and the most sensitive artifact in the project — whether or
not it carries names.

So the control is where the file lives. **The RHSP fold file is never committed**: it lives
beside the data, outside the working tree. Under `data/folds/` the data guard allows only
`README.md` and a fold file `folds_vN.csv` with its `folds_vN.meta.yaml`, in the exact form
`write_folds` writes:

- the meta file has one `config` block, and that block names a label space on the allow-list
  (`PUBLIC_LABEL_SPACES` in `scripts/check-no-data.sh`, which must equal
  `va.folds.PUBLIC_LABEL_SPACES`; today only `phmrc_adult_gs34`);
- the meta file has only the top-level keys `write_folds` writes, stays below 64 KB, and has
  its CSV beside it;
- the CSV has exactly the fold-file columns, in order — record id, group, stratum code,
  holdout, outer fold, then `inner_o0`, `inner_o1`, … — so no other column can travel with it.

`validate_folds`, which `build_folds`, `write_folds` and `read_folds` all run, refuses stratum
names that are not causes of the label space a scheme declares (`FoldConfig(label_space=…)`),
and `read_folds` refuses any column a fold file never has.

**What the guard cannot check** is the content of the cells, and where the records come from.
A well-formed fold file that declares `phmrc_adult_gs34` but holds RHSP record ids, or text in
its id columns, would pass. Declaring a public label space for private data is the one mistake
left to the person building the folds.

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

Both call the same script, so there is one definition of the rule. Both read what git
commits — the index — rather than the working copy, so a file edited after `git add` cannot
hide what is staged.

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
