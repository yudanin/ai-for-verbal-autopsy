# Data policy

Record-level verbal autopsy data does not enter this repository. Not in a branch, not in
a notebook output, not "temporarily". A commit is permanent in every clone and every fork.

This applies to the data partner's extracts, and — because the same habits have to
hold before the real data arrives — to the public PHMRC/IMMCMC gold-standard file as well.
The OSU advisors receive no record-level data at all.

**One exception.** A fold file for a public label space (below) may be committed, although
record ids and causes can be read back from it. It is the only record-level artifact the
repository allows, and only for public data.

## What may be committed

| Path | Contents | Limit |
|---|---|---|
| `data/fixtures/` | Small synthetic records written for tests. No real records, ever. | Below 256 KB per file |
| `data/folds/` | Fold files for **public label spaces only**: record id, group id, stratum code, holdout flag and fold numbers, with a `.meta.yaml` that names the label space. No symptoms, no narrative. | Below 1 MB per CSV, 64 KB per meta file — room for a full public dataset; the allow-list, not size, is the control |
| `label_spaces/` | Cause lists. Public taxonomies only. | — |
| `va-csv-explainer/package.json`, `va-csv-explainer/package-lock.json`, `va-csv-explainer/tsconfig.json` | Build files of the web UI, by these exact paths, so that `npm ci` installs the locked versions. No data of any kind. | Below 256 KB per file |

Everything else with a data-shaped extension is blocked: tabular and columnar files (`.csv`,
`.parquet`, `.xlsx`, `.dta`, …), `.json`, archives, pickles, fitted model archives (`.skops`) and R serialised data (`.rds`,
`.RData`), databases (`.sqlite`, `.h5`, …) and arrays (`.npy`). The exact list is
`EXTENSIONS` in `scripts/check-no-data.sh`. The three build files above are the only `.json` files
allowed outside `data/fixtures/`; the guard matches their paths literally, so another `.json` in
`va-csv-explainer/`, or a file of the same name anywhere else, stays blocked.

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

So the control is where the file lives. **A private fold file is never committed**: it lives
beside the data, outside the working tree. Under `data/folds/` the data guard allows only
`README.md` and a fold file `folds_vN.csv` with its `folds_vN.meta.yaml`, in the exact form
`write_folds` writes:

- the meta file has only the top-level keys `write_folds` writes, each once, stays below
  64 KB, and has its CSV beside it;
- its `config` entry is a block with each `FoldConfig` key once, one plain value per line, and
  it names a label space on the allow-list (`PUBLIC_LABEL_SPACES` in
  `scripts/check-no-data.sh`, which must equal `va.folds.PUBLIC_LABEL_SPACES`; today only
  `phmrc_adult_gs34`). Another YAML spelling of the same data — flow style, a repeated key, a
  comment — is refused, because the guard's line parser and PyYAML could read it differently.
  A quoted value that spans lines is the one spelling the line parser cannot follow (below);
- the CSV has exactly the fold-file columns, in order — record id, group, stratum code,
  holdout, outer fold, then `inner_o0`, `inner_o1`, …, one per outer fold — and every row has
  one cell per column, so no other column can travel with it. A row with a quote character is
  refused: `write_folds` quotes only an id that holds a comma, a quote or a line break, so such
  ids cannot be committed.

`validate_folds`, which `build_folds`, `write_folds` and `read_folds` all run, refuses stratum
names that are not causes of the label space a scheme declares (`FoldConfig(label_space=…)`),
that are not distinct and sorted, or that no record uses, and a `mixed_groups` list that is not,
sorted, exactly the groups whose records carry more than one stratum code. `read_folds` also
refuses another column, a repeated or reordered column, a row with the wrong number of cells, a
repeated meta key, and a meta key `write_folds` never writes.

**What the line checks cannot check** is the content of the cells, the values in the meta file
outside its `config` block, a quoted meta value that spans lines, and where the records come
from. A hand-edited meta file can use such a quoted value to show the line checks a public label
space while PyYAML reads another. So two more checks read fold files with `read_folds`, as
PyYAML reads them, and refuse one whose label space is not public (`fold_file_commit_problem` in
`va/folds.py`):

- the pre-commit hook reads every staged fold file from the index, when a Python that can import
  `va` is available (`VA_GUARD_PYTHON`, a path or a command on `PATH`; the repository's `.venv`;
  or for a worktree the main checkout's `.venv`; in that order). A `VA_GUARD_PYTHON` that cannot
  import `va` is skipped with a note. The read imports the checkout's own `src/`, and a read that
  fails for any reason blocks the commit. Without such a Python, the hook says it checked line by
  line only;
- a test that CI runs (`test_every_fold_file_in_the_repository_reads_back_as_public` in
  `tests/test_folds.py`) reads every fold file in `data/folds/`. CI runs after a push, so a
  failure there means the file has already reached GitHub: handle it as data committed anyway
  (below).

A well-formed fold file that declares `phmrc_adult_gs34` but holds private record ids, or text in
its id columns or in a meta list, passes all three. Declaring a public label space for private
data is the one mistake left to the person building the folds.

## Results are data

`results/` holds run outputs and is excluded in full. A prediction set is a per-record
probability vector over causes, keyed by record id, so it is record-level data and this
policy applies to it exactly as it applies to the partner's extract. "Just numbers" is not an
exemption: a row that can be joined back to a death is the thing being protected. The result
store (`va/store.py`) refuses any folder inside the repository, and `va folds build` refuses to
write a fold file there unless its label space is public.

Anything that leaves the machine — a report for the team, a table for the data partner or the OSU
advisors — carries aggregates, never rows.

The run viewer ([docs/run-viewer.md](docs/run-viewer.md)) follows the same rule. Its site holds
run summaries (`va/report.py`): scores, configurations and selection scores, with no record id,
narrative or per-record prediction. Since 2026-12-16 the summaries are open: anyone with the
link can read them (`viewer-open-summaries` in [docs/decisions.md](docs/decisions.md)). A site
built without `--open` encrypts them with the access code instead. The site is published from its
own `gh-pages` branch, never from `main`. The per-record tables below are always encrypted with
the code. The site's address is public, so the code is their protection: share it outside the
repository and never write it into it.

**One exception, for public data only** (decided 2026-09-30, `viewer-phmrc-records` in
[docs/decisions.md](docs/decisions.md)). The site may carry a per-record table of the prompted
arm's answers — record id, narrative, the physician's cause, the model's causes, its reasoning —
in encrypted files beside the summaries, one per run (`records/<config hash>.enc`). `va/records.py` writes it only
for a label space in `PUBLIC_LABEL_SPACES` (today `phmrc_adult_gs34`), and only when `va site
build` is run with `--records`. The PHMRC narratives are public (IHME GHDx), and the code keeps
the table off the open web. Nothing about this exception reaches private data: for any other label
space the build refuses, and the file stays on `gh-pages`, never on `main`.

## Where the real data lives

Outside the working tree, at a path given in a local config file that is itself gitignored.
Pipelines take the data path from config; nothing in `src/` hard-codes a location. This is
also what makes swapping in the partner's data a config change rather than a rewrite.

## Enforcement

Two mechanisms, because one is bypassable:

1. **Pre-commit hook** — `scripts/install-hooks.sh` points `core.hooksPath` at `.githooks/`.
   Run it once per clone. Hooks are not transferred by `git clone`.
2. **CI job `data-guard`** — runs `scripts/check-no-data.sh --tracked` on every push and
   pull request, and fails the build. `--no-verify` gets past the hook, not past this.

Both call the same script, so there is one definition of the rule. Both read what git
commits — the index — rather than the working copy, so a file edited after `git add` cannot
hide what is staged. One difference: the hook's `--staged` mode also reads staged fold files with
`read_folds` when it finds a project Python. CI makes that read in its test job, not in the
`data-guard` job (see "What the line checks cannot check" above).

## If data is committed anyway

Do not just `git rm` it — the blob stays in history. Stop, tell the team, and rewrite
history (`git filter-repo`) before the branch is pushed anywhere else. If it already
reached GitHub, treat the data as disclosed and notify the data owner; deleting the repository does
not undo a fetch.

## Fixtures

Prefer generating synthetic records in code (`tests/`) over committing files. A fixture
file is justified only when the format itself is what is under test — a malformed header,
an encoding quirk, an odd missingness pattern. The IMMCMC codebook is `latin-1`, not UTF-8;
that is exactly the kind of thing worth a fixture.

## Web UI runs

Pipeline UI uploads, logs, fitted artifacts and predictions are saved outside the repository.
The local UI workspace defaults to `~/va-workspace/ui-runs`; apply the same record-level
access and retention requirements there.
