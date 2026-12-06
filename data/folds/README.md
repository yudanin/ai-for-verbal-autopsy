# Fold files

Fold files for **public label spaces only**: `folds_vN.csv` (record id, group id, stratum
code, holdout flag and fold numbers — no other column) with a `folds_vN.meta.yaml` whose
config names the label space. No symptoms, no narratives.

The `N` in `folds_vN` numbers the scheme: a new scheme is a new file with a new `N`. The
`version` in the meta file is the fold-file format (`FOLD_FILE_VERSION` in `va/folds.py`), a
separate number, so `folds_v1` can carry `version: 2`.

The stratum code can be decoded by anyone who knows which causes occur in the data, so a fold
file for private data — a partner's extract — never goes here. See `DATA_POLICY.md`;
`scripts/check-no-data.sh` enforces it.
