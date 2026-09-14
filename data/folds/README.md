# Fold files

Fold files for **public label spaces only**: `folds_vN.csv` (record id, group id, stratum
code, holdout flag and fold numbers — no other column) with a `folds_vN.meta.yaml` whose
config names the label space. No symptoms, no narratives.

The stratum code can be decoded by anyone who knows which causes occur in the data, so a fold
file for private data — the RHSP extract — never goes here. See `DATA_POLICY.md`;
`scripts/check-no-data.sh` enforces it.
