# Fold files

Fold files for **public label spaces only**: record id, group id, fold numbers and a stratum
code, with a `.meta.yaml` that names the label space. No symptoms, no narratives.

The stratum code can be decoded by anyone with the label space, so a fold file for private
data — the RHSP extract — never goes here. See `DATA_POLICY.md`; `scripts/check-no-data.sh`
enforces it.
