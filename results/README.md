# Results

Run outputs: prediction sets, metric tables, reports.

**Nothing in here is committed.** A prediction set is a per-record probability vector over
causes, keyed by record id. That is record-level data, and DATA_POLICY.md applies to it
exactly as it applies to the partner's extract — a result file is not "just numbers".

Two mechanisms already cover this directory: `.gitignore` excludes it, and
`scripts/check-no-data.sh` blocks data-shaped files outside `data/fixtures/` and
`data/folds/`. This file is the only thing in here git tracks.

For anything that leaves the machine — a report for the team, a table for the data partner or the OSU
advisors — export aggregates, never rows.
