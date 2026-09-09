#!/usr/bin/env bash
# Mechanical enforcement of DATA_POLICY.md.
#
# Record-level VA data never enters git history. Once committed, it is in every clone
# and every fork forever, and the RHSP data-use terms do not allow that. Relying on
# memory is not a control; this script is.
#
# Allowed: small synthetic fixtures under data/fixtures/, and fold assignment files
# under data/folds/ (record ids and fold numbers only, no symptoms, no narratives).
#
# Usage:
#   scripts/check-no-data.sh            # check files staged for commit (pre-commit hook)
#   scripts/check-no-data.sh --tracked  # check everything tracked in the repo (CI)

set -euo pipefail

MODE="${1:---staged}"
EXTENSIONS='\.(csv|tsv|parquet|feather|xlsx|xls|dta|sav|sas7bdat|json|jsonl|zip|gz|db|sqlite3?|pkl|pickle|npy|npz)$'
ALLOWED_PREFIXES='^(data/fixtures/|data/folds/)'
MAX_FIXTURE_BYTES=$((256 * 1024))

case "$MODE" in
  --staged)  FILES=$(git diff --cached --name-only --diff-filter=ACMR) ;;
  --tracked) FILES=$(git ls-files) ;;
  *) echo "usage: $0 [--staged|--tracked]" >&2; exit 2 ;;
esac

fail=0

while IFS= read -r file; do
  [ -z "$file" ] && continue
  if ! printf '%s' "$file" | grep -qiE "$EXTENSIONS"; then
    continue
  fi
  if ! printf '%s' "$file" | grep -qE "$ALLOWED_PREFIXES"; then
    echo "BLOCKED: $file"
    echo "  Data files may only live under data/fixtures/ or data/folds/ (DATA_POLICY.md)."
    fail=1
    continue
  fi
  # Inside the allowed directories, size is the proxy for "this is a fixture, not a dataset".
  if [ -f "$file" ]; then
    size=$(wc -c < "$file" | tr -d ' ')
    if [ "$size" -gt "$MAX_FIXTURE_BYTES" ]; then
      echo "BLOCKED: $file ($size bytes)"
      echo "  Files under data/ must stay below $MAX_FIXTURE_BYTES bytes. A real extract is"
      echo "  never this small; if this is genuinely a fixture, shrink it or generate it in code."
      fail=1
    fi
  fi
done <<< "$FILES"

# Fold meta files are YAML, so the extension check above does not see them. The risk is
# narrow and specific: a fold meta written with public_strata=true carries the stratum ->
# cause map, which turns the fold CSV beside it into a record-id-to-cause table. YAML is not
# blocked wholesale — label_spaces/*.yaml must stay committable.
while IFS= read -r file; do
  [ -z "$file" ] && continue
  case "$file" in
    data/folds/*.meta.yaml|data/folds/*.meta.yml) ;;
    *) continue ;;
  esac
  [ -f "$file" ] || continue
  if grep -qE '^stratum_names:[[:space:]]*(\[[[:space:]]*[^][:space:]]|$)' "$file"; then
    echo "BLOCKED: $file"
    echo "  This fold meta carries a stratum -> cause map, which makes the fold file beside"
    echo "  it a record-id-to-cause table (DATA_POLICY.md). Rebuild it with"
    echo "  public_strata=false, or if the taxonomy is genuinely public, commit with"
    echo "  --no-verify and say so in the commit message."
    fail=1
  fi
done <<< "$FILES"

if [ "$fail" -ne 0 ]; then
  echo
  echo "Refusing to proceed. If you are certain this file is safe, say so explicitly:"
  echo "  git commit --no-verify        (and explain the exception in the commit message)"
  exit 1
fi

echo "data guard: ok"
