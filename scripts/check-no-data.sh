#!/usr/bin/env bash
# Mechanical enforcement of DATA_POLICY.md.
#
# Record-level VA data never enters git history. Once committed, it is in every clone
# and every fork forever, and the RHSP data-use terms do not allow that. Relying on
# memory is not a control; this script is.
#
# Allowed:
#   data/fixtures/  small synthetic fixtures, each below 256 KB.
#   data/folds/     fold files and their .meta.yaml (record id, group id, fold numbers and a
#                   stratum code), each below 1 MB, and only when the meta file names a public
#                   label space in PUBLIC_LABEL_SPACES. Anyone with the label space can decode
#                   the stratum code, so a fold file for private data is a record-id-to-cause
#                   table and never enters the repository. For fold files the allow-list is
#                   the control; the size limit only has to admit a public dataset (a PHMRC
#                   adult fold file is about 360 KB).
# Everything else with a data-shaped extension (EXTENSIONS) is blocked.
#
# Both modes read what git commits - the index - not the working copy, so a file edited
# after `git add` cannot hide what is staged.
#
# Usage:
#   scripts/check-no-data.sh            # check files staged for commit (pre-commit hook)
#   scripts/check-no-data.sh --tracked  # check everything tracked in the repo (CI)

set -euo pipefail
export LC_ALL=C # compare path bytes, whatever the user's locale

MODE="${1:---staged}"
EXTENSIONS='\.(csv|tsv|parquet|feather|arrow|orc|avro|xlsx|xls|ods|dta|sav|sas7bdat|json|jsonl|ndjson|zip|gz|tgz|bz2|xz|zst|7z|rar|tar|db|sqlite|sqlite3|duckdb|h5|hdf5|mdb|accdb|pkl|pickle|joblib|rds|rda|rdata|npy|npz)$'
MAX_FIXTURE_BYTES=$((256 * 1024))
MAX_FOLD_BYTES=$((1024 * 1024))
# Label spaces whose fold files may be committed. Must equal va.folds.PUBLIC_LABEL_SPACES;
# tests/test_data_guard.py checks that.
PUBLIC_LABEL_SPACES="phmrc_adult_gs34"

listing=$(mktemp)
trap 'rm -f "$listing"' EXIT
# If git fails here, set -e stops the script with git's error: the guard fails closed.
case "$MODE" in
  --staged) git diff --cached --name-only -z --diff-filter=ACMRT >"$listing" ;;
  --tracked) git ls-files -z >"$listing" ;;
  *)
    echo "usage: $0 [--staged|--tracked]" >&2
    exit 2
    ;;
esac

fail=0

block() {
  local line
  echo "BLOCKED: $1"
  shift
  for line in "$@"; do echo "  $line"; done
  fail=1
}

is_data_file() {
  local lower
  lower=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
  [[ $lower =~ $EXTENSIONS ]]
}

# The meta file that governs a file under data/folds/: the file itself if it is a meta file,
# otherwise folds_vN.meta.yaml beside folds_vN.csv.
meta_for() {
  case "$1" in
    *.meta.yaml | *.meta.yml) printf '%s' "$1" ;;
    *) printf '%s' "${1%.*}.meta.yaml" ;;
  esac
}

# True when the meta file, as staged or committed, names a label space on the allow-list.
names_public_label_space() {
  local content line label="" allowed
  local re='^[[:space:]]*label_space:[[:space:]]*([A-Za-z0-9_.-]+)[[:space:]]*$'
  content=$(git show ":$1" 2>/dev/null) || return 1
  while IFS= read -r line; do
    if [[ $line =~ $re ]]; then
      label="${BASH_REMATCH[1]}"
      break
    fi
  done <<<"$content"
  for allowed in $PUBLIC_LABEL_SPACES; do
    [ "$label" = "$allowed" ] && return 0
  done
  return 1
}

while IFS= read -r -d '' file; do
  case "$file" in
    data/folds/README.md)
      continue
      ;;
    data/folds/*)
      size=$(git cat-file -s ":$file")
      if [ "$size" -gt "$MAX_FOLD_BYTES" ]; then
        block "$file ($size bytes)" "Fold files must stay below $MAX_FOLD_BYTES bytes."
      elif ! names_public_label_space "$(meta_for "$file")"; then
        block "$file" \
          "Fold files are committed only for public label spaces ($PUBLIC_LABEL_SPACES)," \
          "and its meta file does not name one. The stratum code can be decoded, so this may" \
          "be a record-id-to-cause table (DATA_POLICY.md). Keep it beside the data instead."
      fi
      continue
      ;;
    data/fixtures/*)
      if is_data_file "$file"; then
        size=$(git cat-file -s ":$file")
        if [ "$size" -gt "$MAX_FIXTURE_BYTES" ]; then
          block "$file ($size bytes)" \
            "Fixtures must stay below $MAX_FIXTURE_BYTES bytes. A real extract is never" \
            "this small; if this is genuinely a fixture, shrink it or generate it in code."
        fi
      fi
      continue
      ;;
  esac
  if is_data_file "$file"; then
    block "$file" "Data files may only live under data/fixtures/ or data/folds/ (DATA_POLICY.md)."
  fi
done <"$listing"

if [ "$fail" -ne 0 ]; then
  echo
  echo "Refusing to proceed: record-level data never enters git history (DATA_POLICY.md)."
  echo "If a file is wrongly blocked, change this script and DATA_POLICY.md together in a"
  echo "reviewed commit. --no-verify gets past the hook, not past the CI job."
  exit 1
fi

echo "data guard: ok"
