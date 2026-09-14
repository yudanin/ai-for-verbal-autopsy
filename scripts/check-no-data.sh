#!/usr/bin/env bash
# Mechanical enforcement of DATA_POLICY.md.
#
# Record-level VA data never enters git history. Once committed, it is in every clone
# and every fork forever, and the RHSP data-use terms do not allow that. Relying on
# memory is not a control; this script is.
#
# Allowed:
#   data/fixtures/  small synthetic fixtures, each below 256 KB.
#   data/folds/     README.md, and fold files named folds_vN.csv with their
#                   folds_vN.meta.yaml, each below 1 MB, only when the meta file's config
#                   block names a public label space in PUBLIC_LABEL_SPACES, and only when the
#                   CSV has exactly the fold-file columns. Anyone who knows which causes occur
#                   can decode the stratum code, so a fold file for private data is a
#                   record-id-to-cause table and never enters the repository. For fold files
#                   the allow-list is the control; the size limit only has to admit a public
#                   dataset (a PHMRC adult fold file is about 300-360 KB).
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
FOLD_NAME_RE='^data/folds/folds_v[0-9]+\.(csv|meta\.yaml)$'
FOLD_HEADER_RE='^record_id,group,stratum_code,holdout,outer(,inner_o[0-9]+)+$'
CONFIG_RE='^config:[[:space:]]*$'
TOP_LEVEL_RE='^[^[:space:]]'
LABEL_SPACE_RE='^[[:space:]]+label_space:[[:space:]]*([A-Za-z0-9_.-]+)[[:space:]]*$'

listing=$(mktemp)
trap 'rm -f "$listing"' EXIT
# If git fails here, set -e stops the script with git's error: the guard fails closed.
case "$MODE" in
  --staged)
    git diff --cached --name-only -z --diff-filter=ACDMRT >"$listing"
    # A staged change under data/folds/ - a deletion included - can change whether the files
    # that stay may be committed: removing a meta file leaves its CSV without one. So any
    # staged change there re-checks every fold file in the index, as CI will.
    if tr '\0' '\n' <"$listing" | grep '^data/folds/' >/dev/null; then
      git ls-files -z -- data/folds/ >>"$listing"
    fi
    ;;
  --tracked) git ls-files -z >"$listing" ;;
  *)
    echo "usage: $0 [--staged|--tracked]" >&2
    exit 2
    ;;
esac
sort -zu -o "$listing" "$listing"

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

# The meta file that governs a fold file: the file itself if it is the meta file, otherwise
# folds_vN.meta.yaml beside folds_vN.csv.
meta_for() {
  case "$1" in
    *.meta.yaml) printf '%s' "$1" ;;
    *) printf '%s' "${1%.csv}.meta.yaml" ;;
  esac
}

# True when the meta file, as staged or committed, names a label space on the allow-list in
# its top-level config block - where write_folds puts it, and nowhere else.
names_public_label_space() {
  local content line label="" in_config=0 allowed
  content=$(git show ":$1" 2>/dev/null) || return 1
  while IFS= read -r line; do
    line=${line%$'\r'}
    if [[ $line =~ $CONFIG_RE ]]; then
      in_config=1
    elif [ "$in_config" -eq 1 ]; then
      [[ $line =~ $TOP_LEVEL_RE ]] && break
      if [[ $line =~ $LABEL_SPACE_RE ]]; then
        label="${BASH_REMATCH[1]}"
        break
      fi
    fi
  done <<<"$content"
  for allowed in $PUBLIC_LABEL_SPACES; do
    [ "$label" = "$allowed" ] && return 0
  done
  return 1
}

# True when the staged or committed CSV has exactly the columns write_folds writes.
has_fold_header() {
  local header
  header=$(git show ":$1" | sed -n '1p')
  header=${header%$'\r'}
  [[ $header =~ $FOLD_HEADER_RE ]]
}

while IFS= read -r -d '' file; do
  # Deleted in the index: nothing of it will be committed.
  git cat-file -e ":$file" 2>/dev/null || continue
  case "$file" in
    data/folds/README.md)
      continue
      ;;
    data/folds/*)
      if [[ ! $file =~ $FOLD_NAME_RE ]]; then
        block "$file" "Only folds_vN.csv, folds_vN.meta.yaml and README.md may live under data/folds/."
        continue
      fi
      size=$(git cat-file -s ":$file")
      if [ "$size" -ge "$MAX_FOLD_BYTES" ]; then
        block "$file ($size bytes)" "Fold files must stay below $MAX_FOLD_BYTES bytes."
      elif ! names_public_label_space "$(meta_for "$file")"; then
        block "$file" \
          "Fold files are committed only for public label spaces ($PUBLIC_LABEL_SPACES), and its" \
          "meta file's config block does not name one. The stratum code can be decoded, so this" \
          "may be a record-id-to-cause table (DATA_POLICY.md). Keep it beside the data instead."
      elif [[ $file == *.csv ]] && ! has_fold_header "$file"; then
        block "$file" \
          "A fold file has exactly the columns record_id, group, stratum_code, holdout, outer and" \
          "inner_o0, inner_o1, ...; this one does not, so it may carry other data."
      fi
      continue
      ;;
    data/fixtures/*)
      if is_data_file "$file"; then
        size=$(git cat-file -s ":$file")
        if [ "$size" -ge "$MAX_FIXTURE_BYTES" ]; then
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
