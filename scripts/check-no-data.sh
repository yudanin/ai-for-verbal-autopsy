#!/usr/bin/env bash
# Mechanical enforcement of DATA_POLICY.md.
#
# Record-level VA data never enters git history. Once committed, it is in every clone
# and every fork forever, and the RHSP data-use terms do not allow that. Relying on
# memory is not a control; this script is.
#
# Allowed:
#   data/fixtures/  small synthetic fixtures, each below 256 KB.
#   data/folds/     README.md, and fold files named folds_vN.csv with their folds_vN.meta.yaml,
#                   in the exact form write_folds writes: the CSV below 1 MB with exactly the
#                   fold-file columns; the meta below 64 KB with only write_folds' top-level
#                   keys and one config block that names a public label space in
#                   PUBLIC_LABEL_SPACES. Anyone who knows which causes occur can decode the
#                   stratum code, so a fold file for private data is a record-id-to-cause table
#                   and never enters the repository. For fold files the allow-list is the
#                   control; the size limit only has to admit a public dataset (a PHMRC adult
#                   fold file is about 300-360 KB, depending on the record ids).
# Everything else with a data-shaped extension (EXTENSIONS) is blocked.
#
# What this cannot check: the cell values of a fold file, and where its records come from.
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
MAX_META_BYTES=$((64 * 1024))
# Label spaces whose fold files may be committed. Must equal va.folds.PUBLIC_LABEL_SPACES;
# tests/test_data_guard.py checks that.
PUBLIC_LABEL_SPACES="phmrc_adult_gs34"
FOLD_NAME_RE='^data/folds/folds_v[0-9]+\.(csv|meta\.yaml)$'
FOLD_HEADER_RE='^record_id,group,stratum_code,holdout,outer(,inner_o[0-9]+)+$'
# The top-level keys write_folds writes, and nothing else.
META_KEYS_RE='^(version|hash|n_records|n_holdout|config|thin_strata|holdout_missing_strata|mixed_groups|stratum_names|stratum_names_note):'
CONFIG_RE='^config:[[:space:]]*$'
TOP_LEVEL_RE='^[^[:space:]]'
LIST_ITEM_RE='^- '
# label_space at the config block's own indentation (yaml.safe_dump indents by two spaces).
LABEL_SPACE_RE='^  label_space:[[:space:]]*([A-Za-z0-9_.-]+)[[:space:]]*$'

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

# Prints why a fold meta file, as staged or committed, may not be committed; nothing if it may.
fold_meta_problem() {
  local meta="$1" content line label="" in_config=0 configs=0 size allowed
  if ! git cat-file -e ":$meta" 2>/dev/null; then
    echo "there is no $meta beside it"
    return
  fi
  size=$(git cat-file -s ":$meta")
  if [ "$size" -ge "$MAX_META_BYTES" ]; then
    echo "$meta is $size bytes, and a fold meta file stays below $MAX_META_BYTES"
    return
  fi
  content=$(git show ":$meta")
  while IFS= read -r line; do
    line=${line%$'\r'}
    if [[ $line =~ $TOP_LEVEL_RE ]]; then
      in_config=0
      if [[ $line =~ $CONFIG_RE ]]; then
        in_config=1
        configs=$((configs + 1))
      elif [[ ! $line =~ $LIST_ITEM_RE ]] && [[ ! $line =~ $META_KEYS_RE ]]; then
        echo "$meta has a top-level entry write_folds never writes"
        return
      fi
    elif [ "$in_config" -eq 1 ] && [[ $line =~ $LABEL_SPACE_RE ]]; then
      label="${BASH_REMATCH[1]}"
    fi
  done <<<"$content"
  if [ "$configs" -ne 1 ]; then
    echo "$meta has $configs config blocks, and write_folds writes exactly one"
    return
  fi
  for allowed in $PUBLIC_LABEL_SPACES; do
    [ "$label" = "$allowed" ] && return
  done
  echo "the config block of $meta does not name a public label space ($PUBLIC_LABEL_SPACES)"
}

# True when the staged or committed CSV has exactly the columns write_folds writes:
# record_id, group, stratum_code, holdout, outer, then inner_o0, inner_o1, ... in order.
fold_header_ok() {
  local header i
  local -a fields
  header=$(git show ":$1" | sed -n '1p')
  header=${header%$'\r'}
  [[ $header =~ $FOLD_HEADER_RE ]] || return 1
  IFS=, read -r -a fields <<<"$header"
  [ "${#fields[@]}" -ge 7 ] || return 1
  for ((i = 5; i < ${#fields[@]}; i++)); do
    [ "${fields[$i]}" = "inner_o$((i - 5))" ] || return 1
  done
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
        continue
      fi
      if [[ $file == *.csv ]]; then
        problem=$(fold_meta_problem "${file%.csv}.meta.yaml")
        if [ -z "$problem" ] && ! fold_header_ok "$file"; then
          problem="it does not have exactly the columns write_folds writes"
        fi
      else
        problem=$(fold_meta_problem "$file")
        if [ -z "$problem" ] && ! git cat-file -e ":${file%.meta.yaml}.csv" 2>/dev/null; then
          problem="there is no ${file%.meta.yaml}.csv beside it"
        fi
      fi
      if [ -n "$problem" ]; then
        block "$file" \
          "Fold files are committed only for public label spaces, in the exact form" \
          "write_folds writes (DATA_POLICY.md); $problem. A fold file for private data" \
          "is a record-id-to-cause table. Keep it beside the data instead."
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
