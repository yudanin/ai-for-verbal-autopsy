#!/usr/bin/env bash
# Mechanical enforcement of DATA_POLICY.md.
#
# Record-level VA data never enters git history. Once committed, it is in every clone
# and every fork forever, and the data partner's data-use terms do not allow that. Relying on
# memory is not a control; this script is.
#
# Allowed:
#   data/fixtures/  small synthetic fixtures, each below 256 KB.
#   data/folds/     README.md, and fold files named folds_vN.csv with their folds_vN.meta.yaml,
#                   in the exact form write_folds writes (DATA_POLICY.md lists the rules), whose
#                   config block names a public label space in PUBLIC_LABEL_SPACES. Anyone who
#                   knows which causes occur can decode the stratum code, so a fold file for
#                   private data is a record-id-to-cause table and never enters the repository.
#                   For fold files the allow-list is the control; the 1 MB limit only has to
#                   admit a public dataset (a PHMRC adult fold file is about 200-350 KB,
#                   depending on the record ids).
#   va-csv-explainer/package.json, package-lock.json and tsconfig.json
#                   build files of the web UI, by these exact paths, each below 256 KB, so that
#                   `npm ci` installs the locked versions. Not a folder or a pattern: every other
#                   .json, in that folder too, stays blocked.
# Everything else with a data-shaped extension (EXTENSIONS) is blocked.
#
# What the line checks cannot check: the cell values of a fold file, the values in its meta file
# outside the config block, a quoted meta value that spans lines, and where its records come
# from. For the quoted value, --staged mode also reads each staged fold file with read_folds when
# a Python that can import va is available (VA_GUARD_PYTHON, a path or a command on PATH; the
# repository's .venv; or for a worktree the main checkout's .venv), and tests/test_folds.py reads
# every fold file in data/folds/ the same way in CI.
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
EXTENSIONS='\.(csv|tsv|parquet|feather|arrow|orc|avro|xlsx|xls|ods|dta|sav|sas7bdat|json|jsonl|ndjson|zip|gz|tgz|bz2|xz|zst|7z|rar|tar|db|sqlite|sqlite3|duckdb|h5|hdf5|mdb|accdb|pkl|pickle|joblib|skops|rds|rda|rdata|npy|npz)$'
MAX_BUILD_BYTES=$((256 * 1024))
MAX_FIXTURE_BYTES=$((256 * 1024))
MAX_FOLD_BYTES=$((1024 * 1024))
MAX_META_BYTES=$((64 * 1024))
MAX_BUILD_BYTES=$((256 * 1024))
# Label spaces whose fold files may be committed. Must equal va.folds.PUBLIC_LABEL_SPACES;
# tests/test_data_guard.py checks that.
PUBLIC_LABEL_SPACES="phmrc_adult_gs34"
FOLD_NAME_RE='^data/folds/folds_v[0-9]+\.(csv|meta\.yaml)$'
FOLD_HEADER_RE='^record_id,group,stratum_code,holdout,outer(,inner_o[0-9]+)+$'
# The top-level keys write_folds writes, and the keys of its config block, in order. Must equal
# va.folds.META_KEYS and FoldConfig.as_dict(); tests/test_data_guard.py checks that.
META_KEYS="version hash n_records n_holdout config thin_strata holdout_missing_strata mixed_groups stratum_names stratum_names_note"
CONFIG_KEYS="n_outer n_inner holdout_fraction seed public_strata label_space"
TOP_LEVEL_RE='^[^[:space:]]'
TOP_KEY_RE='^([a-z_]+):(.*)$'
LIST_ITEM_RE='^- '
# A config entry as yaml.safe_dump writes it: two spaces, a key, one plain value.
CONFIG_ENTRY_RE='^  ([a-z_]+): ([^[:space:]]+)$'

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
fold_python=""
fold_python_looked=0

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

# True when the word $1 is in the space-separated list $2.
has_word() {
  case " $2 " in *" $1 "*) return 0 ;; esac
  return 1
}

# Prints why a fold meta file, as staged or committed, may not be committed; nothing if it may.
# Every top-level key must be a plain write_folds key, once. The config block must be in the form
# yaml.safe_dump writes: a block with each FoldConfig key once, one plain value per line. Inside
# the config block any other spelling - flow style, a repeated or quoted key, an anchor, a
# comment - is refused, because this line parser and PyYAML could read it differently. Values
# outside the config block are not checked. A quoted value that spans lines is the one spelling
# this parser cannot follow; see the header.
fold_meta_problem() {
  local meta="$1" content line key value size allowed
  local label="" in_config=0 top_seen="" config_seen=""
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
      if [[ $line =~ $LIST_ITEM_RE ]]; then
        continue
      fi
      if [[ ! $line =~ $TOP_KEY_RE ]]; then
        echo "$meta has a top-level entry write_folds never writes"
        return
      fi
      key=${BASH_REMATCH[1]}
      value=${BASH_REMATCH[2]}
      if ! has_word "$key" "$META_KEYS"; then
        echo "$meta has a top-level entry write_folds never writes"
        return
      fi
      if has_word "$key" "$top_seen"; then
        echo "$meta repeats the top-level key $key"
        return
      fi
      top_seen="$top_seen $key"
      if [ "$key" = config ]; then
        if [[ ! $value =~ ^[[:space:]]*$ ]]; then
          echo "the config entry of $meta is not a block in the form write_folds writes"
          return
        fi
        in_config=1
      fi
    elif [ "$in_config" -eq 1 ]; then
      if [[ ! $line =~ $CONFIG_ENTRY_RE ]]; then
        echo "the config block of $meta is not in the form write_folds writes"
        return
      fi
      key=${BASH_REMATCH[1]}
      value=${BASH_REMATCH[2]}
      if ! has_word "$key" "$CONFIG_KEYS" || has_word "$key" "$config_seen"; then
        echo "the config block of $meta is not in the form write_folds writes"
        return
      fi
      config_seen="$config_seen $key"
      if [ "$key" = label_space ]; then
        label=$value
      fi
    fi
  done <<<"$content"
  for key in version hash config; do
    if ! has_word "$key" "$top_seen"; then
      echo "$meta has no $key, and write_folds always writes one"
      return
    fi
  done
  for key in $CONFIG_KEYS; do
    if ! has_word "$key" "$config_seen"; then
      echo "the config block of $meta has no $key"
      return
    fi
  done
  for allowed in $PUBLIC_LABEL_SPACES; do
    [ "$label" = "$allowed" ] && return
  done
  echo "the config block of $meta does not name a public label space ($PUBLIC_LABEL_SPACES)"
}

# Prints why a fold CSV, as staged or committed, is not in the form write_folds writes; nothing
# if it is. Its meta file has already passed fold_meta_problem, so the config block holds
# n_outer exactly once. The header is record_id, group, stratum_code, holdout, outer, then
# inner_o0 ... one per outer fold, and every row has one cell per column. csv.writer quotes a
# record id that holds a comma, a quote or a line break; rather than parse CSV quoting, any
# quote character is refused, so such ids cannot be committed.
fold_csv_problem() {
  local csv="$1" meta="$2" n_outer header i
  local -a fields
  n_outer=$(git show ":$meta" | tr -d '\r' |
    awk '/^config:/ { c = 1; next } /^[^ ]/ { c = 0 } c && $1 == "n_outer:" { print $2 }')
  if [[ ! $n_outer =~ ^[1-9][0-9]*$ ]] || [ "$n_outer" -lt 2 ]; then
    echo "the config block of $meta has no usable n_outer"
    return
  fi
  header=$(git show ":$csv" | sed -n '1p')
  header=${header%$'\r'}
  IFS=, read -r -a fields <<<"$header"
  if [[ ! $header =~ $FOLD_HEADER_RE ]] || [ "${#fields[@]}" -ne $((5 + n_outer)) ]; then
    echo "it does not have exactly the columns write_folds writes, with one inner column per" \
      "outer fold ($n_outer)"
    return
  fi
  for ((i = 5; i < ${#fields[@]}; i++)); do
    if [ "${fields[$i]}" != "inner_o$((i - 5))" ]; then
      echo "it does not have exactly the columns write_folds writes:" \
        "inner_o0, inner_o1, ... in order"
      return
    fi
  done
  if ! git show ":$csv" | awk -F, -v n=$((5 + n_outer)) \
    '{ sub(/\r$/, "") } /"/ || NF != n { bad = 1; exit } END { exit bad }'; then
    echo "a row does not have exactly one cell per column, or holds a quote character"
  fi
}

# A Python that can import va, for reading staged fold files as PyYAML does. Prints it as given,
# or nothing. VA_GUARD_PYTHON comes first, and may be a path or a command on PATH such as
# python3; then the repository's .venv, or, in a worktree, the main checkout's.
find_fold_python() {
  local top common candidate resolved
  top=$(git rev-parse --show-toplevel)
  common=$(git rev-parse --path-format=absolute --git-common-dir)
  for candidate in "${VA_GUARD_PYTHON:-}" "$top/.venv/bin/python" "${common%/.git}/.venv/bin/python"; do
    [ -n "$candidate" ] || continue
    resolved=$(command -v -- "$candidate" 2>/dev/null) || continue
    if [ -x "$resolved" ] &&
      PYTHONPATH="$top/src${PYTHONPATH:+:$PYTHONPATH}" "$resolved" -c "import va.folds" >/dev/null 2>&1; then
      echo "$candidate"
      return
    fi
  done
}

# Prints why a staged fold file, read from the index with va.folds.fold_file_commit_problem (that
# is, with read_folds, as PyYAML reads it), may not be committed; nothing if it may.
fold_read_problem() {
  local csv="$1" meta="$2" tmp top out
  top=$(git rev-parse --show-toplevel)
  tmp=$(mktemp -d)
  git show ":$csv" >"$tmp/${csv##*/}"
  git show ":$meta" >"$tmp/${meta##*/}"
  if ! out=$(PYTHONPATH="$top/src${PYTHONPATH:+:$PYTHONPATH}" "$fold_python" -c \
    'import sys; from va.folds import fold_file_commit_problem as f; r = f(sys.argv[1]); print(r or ""); sys.exit(1 if r else 0)' \
    "$tmp/${csv##*/}" 2>&1); then
    out=${out//$'\n'/ }
    if [[ -z ${out//[[:space:]]/} ]]; then
      out="the fold-file reader failed without a message"
    fi
    echo "$out"
  fi
  rm -rf "$tmp"
}

while IFS= read -r -d '' file; do
  # Deleted in the index: nothing of it will be committed.
  git cat-file -e ":$file" 2>/dev/null || continue
  case "$file" in
    # Literal paths, not patterns: adding one here needs DATA_POLICY.md in the same commit.
    va-csv-explainer/package.json | va-csv-explainer/package-lock.json | va-csv-explainer/tsconfig.json)
      size=$(git cat-file -s ":$file")
      if [ "$size" -ge "$MAX_BUILD_BYTES" ]; then
        block "$file ($size bytes)" "A build file must stay below $MAX_BUILD_BYTES bytes."
      fi
      continue
      ;;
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
        if [ -z "$problem" ]; then
          problem=$(fold_csv_problem "$file" "${file%.csv}.meta.yaml")
        fi
        if [ -z "$problem" ] && [ "$MODE" = --staged ]; then
          if [ "$fold_python_looked" -eq 0 ]; then
            fold_python=$(find_fold_python)
            fold_python_looked=1
            if [ -n "${VA_GUARD_PYTHON:-}" ] && [ "$fold_python" != "$VA_GUARD_PYTHON" ]; then
              echo "data guard: note: VA_GUARD_PYTHON ($VA_GUARD_PYTHON) cannot import va,"
              echo "  so it was not used."
            fi
            if [ -z "$fold_python" ]; then
              echo "data guard: note: no Python that can import va was found, so staged fold files were"
              echo "  checked line by line only (DATA_POLICY.md). Set VA_GUARD_PYTHON to read them too."
            fi
          fi
          if [ -n "$fold_python" ]; then
            problem=$(fold_read_problem "$file" "${file%.csv}.meta.yaml")
          fi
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
