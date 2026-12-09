#!/usr/bin/env bash
# Open the PHMRC case browser with the data loaded automatically.
#
#   scripts/phmrc_browser.sh [DATA_DIR] [FOLD_FILE]
#
# DATA_DIR defaults to $CAPSTONE/Data/phmrc-ghdx/harness_export/out (CAPSTONE as in docs/running.md).
#
# A browser page cannot read files from disk by itself, so this serves the page and links to the
# data files from a temporary folder on 127.0.0.1 only (nothing is reachable from another
# machine), opens the browser at it, and the page loads the files and shows the first case.
# Ctrl-C stops the server. The data are read where they are; nothing is copied or uploaded.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="${1:-${CAPSTONE:-}/Data/phmrc-ghdx/harness_export/out}"   # CAPSTONE: see docs/running.md
FOLDS="${2:-$HERE/../data/folds/folds_v1.csv}"
[ -f "$DATA/phmrc_harness.csv" ] || { echo "no phmrc_harness.csv in $DATA (pass the data folder as the first argument)" >&2; exit 1; }

SERVE="$(mktemp -d "${TMPDIR:-/tmp}/phmrc-browser.XXXXXX")"
trap 'rm -rf "$SERVE"' EXIT
cp "$HERE/phmrc_browser.html" "$SERVE/index.html"
for f in phmrc_harness.csv phmrc_raw_questionnaire.csv phmrc_raw_codebook.csv phmrc_harness_codebook.csv; do
  [ -f "$DATA/$f" ] && ln -s "$DATA/$f" "$SERVE/$f"
done
[ -f "$FOLDS" ] && ln -s "$FOLDS" "$SERVE/folds_v1.csv"

PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
URL="http://127.0.0.1:$PORT/"
echo "PHMRC case browser at $URL  (Ctrl-C to stop)"
# PHMRC_BROWSER_NO_OPEN=1 serves without opening a browser (for testing).
if [ -z "${PHMRC_BROWSER_NO_OPEN:-}" ]; then
  ( sleep 1; open "$URL" 2>/dev/null || xdg-open "$URL" 2>/dev/null || true ) &
fi
cd "$SERVE"
python3 -m http.server "$PORT" --bind 127.0.0.1 >/dev/null 2>&1   # not exec: the trap must remove the folder
