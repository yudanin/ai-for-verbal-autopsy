#!/bin/bash
# The inference tool in development mode, for testing changes without reinstalling (design D17).
#
#   scripts/tool_dev.sh            then open http://127.0.0.1:3000/tool
#
# * Python: the repository's own .venv and src/, so a change to the Python code applies to the
#   next action in the page (each action starts a new Python process).
# * UI: copied out of the repository into ~/work/va-ui-dev (node_modules must not sit in Google
#   Drive) and kept in step every 2 seconds, so the page reloads by itself after a change.
# * Data: VA_WORK_DIR (default ~/va-tool-dev) holds runs/, models/, templates/; built-in packages
#   come from VA_PACKAGES (default ~/work/va-packages); e5 from the Hugging Face cache.
# Stop with Ctrl+C. Nothing here installs anything except the UI's npm packages, once.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
UI_COPY="${VA_UI_COPY:-$HOME/work/va-ui-dev}"
export VA_REPO_ROOT="$REPO"
export VA_PYTHON="$REPO/.venv/bin/python"
export VA_WORK_DIR="${VA_WORK_DIR:-$HOME/va-tool-dev}"
export VA_BUILTIN_MODELS="${VA_PACKAGES:-$HOME/work/va-packages}"
export VA_MODEL_CACHE="${VA_MODEL_CACHE:-$HOME/.cache/huggingface/hub}"
export VA_TOOL_BUILD=1
export NEXT_TELEMETRY_DISABLED=1

sync_ui() {
  rsync -a --delete --exclude node_modules --exclude .next --exclude .env.local \
    "$REPO/va-csv-explainer/" "$UI_COPY/"
}
mkdir -p "$UI_COPY" "$VA_WORK_DIR"
sync_ui
if [ ! -d "$UI_COPY/node_modules" ]; then
  (cd "$UI_COPY" && npm ci --no-audit --no-fund)
fi
( while sleep 2; do sync_ui; done ) &
SYNC=$!
trap 'kill $SYNC 2>/dev/null' EXIT
echo "Tool: http://127.0.0.1:3000/tool   (work folder: $VA_WORK_DIR)"
cd "$UI_COPY"
./node_modules/.bin/next dev --hostname 127.0.0.1 --port 3000
