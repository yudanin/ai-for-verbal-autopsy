#!/bin/bash
# Build the inference tool's image (engines/tool/Dockerfile).
#
#   scripts/build_tool_image.sh [--packages DIR] [--tag NAME] [--platforms linux/arm64,linux/amd64]
#                               [--push]
#
# Assembles the build folder outside the repository (the packages hold trained models and are not
# in git): repo/ (the Python code, label spaces, cause maps, prompts, lock file), ui/ (the Next.js
# app without node_modules) and packages/ (each checked with `va package check` first). One
# platform builds into the local Docker; several, or --push, need docker buildx.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PACKAGES="$HOME/work/va-packages"
TAG="va-tool:dev"
PLATFORMS=""
PUSH=""
while [ $# -gt 0 ]; do
  case "$1" in
    --packages) PACKAGES="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --platforms) PLATFORMS="$2"; shift 2 ;;
    --push) PUSH=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/va-tool-build.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
echo "Build folder: $STAGE"
mkdir -p "$STAGE/repo" "$STAGE/ui" "$STAGE/packages"
rsync -a "$REPO/src" "$REPO/label_spaces" "$REPO/cause_maps" "$REPO/prompts" \
  "$REPO/pyproject.toml" "$REPO/uv.lock" "$REPO/README.md" "$STAGE/repo/"
find "$STAGE/repo" -name __pycache__ -type d -prune -exec rm -rf {} +
rsync -a --exclude node_modules --exclude .next --exclude .env.local --exclude '.env*' \
  "$REPO/va-csv-explainer/" "$STAGE/ui/"
for package in "$PACKAGES"/*/; do
  [ -f "$package/package.yaml" ] || continue
  "$REPO/.venv/bin/python" -m va.cli package check "$package" | head -1
  # Exports are private to their owner (0700); in the image the tool runs as another user, so
  # the copies are made readable to all (they hold no records, only trained models).
  rsync -a "$package" "$STAGE/packages/$(basename "$package")/"
done
chmod -R u=rwX,go=rX "$STAGE/packages"
cp "$REPO/engines/tool/Dockerfile" "$STAGE/Dockerfile"

if [ -n "$PLATFORMS" ] || [ -n "$PUSH" ]; then
  docker buildx build --platform "${PLATFORMS:-linux/arm64,linux/amd64}" -t "$TAG" \
    ${PUSH:+--push} "$STAGE"
else
  docker build -t "$TAG" "$STAGE"
fi
echo "Built $TAG"
