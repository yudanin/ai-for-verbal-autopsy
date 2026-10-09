#!/usr/bin/env bash
# Publish a built run-viewer site to the gh-pages branch as one fresh commit that replaces the
# branch (docs/run-viewer.md). No second working folder is needed: the site folder is staged
# into a temporary index and committed with git's plumbing, from this repository.
#
#   scripts/publish_viewer.sh SITE_DIR            # commit and force-push gh-pages
#   scripts/publish_viewer.sh SITE_DIR --dry-run  # build the commit, compare it, push nothing
#
# SITE_DIR is what `va site build --out` wrote: index.html, data.enc, .nojekyll and, with
# --records, records/. It must lie outside the repository (DATA_POLICY.md).
set -euo pipefail

SITE="${1:?usage: scripts/publish_viewer.sh SITE_DIR [--dry-run]}"
MODE="${2:-}"
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
GIT_DIR_ABS="$(git -C "$REPO" rev-parse --absolute-git-dir)"
SITE="$(cd "$SITE" && pwd -P)"

for f in index.html data.enc .nojekyll; do
  [ -e "$SITE/$f" ] || { echo "not a built site: $SITE/$f is missing" >&2; exit 1; }
done
case "$SITE/" in
  "$(cd "$REPO" && pwd -P)/"*) echo "the site folder must be outside the repository" >&2; exit 1 ;;
esac

INDEX="$(mktemp)"
rm -f "$INDEX"
trap 'rm -f "$INDEX"' EXIT
export GIT_INDEX_FILE="$INDEX"
git_site() { git --git-dir="$GIT_DIR_ABS" --work-tree="$SITE" "$@"; }

(cd "$SITE" && git_site add -A -f -- .)
TREE="$(git_site write-tree)"
COMMIT="$(printf 'Run viewer: %s\n' "$(date +%F)" | git_site commit-tree "$TREE")"
FILES="$(git_site ls-tree -r --name-only "$TREE" | wc -l | tr -d ' ')"
echo "site $SITE: $FILES files, tree $TREE, commit $COMMIT"

if [ "$MODE" = "--dry-run" ]; then
  LIVE="$(git_site rev-parse -q --verify 'refs/remotes/origin/gh-pages^{tree}' || true)"
  if [ "$TREE" = "$LIVE" ]; then
    echo "dry run: the same files as origin/gh-pages; nothing pushed"
  else
    echo "dry run: differs from origin/gh-pages (tree ${LIVE:-none}); nothing pushed"
  fi
  exit 0
fi

git_site push --force origin "$COMMIT:refs/heads/gh-pages"
git_site update-ref refs/heads/gh-pages "$COMMIT"
echo "published gh-pages at ${COMMIT:0:7}; the replaced commits go at the next 'git gc --prune=now'"
