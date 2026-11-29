#!/usr/bin/env bash
# Publish the built install page (scripts/build_install_site.sh) under install/ on the gh-pages
# branch, beside the run viewer. The rest of the branch is kept as it is: the new commit is the
# live gh-pages tree with only install/ replaced, on top of the live commit, so the push is a
# fast-forward and sends only the install files. GitHub Pages serves it at
# https://yudanin.github.io/ai-for-verbal-autopsy/install/ (public, though the repository is not).
#
#   scripts/publish_install.sh [SITE_DIR]   # default SITE_DIR: ~/work/va-install-site
#   scripts/publish_install.sh [SITE_DIR] --dry-run
#
# scripts/publish_viewer.sh carries install/ over from the live branch, so a viewer publish does
# not remove it.
set -euo pipefail

SITE="${1:-$HOME/work/va-install-site}"
MODE="${2:-}"
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
GIT_DIR_ABS="$(git -C "$REPO" rev-parse --absolute-git-dir)"
SITE="$(cd "$SITE" && pwd -P)"
for f in index.html downloads/verbal-autopsy-analyzer-install.pdf downloads/start-va-tool-mac.zip \
  downloads/start-va-tool.bat; do
  [ -e "$SITE/$f" ] || { echo "not a built install site: $SITE/$f is missing" >&2; exit 1; }
done

INDEX="$(mktemp)"
rm -f "$INDEX"
trap 'rm -f "$INDEX"' EXIT
export GIT_INDEX_FILE="$INDEX"
g() { git --git-dir="$GIT_DIR_ABS" "$@"; }

g fetch -q origin "+refs/heads/gh-pages:refs/remotes/origin/gh-pages"
LIVE="$(g rev-parse refs/remotes/origin/gh-pages)"
g read-tree "$LIVE"
g rm -q -r --cached --ignore-unmatch -- install >/dev/null
(cd "$SITE" && find . -type f ! -name '.DS_Store' | sed 's#^\./##' | sort) | while IFS= read -r f; do
  BLOB="$(g hash-object -w -- "$SITE/$f")"
  g update-index --add --cacheinfo "100644,$BLOB,install/$f"
done
TREE="$(g write-tree)"
if [ "$TREE" = "$(g rev-parse "$LIVE^{tree}")" ]; then
  echo "install/ is already published as built; nothing to do"
  exit 0
fi
COMMIT="$(printf 'Install page: %s\n' "$(date +%F)" | g commit-tree "$TREE" -p "$LIVE")"
echo "install/: $(g ls-tree -r --name-only "$TREE" -- install | wc -l | tr -d ' ') files; commit ${COMMIT:0:7} on gh-pages ${LIVE:0:7}"
if [ "$MODE" = "--dry-run" ]; then
  echo "dry run: nothing pushed"
  exit 0
fi
g push origin "$COMMIT:refs/heads/gh-pages"
g update-ref refs/remotes/origin/gh-pages "$COMMIT"
echo "published: https://yudanin.github.io/ai-for-verbal-autopsy/install/ (Pages takes a minute or two)"
