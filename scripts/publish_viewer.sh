#!/usr/bin/env bash
# Publish a built run-viewer site to the gh-pages branch as one fresh commit that replaces the
# branch (docs/run-viewer.md). No second working folder is needed: the site folder is staged
# into a temporary index and committed with git's plumbing, from this repository.
#
#   scripts/publish_viewer.sh SITE_DIR            # commit and force-push gh-pages
#   scripts/publish_viewer.sh SITE_DIR --dry-run  # build the commit, compare it, push nothing
#   scripts/publish_viewer.sh SITE_DIR --batched  # for a connection that breaks big pushes
#
# SITE_DIR is what `va site build --out` wrote: index.html, data.enc (or data.json for an open
# build, --open), .nojekyll and, with --records, records/. It must lie outside the repository
# (DATA_POLICY.md).
#
# The install page for users lives beside the viewer, under install/ (scripts/publish_install.sh).
# Its files are carried over from the live gh-pages branch into each new commit, so publishing
# the viewer does not remove it.
#
# --batched (added 2026-11-14, when every push of a ~270 MB site broke with "curl 55 Broken
# pipe"): the site's files go up in small pushes, each retried, as a chain of commits on a
# temporary branch, gh-pages-upload. A run that stops part way can be started again: it builds
# on what that branch already holds and does not send those files again. Then the same fresh
# commit (the site's tree, no parent) is made on GitHub through its API with the tree that is
# already there, gh-pages is moved to it, and the temporary branch is deleted. A local commit
# with no parent cannot be pushed instead: git would send every file again, because it does
# not count files it knows the remote has only through an unrelated commit. The API step needs
# the GitHub CLI (`gh`, signed in); for a remote that is not on GitHub the commit is pushed with
# git, which sends everything once more. Settings, from the environment:
#   PUBLISH_BATCH_KB  most kilobytes per push (default 25600, about 25 MB; one file per push
#                     at least)
#   PUBLISH_TRIES     tries per push (default 6, 10 seconds apart)
set -euo pipefail

USAGE="usage: scripts/publish_viewer.sh SITE_DIR [--dry-run | --batched]"
SITE="${1:?$USAGE}"
MODE="${2:-}"
case "$MODE" in
  "" | --dry-run | --batched) ;;
  *) echo "$USAGE" >&2; exit 2 ;;
esac
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
GIT_DIR_ABS="$(git -C "$REPO" rev-parse --absolute-git-dir)"
SITE="$(cd "$SITE" && pwd -P)"

for f in index.html .nojekyll; do
  [ -e "$SITE/$f" ] || { echo "not a built site: $SITE/$f is missing" >&2; exit 1; }
done
# The summary: data.enc (locked) or data.json (open, decision viewer-open-summaries), never both.
if [ -e "$SITE/data.enc" ] && [ -e "$SITE/data.json" ]; then
  echo "not a built site: $SITE holds both data.enc and data.json" >&2; exit 1
fi
[ -e "$SITE/data.enc" ] || [ -e "$SITE/data.json" ] \
  || { echo "not a built site: $SITE has neither data.enc nor data.json" >&2; exit 1; }
case "$SITE/" in
  "$(cd "$REPO" && pwd -P)/"*) echo "the site folder must be outside the repository" >&2; exit 1 ;;
esac

INDEX="$(mktemp)"
LIST="$(mktemp)"
rm -f "$INDEX"
trap 'rm -f "$INDEX" "$LIST"' EXIT
export GIT_INDEX_FILE="$INDEX"
git_site() { git --git-dir="$GIT_DIR_ABS" --work-tree="$SITE" "$@"; }

(cd "$SITE" && git_site add -A -f -- .)
# install/ (the install page), as the live branch has it.
if git_site fetch -q origin "+refs/heads/gh-pages:refs/remotes/origin/gh-pages" 2>/dev/null; then
  git_site rm -q -r --cached --ignore-unmatch -- install >/dev/null
  git_site ls-tree -r refs/remotes/origin/gh-pages -- install |
    awk -F '\t' '{split($1, f, " "); print f[1] " " f[3] "\t" $2}' |
    git_site update-index --add --index-info
fi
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

if [ "$MODE" = "" ]; then
  if ! git_site push --force origin "$COMMIT:refs/heads/gh-pages"; then
    echo "the push failed; if a large push keeps breaking, run this again with --batched" >&2
    exit 1
  fi
  git_site update-ref refs/heads/gh-pages "$COMMIT"
  echo "published gh-pages at ${COMMIT:0:7}; the replaced commits go at the next 'git gc --prune=now'"
  exit 0
fi

# --batched
UPLOAD=gh-pages-upload
BATCH_KB="${PUBLISH_BATCH_KB:-25600}"
TRIES="${PUBLISH_TRIES:-6}"

push_retry() {
  local i=1
  while :; do
    if git_site push "$@"; then return 0; fi
    if [ "$i" -ge "$TRIES" ]; then
      echo "push failed $TRIES times; run the script again to carry on from what is uploaded" >&2
      return 1
    fi
    echo "push failed (try $i of $TRIES); trying again in 10 s" >&2
    i=$((i + 1))
    sleep 10
  done
}

# Build on what an earlier, stopped run left on the temporary branch.
PARENT=""
if git_site fetch -q origin "+refs/heads/$UPLOAD:refs/remotes/origin/$UPLOAD" 2>/dev/null; then
  PARENT="$(git_site rev-parse "refs/remotes/origin/$UPLOAD")"
  echo "carrying on from $UPLOAD at ${PARENT:0:7}"
fi

# The site's files with their sizes, cut into pushes of at most BATCH_KB (one file at least).
# Each push adds its files to the index, so each commit holds every file sent so far.
git_site ls-tree -r -l "$TREE" > "$LIST"
rm -f "$INDEX"
TOTAL="$(wc -l < "$LIST" | tr -d ' ')"
BATCH=0
SENT=0
LINE=0
while [ "$LINE" -lt "$TOTAL" ]; do
  BATCH=$((BATCH + 1))
  KB=0
  COUNT=0
  while [ "$LINE" -lt "$TOTAL" ]; do
    ENTRY="$(sed -n "$((LINE + 1))p" "$LIST")"
    SIZE_KB=$(($(printf '%s\n' "$ENTRY" | awk '{print $4}') / 1024))
    if [ "$COUNT" -gt 0 ] && [ $((KB + SIZE_KB)) -gt "$BATCH_KB" ]; then break; fi
    # ls-tree -l prints "mode type sha size<TAB>path"; the index wants "mode sha<TAB>path".
    printf '%s\n' "$ENTRY" | awk -F '\t' '{split($1, f, " "); print f[1] " " f[3] "\t" $2}' |
      git_site update-index --add --index-info
    KB=$((KB + SIZE_KB))
    COUNT=$((COUNT + 1))
    LINE=$((LINE + 1))
  done
  SENT=$((SENT + COUNT))
  PART="$(git_site write-tree)"
  if [ -z "$PARENT" ]; then
    PARENT="$(printf 'Upload part %s\n' "$BATCH" | git_site commit-tree "$PART")"
  else
    PARENT="$(printf 'Upload part %s\n' "$BATCH" | git_site commit-tree "$PART" -p "$PARENT")"
  fi
  echo "part $BATCH: $COUNT files, about $((KB / 1024)) MB ($SENT of $TOTAL files)"
  push_retry --force origin "$PARENT:refs/heads/$UPLOAD"
done

[ "$(git_site rev-parse "$PARENT^{tree}")" = "$TREE" ] ||
  { echo "the uploaded tree is not the site's tree $TREE" >&2; exit 1; }

URL="$(git_site remote get-url origin)"
SLUG="$(printf '%s\n' "$URL" | sed -n -E 's#^(https://|ssh://git@|git@)github\.com[:/]([^/]+/[^/]+)$#\2#p' | sed 's/\.git$//')"
MESSAGE="Run viewer: $(date +%F)"
if [ -n "$SLUG" ]; then
  command -v gh >/dev/null ||
    { echo "--batched needs the GitHub CLI (gh) to make the commit on GitHub" >&2; exit 1; }
  NEW="$(gh api "repos/$SLUG/git/commits" -f message="$MESSAGE" -f tree="$TREE" --jq .sha)"
  if ! gh api -X PATCH "repos/$SLUG/git/refs/heads/gh-pages" -f sha="$NEW" -F force=true >/dev/null 2>&1; then
    gh api "repos/$SLUG/git/refs" -f ref=refs/heads/gh-pages -f sha="$NEW" >/dev/null
  fi
else
  NEW="$(printf '%s\n' "$MESSAGE" | git_site commit-tree "$TREE")"
  push_retry --force origin "$NEW:refs/heads/gh-pages"
fi

git_site fetch -q origin "+refs/heads/gh-pages:refs/remotes/origin/gh-pages"
LIVE="$(git_site rev-parse refs/remotes/origin/gh-pages)"
[ "$LIVE" = "$NEW" ] && [ "$(git_site rev-parse "$LIVE^{tree}")" = "$TREE" ] ||
  { echo "gh-pages on the remote is $LIVE, not the new commit $NEW with tree $TREE" >&2; exit 1; }
git_site update-ref refs/heads/gh-pages "$NEW"
push_retry origin --delete "$UPLOAD"
git_site update-ref -d "refs/remotes/origin/$UPLOAD" 2>/dev/null || true
echo "published gh-pages at ${NEW:0:7} (in $BATCH pushes); the replaced commits go at the next 'git gc --prune=now'"
