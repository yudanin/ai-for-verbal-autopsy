#!/usr/bin/env bash
# Point git at the repo's tracked hooks.
#
# Hooks live in .git/hooks/, which git does not transfer on clone, so this is per-clone
# for everyone on the team. The CI data-guard job is the backstop for anyone who forgets.
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
git -C "$root" config core.hooksPath .githooks
chmod +x "$root"/.githooks/* "$root"/scripts/*.sh
echo "hooks installed: core.hooksPath=.githooks"
