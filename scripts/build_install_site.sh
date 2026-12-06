#!/bin/bash
# Build the install page for users: site/install/ → a folder ready to publish under install/ on
# the project's GitHub Pages site.
#
#   scripts/build_install_site.sh [OUT]        # default OUT: ~/work/va-install-site (made new)
#
# OUT gets index.html and images/ from site/install/, and downloads/ with:
#   start-va-tool-mac.zip     engines/tool/start-va-tool.command, zipped so it keeps its
#                             permission to run (a browser download of the bare file loses it)
#   start-va-tool.bat         engines/tool/start-va-tool.bat with Windows line endings
#   verbal-autopsy-analyzer-install.pdf
#                             the same page printed by Chrome (headless), with the download links
#                             written out as full addresses (SITE_URL), so the PDF stands alone
# OUT is outside the repository: Chrome cannot write into the Google Drive folder.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$HOME/work/va-install-site}"
SITE_URL="${SITE_URL:-https://yudanin.github.io/ai-for-verbal-autopsy/install/}"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"

case "$OUT" in "$REPO"*) echo "OUT must be outside the repository" >&2; exit 2 ;; esac
rm -rf "$OUT"
mkdir -p "$OUT/downloads"
cp "$REPO/site/install/index.html" "$OUT/"
cp -R "$REPO/site/install/images" "$OUT/"

# The Mac start script, zipped with its permission to run.
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/va-install.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
cp "$REPO/engines/tool/start-va-tool.command" "$STAGE/"
chmod 755 "$STAGE/start-va-tool.command"
(cd "$STAGE" && zip -q -X "$OUT/downloads/start-va-tool-mac.zip" start-va-tool.command)

# The Windows start script, with Windows line endings.
perl -pe 's/\r?\n/\r\n/' "$REPO/engines/tool/start-va-tool.bat" > "$OUT/downloads/start-va-tool.bat"

# The PDF: the same page, its download links written out in full.
sed -e "s#href=\"downloads/#href=\"${SITE_URL}downloads/#g" -e "s#href=\"\./\"#href=\"${SITE_URL}\"#g" \
  "$OUT/index.html" > "$OUT/print.html"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$OUT/downloads/verbal-autopsy-analyzer-install.pdf" "file://$OUT/print.html" \
  2>/dev/null | grep -v "^$" || true
rm "$OUT/print.html"
[ -s "$OUT/downloads/verbal-autopsy-analyzer-install.pdf" ] || { echo "the PDF was not made" >&2; exit 1; }

echo "Built $OUT:"
(cd "$OUT" && find . -type f | sort | while read -r f; do printf "  %-48s %s\n" "$f" "$(du -h "$f" | cut -f1)"; done)
