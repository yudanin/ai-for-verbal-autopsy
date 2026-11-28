#!/bin/bash
# Starts the Verbal Autopsy Analyzer on a Mac (double-click this file; the first time, right-click,
# Open). Needs Docker Desktop running. Results stay in ~/va-tool.
IMAGE="${VA_TOOL_IMAGE:-ghcr.io/yudanin/va-tool:latest}"
FOLDER="$HOME/va-tool"
URL="http://127.0.0.1:3000/tool"

echo "Verbal Autopsy Analyzer"
if ! docker info >/dev/null 2>&1; then
  echo "Docker is not running. Start Docker Desktop, wait until it says it is running, then"
  echo "double-click this file again."
  read -r -p "Press Return to close." _
  exit 1
fi
mkdir -p "$FOLDER"
echo "Checking for a newer version (only the changed parts are downloaded)..."
docker pull "$IMAGE" || echo "Could not check for a newer version; using the one already here."
docker rm -f va-tool >/dev/null 2>&1
if ! docker run -d --name va-tool -p 127.0.0.1:3000:3000 -v "$FOLDER:/work" "$IMAGE" >/dev/null; then
  echo "The tool could not start. Is another program using port 3000?"
  read -r -p "Press Return to close." _
  exit 1
fi
printf "Starting"
for _ in $(seq 1 60); do
  if curl -s -o /dev/null "$URL"; then break; fi
  printf "."; sleep 1
done
echo
open "$URL"
echo "The tool is open in your browser at $URL"
echo "Your results are in $FOLDER. To stop the tool: docker stop va-tool (or quit Docker Desktop)."
