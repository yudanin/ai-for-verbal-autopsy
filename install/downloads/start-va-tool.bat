@echo off
rem Starts the Verbal Autopsy Analyzer on Windows (double-click this file). Needs Docker Desktop
rem running. Results stay in %USERPROFILE%\va-tool.
setlocal
if "%VA_TOOL_IMAGE%"=="" (set "IMAGE=ghcr.io/yudanin/va-tool:latest") else (set "IMAGE=%VA_TOOL_IMAGE%")
set "FOLDER=%USERPROFILE%\va-tool"
set "URL=http://127.0.0.1:3000/tool"

echo Verbal Autopsy Analyzer
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Start Docker Desktop, wait until it says it is running, then
  echo double-click this file again.
  pause
  exit /b 1
)
if not exist "%FOLDER%" mkdir "%FOLDER%"
echo Checking for a newer version ^(only the changed parts are downloaded^)...
docker pull "%IMAGE%" || echo Could not check for a newer version; using the one already here.
docker rm -f va-tool >nul 2>&1
docker run -d --name va-tool -p 127.0.0.1:3000:3000 -v "%FOLDER%:/work" "%IMAGE%" >nul
if errorlevel 1 (
  echo The tool could not start. Is another program using port 3000?
  pause
  exit /b 1
)
echo Starting...
powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { Invoke-WebRequest -UseBasicParsing '%URL%' | Out-Null; break } catch { Start-Sleep 1 } }"
start "" "%URL%"
echo The tool is open in your browser at %URL%
echo Your results are in %FOLDER%. To stop the tool: docker stop va-tool (or quit Docker Desktop).
pause
