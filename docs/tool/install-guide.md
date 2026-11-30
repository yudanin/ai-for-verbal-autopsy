# Verbal Autopsy Analyzer: install guide

The tool runs in a container on your own computer and opens in your web browser. You install one
program, Docker Desktop; everything else (Python, the models, the web page) comes inside the tool.

**Status:** draft. Each step below is to be checked on a real Mac and a real Windows 11 PC before
the guide is given to users (acceptance test 8).

## What you need

| | Mac | Windows |
|---|---|---|
| Computer | macOS on Apple Silicon or Intel | Windows 10 or 11, 64-bit, with virtualization turned on in the BIOS (it usually is) |
| Memory | 16 GB | 16 GB |
| Disk | about 4 GB free | about 4 GB free |
| Rights | an administrator account, for installing Docker only | the same |
| Internet | to download the tool once, and for each run of an online model, which asks Claude (Two-model fusion, online, P6.1.2; Three-model fusion, online, P6.1.3) | the same |

## 1. Install Docker Desktop (once)

**Mac**

1. Download Docker Desktop for Mac from docker.com (choose Apple chip or Intel chip) and install it.
2. Open Docker Desktop. In Settings, Resources, give it at least 8 GB of memory.

**Windows**

1. Open PowerShell as administrator and run `wsl --install`, then restart the computer.
2. Download Docker Desktop for Windows from docker.com and install it with the WSL 2 option.
3. Open Docker Desktop. With 16 GB of memory the default settings are enough.

Docker Desktop is free for personal use, education, and organisations with fewer than 250 staff
and less than $10 million in revenue. A larger organisation needs a paid plan, or a free program
that runs the same containers (Rancher Desktop or Podman Desktop).

## 2. Get the start script (once)

Copy the start script for your computer from the project: `start-va-tool.command` on a Mac,
`start-va-tool.bat` on Windows. Put it anywhere, for example on the desktop.

## 3. Start the tool (each time)

1. Start Docker Desktop and wait until it says it is running.
2. Double-click the start script.
   - **Mac:** the first time, macOS may refuse to open it. Right-click it, choose Open, then Open.
   - **Windows:** the first time, Windows may show "Windows protected your PC". Choose More info,
     then Run anyway.
3. The first start downloads the tool (about 1.5 GB). Later starts download only what changed.
4. Your browser opens at http://127.0.0.1:3000/tool. The page answers on your computer only.

**Without the script** (for those who prefer typing), in a terminal:

```bash
docker run --rm -p 127.0.0.1:3000:3000 -v "$HOME/va-tool:/work" ghcr.io/yudanin/va-tool:latest
```

In Windows PowerShell, the folder part is `-v "${env:USERPROFILE}\va-tool:/work"`.

## Where your files are

Everything the tool keeps is in one folder: `va-tool` in your home folder (`~/va-tool` on a Mac,
`%USERPROFILE%\va-tool` on Windows).

| Folder | What it holds |
|---|---|
| `runs/` | every run: your uploaded files, the check report, the results |
| `models/` | model packages you added |
| `cache/` | the narrative model e5 (1.3 GB), downloaded the first time you run a model with it (Three-model fusion, online, P6.1.3; Two-model fusion, offline, P6.1.6) |

These are records of deaths: keep the folder under the same rules as the data you put in.

## Update, stop, uninstall

- **Update:** the start script checks for a newer version each time. Your runs and the e5 download
  stay.
- **Stop:** quit Docker Desktop, or run `docker stop va-tool`.
- **Uninstall:** in Docker Desktop, Images, delete `va-tool`. To remove your runs too, delete the
  `va-tool` folder.

## If something goes wrong

| What you see | What to do |
|---|---|
| "Docker is not running" | Start Docker Desktop and wait until it says it is running |
| "Is another program using port 3000?" | Close the other program, or stop an earlier tool with `docker stop va-tool` |
| The browser shows nothing after a minute | In Docker Desktop, Containers, open `va-tool` and read its log |
