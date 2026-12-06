"""Where an analysis's results go: JSON beside the result store, never inside the repository.

``<out>/<set>/<method>.json`` holds the aggregates and what they were computed from (the pinned
runs, the fold scheme, the commit). Lists of record ids (the rescued cases M8 and M9 reuse) go in
``<out>/<set>/records/<method>.json``: record-level, so they stay out of the viewer and the
repository (DATA_POLICY.md).
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

from va.interpret.data import Bundle
from va.paths import refuse_inside_repository

FORMAT = "va-interpret-1"
_REPO = Path(__file__).resolve().parents[3]


def commit() -> str:
    """The repository's HEAD, with ``+dirty`` when the working tree has changes."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=_REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("+dirty" if dirty else "")


def write(
    out: str | Path,
    method: str,
    bundle: Bundle,
    results: dict[str, Any],
    records: dict[str, Any] | None = None,
) -> Path:
    """Write ``results`` (and ``records`` if any) for ``method`` on ``bundle``'s record set."""
    base = refuse_inside_repository(out, "An interpretability result") / bundle.set_name
    base.mkdir(parents=True, exist_ok=True)
    header = {
        "format": FORMAT,
        "method": method,
        "set": bundle.set_name,
        "cases": bundle.n,
        "fold_scheme": bundle.fold_scheme_hash,
        "label_space": bundle.label_space.id,
        "runs": bundle.provenance(),
        "commit": commit(),
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    path = base / f"{method}.json"
    path.write_text(json.dumps({**header, "results": results}, indent=2) + "\n", encoding="utf-8")
    if records:
        (base / "records").mkdir(exist_ok=True)
        (base / "records" / f"{method}.json").write_text(
            json.dumps({**header, "records": records}, indent=2) + "\n", encoding="utf-8"
        )
    return path


def read(out: str | Path, set_name: str, method: str, *, records: bool = False) -> dict:
    """Read back a written result (or its record lists)."""
    base = Path(out) / set_name
    path = base / "records" / f"{method}.json" if records else base / f"{method}.json"
    return json.loads(path.read_text(encoding="utf-8"))
