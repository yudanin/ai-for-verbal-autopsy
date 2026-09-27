"""Build manifests for generated datasets: what went in, what came out, how to check it.

"Document exactly how it was built" is only true if it can be checked. A written description
can drift from the code that produced a file; a manifest written by that code at build time
cannot. Every generated dataset gets one, recording:

* the generator, its version, and the git commit it ran from — and whether the working tree
  had uncommitted changes, which makes the commit alone insufficient to reproduce it;
* the seed and every parameter;
* each input artifact, with where it came from, which version, its licence, and its SHA-256;
* each output file, with its row count and SHA-256;
* the checks run against the output, and whether each passed;
* the Python and numpy versions. numpy does not promise identical random streams across
  releases, so the same seed on a different numpy may not reproduce the same records.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from va.paths import REPO_ROOT


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(repo: Path = REPO_ROOT) -> dict[str, Any]:
    """The commit the code ran from, and whether uncommitted changes were present."""

    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    # git searches upward, so an enclosing repository would otherwise answer for this one and
    # the manifest would name a commit that never held the generator.
    top = run("rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != Path(repo).resolve():
        return {"commit": None, "dirty": None}
    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "git": git_state(),
    }


@dataclass(frozen=True)
class InputArtifact:
    name: str
    source: str
    version: str
    sha256: str
    license: str
    note: str = ""


@dataclass(frozen=True)
class OutputFile:
    file: str
    rows: int
    sha256: str


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class Manifest:
    generator: str
    generator_version: str
    seed: int
    parameters: dict[str, Any]
    inputs: list[InputArtifact] = field(default_factory=list)
    outputs: list[OutputFile] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=environment)
    created_at: str = field(
        default_factory=lambda: dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
    )

    @property
    def all_checks_passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["all_checks_passed"] = self.all_checks_passed
        return data

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, allow_unicode=True)
        return path
