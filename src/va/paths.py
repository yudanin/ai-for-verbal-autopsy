"""Where the repository is, so that record-level output can refuse to land inside it.

Fold files for private data, prediction sets and anything else keyed by record id are
record-level data, synthetic included, and are written outside the working tree
(DATA_POLICY.md). The data guard stops them at commit time; this stops them at write time.
"""

from __future__ import annotations

from pathlib import Path

#: The repository root: the directory that holds ``src/``.
REPO_ROOT = Path(__file__).resolve().parents[2]


class InsideRepositoryError(ValueError):
    """Record-level output was pointed at a path inside the repository."""


def inside_repository(path: str | Path) -> bool:
    """Whether ``path``, once resolved, is the repository root or lies under it."""
    resolved = Path(path).resolve()
    return resolved == REPO_ROOT or REPO_ROOT in resolved.parents


def refuse_inside_repository(path: str | Path, what: str) -> Path:
    """Return ``path`` resolved, or raise if it is inside the repository.

    ``what`` names the output in the message, for example ``"A prediction set"``.
    """
    resolved = Path(path).resolve()
    if inside_repository(resolved):
        raise InsideRepositoryError(
            f"{resolved} is inside the repository. {what} is record-level data and is written "
            "outside it (DATA_POLICY.md)."
        )
    return resolved
