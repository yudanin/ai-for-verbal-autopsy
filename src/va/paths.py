"""Where the repository is, so that record-level output can refuse to land inside it.

Fold files for private data, prediction sets and anything else keyed by record id are
record-level data, synthetic included, and are written outside the working tree
(DATA_POLICY.md). The data guard stops them at commit time; this stops them at write time.

Two roots matter here. This checkout is found by its own marker file rather than by counting
directories up from this module, so moving the module does not silently move the root. And any
other git working tree is refused as well: a second clone, a worktree, or an unrelated
repository under the user's home directory has its own commit hook and CI that this one cannot
reach, and the policy is that record-level data enters no repository at all.
"""

from __future__ import annotations

from pathlib import Path


def _repository_root() -> Path:
    """The nearest ancestor that looks like this project: ``pyproject.toml`` beside ``src/``."""
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "pyproject.toml").is_file() and (candidate / "src").is_dir():
            return candidate
    # Installed as a package, with no checkout around it: fall back to the layout's own root.
    return here.parents[2]


#: The repository root: the directory that holds ``src/`` and ``pyproject.toml``.
REPO_ROOT = _repository_root()


class InsideRepositoryError(ValueError):
    """Record-level output was pointed at a path inside the repository."""


def inside_repository(path: str | Path) -> bool:
    """Whether ``path``, once resolved, is the repository root or lies under it."""
    resolved = Path(path).resolve()
    return resolved == REPO_ROOT or REPO_ROOT in resolved.parents


def git_work_tree_of(path: str | Path) -> Path | None:
    """The root of the git working tree that holds ``path``, or None if there is none.

    ``path`` need not exist yet: the ancestors are what is checked.
    """
    resolved = Path(path).resolve()
    for candidate in (resolved, *resolved.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def refuse_inside_repository(path: str | Path, what: str) -> Path:
    """Return ``path`` resolved, or raise if it is inside any git working tree.

    ``what`` names the output in the message, for example ``"A prediction set"``.
    """
    resolved = Path(path).resolve()
    if inside_repository(resolved):
        raise InsideRepositoryError(
            f"{resolved} is inside the repository. {what} is record-level data and is written "
            "outside it (DATA_POLICY.md)."
        )
    work_tree = git_work_tree_of(resolved)
    if work_tree is not None:
        raise InsideRepositoryError(
            f"{resolved} is inside the git working tree at {work_tree}. {what} is record-level "
            "data and is written outside version control, in this repository or any other "
            "(DATA_POLICY.md)."
        )
    return resolved
