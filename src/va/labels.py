"""Label spaces.

A label space is a hash-pinned artifact, not a Python constant. Every prediction the
harness accepts carries the hash of the label space it was produced against
(see :mod:`va.contract`), so a silently reordered or edited cause list cannot be
compared against earlier results.

Files live in ``label_spaces/*.yaml``. The hash is over the ordered cause list only,
not the surrounding metadata, so provenance notes can be edited without invalidating
past runs.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml

LABEL_SPACE_DIR = Path(__file__).resolve().parents[2] / "label_spaces"


@dataclass(frozen=True)
class LabelSpace:
    """An ordered, immutable list of causes plus its identity."""

    id: str
    version: str
    causes: tuple[str, ...]
    verified: bool
    source: str

    def __post_init__(self) -> None:
        if not self.causes:
            raise ValueError(f"label space {self.id!r} is empty")
        dupes = sorted(c for c, k in Counter(self.causes).items() if k > 1)
        if dupes:
            raise ValueError(f"label space {self.id!r} has duplicate causes: {dupes}")
        blank = [c for c in self.causes if not c.strip()]
        if blank:
            raise ValueError(f"label space {self.id!r} has blank cause names")

    def __len__(self) -> int:
        return len(self.causes)

    def index(self, cause: str) -> int:
        try:
            return self.causes.index(cause)
        except ValueError as exc:
            raise KeyError(f"{cause!r} is not in label space {self.id!r}") from exc

    @property
    def hash(self) -> str:
        """Stable hash over the ordered cause list. Order is part of the identity."""
        payload = json.dumps(list(self.causes), ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_label_space(path: str | Path) -> LabelSpace:
    """Load a label space from a YAML file."""
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: cannot read the label space: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: a label space must be a YAML mapping")
    missing = {"id", "version", "causes"} - set(raw)
    if missing:
        raise ValueError(f"{path}: missing required keys {sorted(missing)}")
    if not isinstance(raw["causes"], list) or not all(isinstance(c, str) for c in raw["causes"]):
        raise ValueError(f"{path}: causes must be a list of names")
    return LabelSpace(
        id=raw["id"],
        version=str(raw["version"]),
        causes=tuple(raw["causes"]),
        verified=bool(raw.get("verified", False)),
        source=str(raw.get("source", "")),
    )


@cache
def get_label_space(name: str) -> LabelSpace:
    """Load a label space shipped with the repo, by file stem."""
    path = LABEL_SPACE_DIR / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in LABEL_SPACE_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"no label space {name!r}; available: {available}")
    return load_label_space(path)


def available_label_spaces() -> list[str]:
    return sorted(p.stem for p in LABEL_SPACE_DIR.glob("*.yaml"))
