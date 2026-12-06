"""The stored predictions an analysis reads, for one record set, aligned case by case.

A :class:`Bundle` holds, for the pipelines asked for, their probability vectors over exactly the
same cases in the same order (sorted by record id, as H1–H5 sort them), the reference cause of
each case, and the case attributes the stratified analyses need (site, narrative length).

The holdout is read only after the plan is frozen (plan §7.1): :func:`require_freeze` looks for
the decision ``interpretability-plan-frozen`` in docs/decisions.md and refuses otherwise, and
:func:`load_bundle` never opens a holdout file without it. An outer-fold bundle never touches
``holdout.npz``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from va.contract import PredictionSet
from va.cv import pool_outer
from va.folds import FoldAssignment
from va.ingest import Dataset
from va.interpret.scope import SCOPE, PinnedRun
from va.labels import LabelSpace
from va.store import RUN_INDEX, StoreError, _read_set

OUTER = "outer"
HOLDOUT = "holdout"
SETS = (OUTER, HOLDOUT)

#: The decision that unlocks the holdout (plan §7.1).
FREEZE_DECISION = "interpretability-plan-frozen"

_DECISIONS = Path(__file__).resolve().parents[3] / "docs" / "decisions.md"


class InterpretError(ValueError):
    """An analysis cannot be run as asked."""


def require_freeze(decisions: str | Path | None = None) -> None:
    """Refuse unless the freeze decision is recorded (a ``### `interpretability-plan-frozen```
    heading in docs/decisions.md)."""
    path = Path(decisions) if decisions is not None else _DECISIONS
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InterpretError(f"cannot read {path} to check the freeze decision: {exc}") from exc
    if f"### `{FREEZE_DECISION}`" not in text:
        raise InterpretError(
            f"the holdout is not read before the plan is frozen: {path} has no decision "
            f"`{FREEZE_DECISION}` (docs/interpretability-plan.md §7.1)"
        )


@dataclass(frozen=True)
class Bundle:
    """Stored predictions of several pipelines on one record set, aligned case by case."""

    set_name: str
    label_space: LabelSpace
    fold_scheme_hash: str
    record_ids: tuple[str, ...]
    #: Reference cause of each case, as an index into the label space.
    truth: np.ndarray
    #: Role name -> (cases, causes) probabilities, rows in ``record_ids`` order.
    probs: Mapping[str, np.ndarray]
    runs: Mapping[str, PinnedRun]
    sites: tuple[str, ...]
    #: Words in each case's narrative (0 for none).
    narrative_words: np.ndarray
    #: Each case's outer fold (-1 on the holdout).
    outer_fold: np.ndarray | None = None
    #: The cause shares of the cases each case's model trained on (the null of McFadden's
    #: pseudo-R²): its outer fold's training part, or every development case for the holdout.
    prior: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.record_ids)

    @property
    def n_causes(self) -> int:
        return len(self.label_space)

    def top(self, role: str) -> np.ndarray:
        """Top cause per case; ties break to the lower index, as the harness breaks them."""
        return np.argmax(self.probs[role], axis=1)

    def hits(self, role: str) -> np.ndarray:
        """True where the pipeline's top cause is the reference cause."""
        return self.top(role) == self.truth

    def provenance(self) -> dict[str, dict[str, str]]:
        return {
            role: {"model_id": run.model_id, "config_hash": run.config_hash}
            for role, run in self.runs.items()
        }


def run_directory(results: str | Path, run: PinnedRun, fold_scheme_hash: str) -> Path:
    directory = Path(results) / run.model_id / run.config_hash / fold_scheme_hash
    if not (directory / RUN_INDEX).is_file():
        raise InterpretError(
            f"{run.model_id} with config {run.config_hash} is not in the store under fold "
            f"scheme {fold_scheme_hash} ({directory})"
        )
    return directory


def _read_outer(directory: Path, label_space: LabelSpace) -> PredictionSet:
    index = json.loads((directory / RUN_INDEX).read_text(encoding="utf-8"))
    parts = [_read_set(directory / f"outer-{k}.npz", label_space) for k in range(index["n_outer"])]
    return pool_outer(parts, label_space)


def _read_holdout(directory: Path, label_space: LabelSpace) -> PredictionSet:
    index = json.loads((directory / RUN_INDEX).read_text(encoding="utf-8"))
    if not index.get("holdout"):
        raise InterpretError(f"{directory} holds no holdout set")
    return _read_set(directory / "holdout.npz", label_space)


def load_bundle(
    results: str | Path,
    fold_scheme_hash: str,
    dataset: Dataset,
    set_name: str,
    roles: Iterable[str],
    *,
    assignment: FoldAssignment | None = None,
    decisions: str | Path | None = None,
    runs: Mapping[str, PinnedRun] | None = None,
) -> Bundle:
    """Read the stored sets of ``roles`` (names in :data:`SCOPE`, or in ``runs`` when a caller
    outside the plan pins its own) for ``set_name``.

    With ``assignment`` (the fold file), the bundle also carries each case's outer fold and the
    cause shares its model trained on.
    """
    if set_name not in SETS:
        raise InterpretError(f"unknown record set {set_name!r}; use {OUTER!r} or {HOLDOUT!r}")
    if set_name == HOLDOUT:
        require_freeze(decisions)
    roles = list(dict.fromkeys(roles))
    pinned = SCOPE if runs is None else runs
    unknown = [r for r in roles if r not in pinned]
    if unknown:
        raise InterpretError(f"not a pipeline in scope: {unknown}; see va.interpret.scope")
    space = dataset.label_space
    read = _read_outer if set_name == OUTER else _read_holdout
    sets: dict[str, PredictionSet] = {}
    try:
        for role in roles:
            sets[role] = read(run_directory(results, pinned[role], fold_scheme_hash), space)
    except StoreError as exc:
        raise InterpretError(str(exc)) from exc
    ids = sorted(sets[roles[0]].record_ids)
    for role, predictions in sets.items():
        if sorted(predictions.record_ids) != ids:
            raise InterpretError(f"{role} is not scored on the same cases as {roles[0]}")
    truth = dataset.truth
    missing = [r for r in ids if r not in truth]
    if missing:
        raise InterpretError(f"{len(missing)} case(s) have no reference cause: {missing[:5]}")
    probs = {}
    for role, predictions in sets.items():
        position = {r: i for i, r in enumerate(predictions.record_ids)}
        probs[role] = predictions.probs[[position[r] for r in ids]]
    records = {r.record_id: r for r in dataset.records}
    outer_fold = prior = None
    if assignment is not None:
        fold_of = {row.record_id: (-1 if row.holdout else row.outer) for row in assignment.rows}
        outer_fold = np.array([fold_of[r] for r in ids], dtype=np.int64)
        development = [
            (fold_of[r], space.index(truth[r])) for r in fold_of if fold_of[r] >= 0 and r in truth
        ]
        folds = np.array([f for f, _ in development])
        causes = np.array([c for _, c in development])
        k = len(space)
        shares = {}
        for f in sorted(set(outer_fold.tolist())):
            train = causes if f < 0 else causes[folds != f]
            counts = np.bincount(train, minlength=k).astype(np.float64)
            shares[f] = counts / counts.sum()
        prior = np.vstack([shares[f] for f in outer_fold])
    return Bundle(
        set_name=set_name,
        label_space=space,
        fold_scheme_hash=fold_scheme_hash,
        record_ids=tuple(ids),
        truth=np.array([space.index(truth[r]) for r in ids], dtype=np.int64),
        probs=probs,
        runs={role: pinned[role] for role in roles},
        sites=tuple(records[r].site for r in ids),
        narrative_words=np.array(
            [len((records[r].narrative or "").split()) for r in ids], dtype=np.int64
        ),
        outer_fold=outer_fold,
        prior=prior,
    )


def run_file(results: str | Path, role: str, fold_scheme_hash: str, name: str) -> dict | None:
    """A stored run's JSON side file (``selection.json``, ``importance.json``), or ``None``."""
    path = run_directory(results, SCOPE[role], fold_scheme_hash) / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
