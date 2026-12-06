"""The A6 selection rule's constraint: the comparator's CSMF accuracy on each fit's development
records (HARNESS.md "A6 selection rule"; docs/decisions.md ``a6-selection-rule``,
``a6-csmf-constraint-figure``).

An A6 arm (P6.1, P6.2) selects its configuration by individual-level agreement on its selection
folds, among the configurations whose CSMF accuracy — on the resampled compositions, the H5
figure — is no more than 5 percentage points below the comparator's on the same records. The
comparator is the best of A1–A3 for that fit: the stored P1, P2 and P3 run with the highest
agreement on the fit's development records, picked the way :func:`va.score.pick_comparators`
picks it, so the pick never reads a test record.

For an outer fold the development records are its training partition, which the comparators'
out-of-fold sets cover exactly. For the holdout model they are every non-holdout record, which
the comparators' pooled outer sets cover exactly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from va.contract import PredictionSet, validate
from va.cv import HOLDOUT_MODEL_FIT, ArmRun, oof_sets, outer_fold_id, pool_outer
from va.folds import FoldAssignment
from va.ingest import Dataset
from va.labels import LabelSpace
from va.metrics import csmf_accuracy_resampled, individual_agreement
from va.policy import ANSWER_ALWAYS
from va.store import arm_run, find_arm_runs, load_arm_run

#: The arms a comparator may be: the structured-only arms A1–A3.
COMPARATOR_ARMS = ("P1", "P2", "P3")

#: The constraint: this far below the comparator's CSMF accuracy, and no further.
CSMF_MARGIN = 0.05


@dataclass(frozen=True)
class Constraint:
    """What the comparator scored on one fit's development records."""

    fit_id: str
    comparator: str
    agreement: float
    csmf_resampled: float
    n: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "fit_id": self.fit_id,
            "comparator": self.comparator,
            "agreement": round(self.agreement, 4),
            "csmf_resampled": round(self.csmf_resampled, 4),
            "n": self.n,
        }


def comparator_constraints(
    results: str | Path,
    dataset: Dataset,
    assignment: FoldAssignment,
) -> dict[str, Constraint]:
    """One :class:`Constraint` per fit id (``outer-k`` and the holdout model), from the stored
    comparator runs. Empty when no comparator arm is stored under the fold scheme."""
    label_space = dataset.label_space
    stored = find_arm_runs(results, assignment.hash)
    # A comparator stored under two configurations is an error, never a silent pick (arm_run).
    directories = {name: arm_run(stored, name) for name in COMPARATOR_ARMS}
    candidates = {
        name: load_arm_run(directory, label_space)
        for name, directory in directories.items()
        if directory is not None
    }
    if not candidates:
        return {}
    truth = dataset.truth
    out: dict[str, Constraint] = {}
    for k in range(assignment.config.n_outer):
        fit_id = outer_fold_id(k)
        sets = {name: oof_sets(run)[k] for name, run in candidates.items()}
        out[fit_id] = _pick(fit_id, sets, truth, label_space)
    if assignment.holdout_ids:
        sets = {name: pool_outer(run.outer, label_space) for name, run in candidates.items()}
        out[HOLDOUT_MODEL_FIT] = _pick(HOLDOUT_MODEL_FIT, sets, truth, label_space)
    return out


def _pick(
    fit_id: str,
    sets: Mapping[str, PredictionSet],
    truth: Mapping[str, str],
    label_space: LabelSpace,
) -> Constraint:
    if len({frozenset(s.record_ids) for s in sets.values()}) != 1:
        raise ValueError(f"the comparator candidates' sets for {fit_id} cover different records")
    best: Constraint | None = None
    for name, predictions in sets.items():
        scored = ANSWER_ALWAYS.apply(validate(predictions, label_space))
        reference = [truth[r] for r in scored.record_ids]
        agreement = individual_agreement(
            scored.top_cause(label_space), reference, scored.abstain
        ).agreement
        if best is None or agreement > best.agreement:
            best = Constraint(
                fit_id=fit_id,
                comparator=name,
                agreement=agreement,
                csmf_resampled=csmf_resampled(predictions.probs, reference, label_space),
                n=len(reference),
            )
    assert best is not None
    return best


def csmf_resampled(probs: np.ndarray, reference: list[str], label_space: LabelSpace) -> float:
    """CSMF accuracy on the resampled compositions, for probabilities over these records."""
    index = {cause: i for i, cause in enumerate(label_space.causes)}
    truth_index = np.array([index[c] for c in reference])
    return csmf_accuracy_resampled(probs, truth_index, len(label_space))


def constraint_passes(
    csmf: float, constraint: Constraint | None, margin: float = CSMF_MARGIN
) -> bool:
    """Whether a configuration's CSMF accuracy meets the constraint; none means no constraint."""
    return constraint is None or csmf >= constraint.csmf_resampled - margin


def arm_runs_present(results: str | Path, assignment: FoldAssignment) -> list[str]:
    """Which comparator arms are stored under the fold scheme — for the run record."""
    stored = find_arm_runs(results, assignment.hash)
    return [name for name in COMPARATOR_ARMS if arm_run(stored, name) is not None]


__all__ = [
    "COMPARATOR_ARMS",
    "CSMF_MARGIN",
    "ArmRun",
    "Constraint",
    "arm_runs_present",
    "comparator_constraints",
    "constraint_passes",
    "csmf_resampled",
]
