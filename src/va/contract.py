"""The output contract.

Every arm — InterVA-5 through a prompted LLM — hands the harness the same object:
for each record, a probability vector over the label space, an abstention flag, and
provenance. Nothing downstream (metrics, calibration, fusion, reports) knows or cares
which engine produced a prediction.

The rules enforced here are the ones that make cross-arm comparison meaningful:

* the vector has exactly one entry per cause, in label-space order;
* entries are finite, non-negative, and sum to 1;
* record ids are unique within a set;
* every prediction declares its stage, and out-of-fold predictions declare which fold
  they were held out from — a prediction that cannot say this cannot be used to train
  a meta-learner without leaking;
* a set is homogeneous in provenance: one model, one config hash, one label space.
  HARNESS.md §2 states the one exception, the pooled comparator set, which
  ``va.score.pooled_comparator()`` builds.

Abstention is recorded here but not decided here: the threshold policy is a single
cross-cutting layer (see HARNESS.md), so the 0.4 cutoff lives in ``va.policy``, never
inside an engine.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

import numpy as np

from va.labels import LabelSpace

#: Probability vectors must sum to 1 within this tolerance.
SUM_TOL = 1e-6


class Stage(StrEnum):
    """Which evaluation tier a prediction belongs to.

    The three tiers of HARNESS.md, plus deployment:

    ``DEV``      inner-loop predictions used for tuning and model selection.
    ``OOF``      out-of-fold predictions stitched across inner folds; the only input a
                 meta-learner (P6.1, P7) may train on. Requires ``fold_id``.
    ``OUTER``    outer-fold predictions. Pooled across the outer folds, they are the set H1
                 and H5 are decided on (HARNESS.md §2). Requires ``fold_id``.
    ``HOLDOUT``  the sequestered holdout. Touched once, after the plan locks.
    ``PREDICT``  deployment-time inference. No fold structure exists.
    """

    DEV = "dev"
    OOF = "oof"
    OUTER = "outer"
    HOLDOUT = "holdout"
    PREDICT = "predict"


#: Stages whose predictions are meaningless without knowing the fold they were held out from.
FOLD_REQUIRED_STAGES = frozenset({Stage.OOF, Stage.OUTER})


class ContractError(ValueError):
    """A prediction set violated the output contract."""


@dataclass(frozen=True)
class Provenance:
    """What produced a prediction, in enough detail to reproduce or reject it.

    ``config_hash`` and ``prompt_hash`` are the hashes recorded in the pipeline card's
    machine-readable header. The harness refuses confirmatory runs whose card is still
    ``proposed`` (M6); until then the fields are carried, not yet checked.
    """

    model_id: str
    model_version: str
    label_space_id: str
    label_space_hash: str
    stage: Stage
    config_hash: str = "unset"
    prompt_hash: str | None = None
    fold_scheme_hash: str | None = None
    fold_id: str | None = None
    #: Name of the threshold policy that set ``abstain``. ``None`` means no policy has run,
    #: which is what every engine emits; ``va.policy`` fills it in. Without this a report
    #: cannot say which rule produced its abstentions, and a set cannot be thresholded twice
    #: safely when the first policy happened not to abstain on anything.
    abstention_policy: str | None = None
    created_at: dt.datetime = field(
        default_factory=lambda: dt.datetime.now(dt.UTC).replace(microsecond=0)
    )

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ContractError("provenance.model_id is required")
        if not self.model_version:
            raise ContractError("provenance.model_version is required")
        if not isinstance(self.stage, Stage):
            raise ContractError(f"provenance.stage must be a Stage, got {self.stage!r}")
        if self.stage in FOLD_REQUIRED_STAGES and not self.fold_id:
            raise ContractError(
                f"stage {self.stage.value!r} requires a fold_id: a prediction that cannot say "
                "which fold held it out cannot be shown to have been produced without leakage"
            )
        if self.stage is Stage.PREDICT and self.fold_id:
            raise ContractError(
                "stage 'predict' must not carry a fold_id: no folds exist at deployment time"
            )

    @property
    def identity(self) -> tuple[str | None, ...]:
        """The fields a single prediction set must agree on.

        ``abstention_policy`` and ``fold_scheme_hash`` are in here because the out-of-fold
        matrix is a meta-learner's training input: stitching a thresholded part together with an
        unthresholded one, or parts held out under two fold schemes, would train P6.1 or P7 on
        rows that are not one out-of-fold matrix. A missing value stays ``None``, so it never
        equals the text ``"None"``.
        """
        return (
            self.model_id,
            self.model_version,
            self.label_space_id,
            self.label_space_hash,
            self.stage.value,
            self.config_hash,
            self.prompt_hash,
            self.fold_scheme_hash,
            self.abstention_policy,
        )


@dataclass(frozen=True)
class PredictionSet:
    """Predictions from one model, one stage, over a set of records.

    ``probs`` is ``(n_records, n_causes)`` in label-space order. ``abstain`` is a boolean
    per record, set by the policy layer; engines emit all-False.
    """

    record_ids: tuple[str, ...]
    probs: np.ndarray
    provenance: Provenance
    abstain: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "record_ids", tuple(str(r) for r in self.record_ids))
        object.__setattr__(self, "probs", np.asarray(self.probs, dtype=np.float64))
        if self.abstain is None:
            object.__setattr__(self, "abstain", np.zeros(len(self.record_ids), dtype=bool))
        else:
            object.__setattr__(self, "abstain", np.asarray(self.abstain, dtype=bool))

    def __len__(self) -> int:
        return len(self.record_ids)

    @property
    def n_causes(self) -> int:
        return self.probs.shape[1] if self.probs.ndim == 2 else 0

    def top_cause(self, label_space: LabelSpace) -> list[str]:
        """Most probable cause per record. Ties break to the lower index, deterministically."""
        return [label_space.causes[i] for i in np.argmax(self.probs, axis=1)]

    def with_abstain(self, abstain: Sequence[bool]) -> PredictionSet:
        """Return a copy carrying an abstention decision from the policy layer."""
        abstain = np.asarray(abstain, dtype=bool)
        if abstain.shape != (len(self),):
            raise ContractError(f"abstain has shape {abstain.shape}, expected ({len(self)},)")
        return replace(self, abstain=abstain)


def validate(
    predictions: PredictionSet,
    label_space: LabelSpace,
    *,
    expected_records: Iterable[str] | None = None,
) -> PredictionSet:
    """Check a prediction set against the contract. Returns it unchanged, or raises.

    Args:
        predictions: the set to check.
        label_space: the space the vectors are indexed against.
        expected_records: if given, the exact record ids the set must cover — used for
            out-of-fold matrices, where a missing record silently shrinks the training
            set of every downstream meta-learner.
    """
    p = predictions.probs
    n = len(predictions)

    if p.ndim != 2:
        raise ContractError(f"probs must be 2-D (n_records, n_causes), got shape {p.shape}")
    if p.shape[0] != n:
        raise ContractError(f"probs has {p.shape[0]} rows for {n} record ids")
    if p.shape[1] != len(label_space):
        raise ContractError(
            f"probs has {p.shape[1]} columns but label space {label_space.id!r} has "
            f"{len(label_space)} causes"
        )
    if predictions.provenance.label_space_id != label_space.id:
        raise ContractError(
            f"provenance names label space {predictions.provenance.label_space_id!r} but was "
            f"validated against {label_space.id!r}"
        )
    if predictions.provenance.label_space_hash != label_space.hash:
        raise ContractError(
            f"label space hash mismatch for {label_space.id!r}: prediction carries "
            f"{predictions.provenance.label_space_hash!r}, current file hashes to "
            f"{label_space.hash!r} — the cause list changed under a stored result"
        )

    if n == 0:
        raise ContractError("prediction set is empty")

    dupes = sorted(r for r, k in Counter(predictions.record_ids).items() if k > 1)
    if dupes:
        raise ContractError(f"duplicate record ids: {dupes[:5]}{' ...' if len(dupes) > 5 else ''}")

    if not np.all(np.isfinite(p)):
        bad = _rows_where(~np.all(np.isfinite(p), axis=1), predictions.record_ids)
        raise ContractError(f"non-finite probabilities in records {bad}")
    if np.any(p < 0):
        bad = _rows_where(np.any(p < 0, axis=1), predictions.record_ids)
        raise ContractError(f"negative probabilities in records {bad}")
    if np.any(p > 1 + SUM_TOL):
        bad = _rows_where(np.any(p > 1 + SUM_TOL, axis=1), predictions.record_ids)
        raise ContractError(f"probabilities above 1 in records {bad}")

    sums = p.sum(axis=1)
    off = ~np.isclose(sums, 1.0, atol=SUM_TOL, rtol=0.0)
    if np.any(off):
        idx = int(np.argmax(off))
        raise ContractError(
            f"probability vectors must sum to 1 (tol {SUM_TOL:g}); "
            f"{int(off.sum())} row(s) do not, first is record "
            f"{predictions.record_ids[idx]!r} summing to {sums[idx]!r}"
        )

    if predictions.abstain.shape != (n,):
        raise ContractError(f"abstain has shape {predictions.abstain.shape}, expected ({n},)")

    if expected_records is not None:
        expected = list(dict.fromkeys(str(r) for r in expected_records))
        got = set(predictions.record_ids)
        missing = [r for r in expected if r not in got]
        extra = sorted(got - set(expected))
        if missing or extra:
            raise ContractError(
                f"record coverage mismatch: {len(missing)} missing "
                f"{missing[:5]}, {len(extra)} unexpected {extra[:5]}"
            )

    return predictions


def stack_oof(
    parts: Sequence[PredictionSet],
    label_space: LabelSpace,
    *,
    expected_records: Iterable[str] | None = None,
) -> PredictionSet:
    """Stitch per-fold out-of-fold predictions into one matrix.

    This is the object a meta-learner (P6.1, P7) trains on: row *i* is the probability
    vector for record *i* from a model that did not see record *i*. Every part must be
    stage OOF, from the same model, config and fold scheme, and no record may appear twice —
    a record predicted by two folds means the fold file is broken.
    """
    if not parts:
        raise ContractError("stack_oof needs at least one part")

    for part in parts:
        if part.provenance.stage is not Stage.OOF:
            raise ContractError(
                f"stack_oof accepts only stage 'oof' parts; got {part.provenance.stage.value!r} "
                f"from {part.provenance.model_id!r}"
            )
        validate(part, label_space)

    identities = {part.provenance.identity for part in parts}
    if len(identities) != 1:
        policies = {part.provenance.abstention_policy for part in parts}
        detail = (
            f" (abstention policies: {sorted(str(p) for p in policies)})"
            if len(policies) > 1
            else ""
        )
        raise ContractError(
            "stack_oof parts disagree on model/config/label space/fold scheme/abstention policy: "
            f"{len(identities)} distinct provenances{detail}"
        )

    ids: list[str] = []
    for part in parts:
        ids.extend(part.record_ids)
    seen = sorted(r for r, k in Counter(ids).items() if k > 1)
    if seen:
        raise ContractError(
            f"record(s) {seen[:5]} appear in more than one out-of-fold part — "
            "the same record was held out twice, so the fold file is inconsistent"
        )

    stacked = PredictionSet(
        record_ids=tuple(ids),
        probs=np.vstack([part.probs for part in parts]),
        abstain=np.concatenate([part.abstain for part in parts]),
        provenance=replace(parts[0].provenance, fold_id="stacked"),
    )
    return validate(stacked, label_space, expected_records=expected_records)


def _rows_where(mask: np.ndarray, record_ids: Sequence[str], limit: int = 5) -> list[str]:
    hits = [record_ids[i] for i in np.flatnonzero(mask)]
    return hits[:limit]
