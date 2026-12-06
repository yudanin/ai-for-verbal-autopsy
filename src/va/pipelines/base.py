"""The pipeline plugin interface.

Seven arms are not seven codebases. Each arm is a plugin that declares what it consumes
and what kind of thing it is, then emits the output contract. The declaration is not
documentation — the harness reads it:

* ``trains=False`` encodes "this model does not fit on our labels", which is why P1/P2
  need no out-of-fold treatment: an untrained model cannot leak.
* ``is_conventional=True`` marks InterVA-5 / InSilicoVA-style expert algorithms. The
  A6/A7 boundary is defined on exactly this flag: A6 fuses learned components only,
  A7 is the ensemble that includes a conventional algorithm. If "best structured model"
  selection were ever allowed to hand P1 or P2 into P6.1, the primary arm would silently
  become the secondary one. :func:`reject_conventional` is what prevents that.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from va.contract import PredictionSet, Provenance, Stage
from va.labels import LabelSpace

#: Input modalities an arm may consume.
STRUCTURED = "structured"
NARRATIVE = "narrative"
PREDICTIONS = "predictions"  # meta-learners consume other arms' probability vectors


class PipelineError(RuntimeError):
    """A pipeline was used in a way its capabilities forbid."""


@dataclass(frozen=True)
class Capabilities:
    """What an arm is, declared in code and enforced by the harness.

    Attributes:
        trains: whether the arm fits on our labels. False for P1/P2 (built-in knowledge
            base) and for P5 (prompted, no training) — which is what makes P4.2 an A4
            arm rather than an A5 one.
        is_conventional: whether the arm is a conventional VA algorithm. Load-bearing
            for the A6/A7 boundary.
        consumes: input modalities required.
        requires_oof_inputs: meta-learners must be trained on out-of-fold base
            predictions, never in-fold ones.
        makes_oof: whether the runner builds the arm's out-of-fold sets. ``False`` only for an
            arm nothing is trained on (P6.3, docs/decisions.md ``p6-3-no-oof``): the runner
            builds none, the store records none, and the arm cannot feed a meta-learner.
    """

    trains: bool
    is_conventional: bool
    consumes: frozenset[str]
    requires_oof_inputs: bool = False
    makes_oof: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        unknown = set(self.consumes) - {STRUCTURED, NARRATIVE, PREDICTIONS}
        if unknown:
            raise ValueError(f"unknown input modality: {sorted(unknown)}")
        if not self.consumes:
            raise ValueError("a pipeline must consume something")
        if self.requires_oof_inputs and PREDICTIONS not in self.consumes:
            raise ValueError("requires_oof_inputs only means something for a meta-learner")
        if not self.makes_oof and not self.trains:
            raise ValueError("an untrained arm's out-of-fold set costs nothing; it makes one")


#: ``FitContext.extras`` key under which the runner passes an arm its selection folds: a tuple of
#: ``(fit record ids, score record ids)`` pairs. They are the inner folds of an outer fold, or,
#: for the final (holdout) model, the outer folds (HARNESS.md §2).
SELECTION_FOLDS = "selection_folds"

#: ``FitContext.extras`` key for an optional progress hook: a callable taking one line of text.
#: The runner sets it when its caller wants to watch a long fit; an arm that selects among many
#: candidates reports through it every tenth of the way. A line names counts, times and fold ids
#: — never a record, never a label.
PROGRESS = "progress"


@dataclass
class FitContext:
    """Everything a fit is allowed to know about where it sits in the CV structure.

    An arm that selects a configuration does so on ``extras[SELECTION_FOLDS]`` and on nothing
    else. Those folds cover only the records the arm was given to fit on.
    """

    fold_id: str | None = None
    seed: int = 0
    extras: dict[str, Any] = field(default_factory=dict)


class Pipeline(ABC):
    """Base class for every arm.

    Subclasses set ``id``, ``version`` and ``capabilities``, then implement
    :meth:`fit` (a no-op for untrained arms) and :meth:`predict`.
    """

    id: str
    version: str
    capabilities: Capabilities

    def __init__(self, label_space: LabelSpace, *, config_hash: str = "unset") -> None:
        self.label_space = label_space
        self.config_hash = config_hash
        self._fitted = not self.capabilities.trains

    def out_of_fold(self) -> PredictionSet | None:
        """Out-of-fold predictions over the records the last fit trained on, if the arm made them.

        An arm that selects on its selection folds has already predicted every training record
        from a model that did not train on it. Returning those as a ``Stage.OOF`` set, with the
        fit's ``fold_id``, spares the runner from refitting. ``None``, the default, makes the
        runner fit a fresh copy of the arm on each selection fold instead. Those refits are given
        no selection folds, so an arm that needs them to fit must return its own set.
        """
        return None

    # -- lifecycle ---------------------------------------------------------------

    def fit(
        self, data: Any, labels: Sequence[str] | None = None, *, context: FitContext | None = None
    ) -> Pipeline:
        """Fit on training data. Untrained arms accept the call and do nothing."""
        if not self.capabilities.trains:
            if labels is not None:
                raise PipelineError(
                    f"{self.id} declares trains=False but was handed labels; if this arm should "
                    "learn from our labels, change its capabilities and its pipeline card"
                )
            self._fitted = True
            return self
        if labels is None:
            raise PipelineError(f"{self.id} declares trains=True but was given no labels")
        self._fit(data, labels, context or FitContext())
        self._fitted = True
        return self

    def _fit(self, data: Any, labels: Sequence[str], context: FitContext) -> None:
        raise NotImplementedError(f"{type(self).__name__} declares trains=True but has no _fit")

    @abstractmethod
    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        """Emit a validated :class:`~va.contract.PredictionSet` for ``data``."""

    def feature_view(self, data: Any) -> Any | None:
        """A :class:`va.explain.FeatureView` over ``data``, or ``None`` for an arm that has none.

        The runner asks for this after it has scored an outer fold, and uses it to measure what
        the fit leaned on, on records the fit never saw. The arm receives no labels: it returns
        its features, the groups that must be permuted together, and a way to predict from a
        matrix. An arm whose features have no meaningful names — an embedding, say — returns
        ``None``, and the runner reports the model-free numbers only.
        """
        return None

    # -- helpers for subclasses --------------------------------------------------

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise PipelineError(f"{self.id}.predict() called before fit()")

    def provenance(self, stage: Stage, fold_id: str | None = None) -> Provenance:
        return Provenance(
            model_id=self.id,
            model_version=self.version,
            label_space_id=self.label_space.id,
            label_space_hash=self.label_space.hash,
            stage=stage,
            config_hash=self.config_hash,
            fold_id=fold_id,
        )


def reject_conventional(inputs: Sequence[Pipeline], *, arm: str = "A6") -> None:
    """Guard for the A6 fusion arms: refuse conventional algorithms as fusion inputs.

    P6.1 fuses learned components only. An ensemble that includes InterVA-5 or
    InSilicoVA probability vectors is A7 by definition, and A7 is a secondary arm
    because it can win on uncorrelated errors without the narrative carrying any
    information.
    """
    offenders = [p.id for p in inputs if p.capabilities.is_conventional]
    if offenders:
        raise PipelineError(
            f"{arm} rejects conventional-algorithm inputs {offenders}: an ensemble including "
            "a conventional algorithm is A7, not A6. Route this through the A7 pipeline (P7) "
            "or drop the conventional inputs."
        )


def require_oof(inputs: Sequence[PredictionSet], *, consumer: str) -> None:
    """Guard for meta-learners: base predictions used for training must be out-of-fold."""
    bad = [
        (p.provenance.model_id, p.provenance.stage.value)
        for p in inputs
        if p.provenance.stage is not Stage.OOF
    ]
    if bad:
        raise PipelineError(f"{consumer} may only train on out-of-fold base predictions; got {bad}")
