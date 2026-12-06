"""P6.1: learned fusion at the prediction level (docs/decisions.md ``p6-1-options``).

P6.1 reads no record. It reads other arms' stored predictions — each input's probability vector
over the causes, concatenated in input order — and learns how to combine them. Four options are
named P6.1.1 to P6.1.4; each is this arm with a different list of inputs. P6.1.0 is the H4
control (docs/decisions.md ``h2-h4-tests``): the same combiner search over P3 alone, so that
P6.1.4 against it shows what the narrative inputs add beyond stacking's own recalibration. H4
reads it restricted to the trained families (P6.1.0-trained): over one input, soft voting is
that input unchanged.

**Where the numbers come from** (HARNESS.md §2):

* In outer fold *k* the combiner fits on the inputs' **out-of-fold** sets for that fold: each of
  the fold's training records predicted by an input model that did not train on it. It predicts
  the fold's test records from the inputs' **outer-fold** sets for the same fold.
* The holdout model (the confirmation set's) fits on the inputs' **pooled outer-fold** sets: each
  non-holdout record predicted by an input model that did not train on it. It predicts from the
  inputs' **holdout** sets.

So no combiner ever sees a prediction made by a model that trained on the record it is fitted
or scored on. An input without out-of-fold sets (P6.3, P3.3: docs/decisions.md ``p6-3-no-oof``)
is refused, and so is a conventional algorithm (P1, P2): fusing those is P7
(:class:`ConventionalNarrativeFusion`, ``p7-reopened``).

**Combiners**, in tie-break order: soft voting (the average of the inputs' probabilities;
nothing is fitted), then the four families P3 searches (:mod:`va.classifiers`, the same
candidate list, budget and seed). Each is scored on the fit's selection folds and chosen by the
A6 rule (``a6-selection-rule``): the highest agreement among combiners whose CSMF accuracy on the
resampled compositions is no more than 5 points below the comparator's; when none passes, the
highest CSMF accuracy. The out-of-fold set comes from selection itself.

:meth:`feature_view` lets the runner measure how much each input carried, input by input, on the
records the fit was scored against.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from va.classifiers import (
    FAMILIES,
    SEARCH_SEED,
    Candidate,
    FittedModel,
    draw_candidates,
    fit_model,
    fit_seed,
    select,
)
from va.contract import PredictionSet, Stage
from va.cv import HOLDOUT_MODEL_FIT, ArmRun, oof_sets, outer_fold_id
from va.explain import FeatureView
from va.labels import LabelSpace
from va.metrics.agreement import individual_agreement
from va.pipelines.base import (
    PREDICTIONS,
    PROGRESS,
    SELECTION_FOLDS,
    Capabilities,
    FitContext,
    Pipeline,
    PipelineError,
    require_oof,
)
from va.select_a6 import CSMF_MARGIN, Constraint, constraint_passes, csmf_resampled

#: The family of the combiner that fits nothing: the average of the inputs' probabilities.
SOFT_VOTE_FAMILY = "soft_vote"
SOFT_VOTE = Candidate(SOFT_VOTE_FAMILY, 0, ())

#: The combiner families, in tie-break order: the one that fits nothing first.
COMBINER_FAMILIES = (SOFT_VOTE_FAMILY, *FAMILIES)

#: Arms that may never be an input: the conventional algorithms (A7's, not A6's) and fusions.
CONVENTIONAL_INPUTS = ("P1", "P2")
FUSION_PREFIXES = ("P6.1", "P7")

#: What P6.1 is called: P6.1 or one of its numbered options, with a suffix naming the combiner
#: family when a run is restricted to one (``P6.1.4-xgboost``).
NAME_PATTERN = re.compile(r"^P6\.1(\.\d+)?(-[a-z_]+)?$")
#: What P7 is called: P7 or one of its numbered options (``P7.1``), with the same family suffix.
P7_NAME_PATTERN = re.compile(r"^P7(\.\d+)?(-[a-z_]+)?$")

#: The one option that may have a single input: H4's control, the combiner search over P3 alone
#: (``h2-h4-tests``).
CONTROL_NAME = "P6.1.0"

#: What the combiner reads, for the configuration and the card.
FEATURES = "each input's probability vector over the causes, concatenated in input order"

SELECTION_RULE = (
    "A6: the highest agreement on the selection folds among combiners whose resampled CSMF "
    "accuracy is no more than the margin below the comparator's; else the highest CSMF accuracy"
)


@dataclass(frozen=True)
class FusionInput:
    """One stored arm run that P6.1 combines."""

    model_id: str
    config_hash: str
    run: ArmRun

    @property
    def name(self) -> str:
        return f"{self.model_id}@{self.config_hash}"


class LearnedFusion(Pipeline):
    """P6.1: a combiner over other arms' out-of-fold predictions, chosen by the A6 rule."""

    id = "P6.1"
    version = "0.1.0"
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({PREDICTIONS}),
        requires_oof_inputs=True,
        notes="Other arms' out-of-fold probability vectors, combined by soft voting or one of "
        "P3's four classifier families, chosen inside each fold by the A6 rule.",
    )
    #: The names this arm's options may take, and how to say so when one does not match.
    name_pattern = NAME_PATTERN
    name_rule = "P6.1's options are named P6.1 or P6.1.<n>"
    #: Whether P1 and P2 may be inputs (P7's, not P6.1's), and whether one of them must be.
    allows_conventional = False
    requires_conventional = False

    def __init__(
        self,
        label_space: LabelSpace,
        *,
        name: str,
        inputs: Sequence[FusionInput],
        constraints: Mapping[str, Constraint] | None = None,
        csmf_margin: float = CSMF_MARGIN,
        candidates: Sequence[Candidate] | None = None,
        search_seed: int = SEARCH_SEED,
        n_jobs: int = 1,
        soft_vote: bool = True,
    ) -> None:
        if not self.name_pattern.match(name):
            raise PipelineError(f"{self.name_rule}; got {name!r}")
        self.id = name
        self.inputs = tuple(inputs)
        _check_inputs(
            self.inputs,
            name,
            allow_conventional=self.allows_conventional,
            require_conventional=self.requires_conventional,
        )
        self.constraints = dict(constraints or {})
        self.csmf_margin = csmf_margin
        self.search_seed = search_seed
        self.candidates = (
            draw_candidates(seed=search_seed) if candidates is None else tuple(candidates)
        )
        self.n_jobs = n_jobs
        #: Whether soft voting is one of the combiners; a run restricted to one trained family
        #: leaves it out.
        self.soft_vote = soft_vote
        if not soft_vote and not self.candidates:
            raise PipelineError(f"{name} has no combiner to choose from")
        self.n_causes = len(label_space)
        super().__init__(label_space, config_hash=_hash(self.config_for(label_space)))
        self.chosen: Candidate | None = None
        self.model: FittedModel | None = None
        self.fold_id: str | None = None
        self.selection: dict[str, Any] | None = None
        self._oof: PredictionSet | None = None

    # -- identity ----------------------------------------------------------------

    def config(self) -> dict[str, Any]:
        """Everything pre-registered about this option. Its hash is the provenance config hash."""
        return self.config_for(self.label_space)

    def config_for(self, label_space: LabelSpace) -> dict[str, Any]:
        return {
            "pipeline": self.id,
            "version": self.version,
            "label_space": label_space.id,
            "inputs": [{"model_id": i.model_id, "config_hash": i.config_hash} for i in self.inputs],
            "fold_scheme": self.inputs[0].run.fold_scheme_hash,
            "features": FEATURES,
            "families": [f for f in COMBINER_FAMILIES if f in self._families()],
            "search_seed": self.search_seed,
            "candidates": ([SOFT_VOTE.as_dict()] if self.soft_vote else [])
            + [c.as_dict() for c in self.candidates],
            "selection": SELECTION_RULE,
            "csmf_margin": self.csmf_margin,
        }

    # -- lifecycle ---------------------------------------------------------------

    def _fit(self, data: Any, labels: Sequence[str], context: FitContext) -> None:
        folds = context.extras.get(SELECTION_FOLDS)
        if not folds:
            raise PipelineError(
                f"{self.id} chooses its combiner on selection folds, and this fit was given none"
            )
        ids = tuple(data.record_ids)
        truth = dict(zip(ids, labels, strict=True))
        features = self._features(self._train_sources(context.fold_id), ids)
        causes = self.label_space.causes
        started = time.perf_counter()

        # Every combiner's predictions for every record, each from the selection fold that
        # scored it. Soft voting fits nothing, so its predictions need no fold.
        probs: dict[str, np.ndarray] = (
            {SOFT_VOTE.name: self._soft_vote(features)} if self.soft_vote else {}
        )
        failures: dict[str, str] = {}
        warnings: dict[str, int] = {}
        if self.candidates:
            selection = select(
                features,
                labels,
                ids,
                folds,
                causes,
                candidates=self.candidates,
                search_seed=self.search_seed,
                n_jobs=self.n_jobs,
                progress=context.extras.get(PROGRESS),
                name=f"{context.fold_id}: {self.id} combiners",
                keep_probs=True,
            )
            assert selection.probs is not None
            probs.update(selection.probs)
            failures, warnings = dict(selection.failures), dict(selection.warning_counts)
        selection_seconds = time.perf_counter() - started

        reference = [truth[r] for r in ids]
        order = [
            *([SOFT_VOTE] if self.soft_vote else []),
            *(c for c in self.candidates if c.name in probs),
        ]
        if not order:
            raise PipelineError(f"{self.id}: every combiner failed; first failures: {failures}")
        scores = {c.name: self._score(probs[c.name], reference) for c in order}
        constraint = self.constraints.get(context.fold_id or "")
        self.chosen, fallback = choose(order, scores, constraint, self.csmf_margin)

        self._oof = PredictionSet(
            record_ids=ids,
            probs=probs[self.chosen.name],
            provenance=self.provenance(Stage.OOF, context.fold_id),
        )
        started = time.perf_counter()
        self.model = (
            None
            if self.chosen.family == SOFT_VOTE_FAMILY
            else fit_model(
                self.chosen,
                features,
                list(labels),
                causes,
                fit_seed(self.search_seed, self.chosen, f"refit/{context.fold_id}"),
            )
        )
        self.fold_id = context.fold_id
        self.selection = self._summary(
            context.fold_id,
            order,
            scores,
            constraint,
            fallback,
            failures,
            warnings,
            {
                "selection": round(selection_seconds, 1),
                "refit": round(time.perf_counter() - started, 1),
            },
            features.shape[1],
        )
        say = context.extras.get(PROGRESS)
        if say is not None:
            pick = scores[self.chosen.name]
            say(
                f"{context.fold_id}: {self.id} chose {self.chosen.name} (agreement "
                f"{pick['agreement']:.3f}, resampled CSMF accuracy {pick['csmf_resampled']:.3f})"
                + ("; no combiner met the CSMF constraint" if fallback else "")
            )

    def out_of_fold(self) -> PredictionSet | None:
        return self._oof

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        self._require_fitted()
        ids = tuple(data.record_ids)
        features = self._features(self._predict_sources(stage, fold_id), ids)
        return PredictionSet(
            record_ids=ids,
            probs=self._combine(features),
            provenance=self.provenance(stage, fold_id),
        )

    def feature_view(self, data: Any) -> FeatureView | None:
        """The fold's test records as the combiner saw them, one group per input."""
        self._require_fitted()
        if self.fold_id is None or not self.fold_id.startswith("outer-"):
            return None
        ids = tuple(data.record_ids)
        features = self._features(self._predict_sources(Stage.OUTER, self.fold_id), ids)
        groups = {
            item.model_id: list(range(i * self.n_causes, (i + 1) * self.n_causes))
            for i, item in enumerate(self.inputs)
        }
        return FeatureView(values=features, groups=groups, predict=self._combine)

    def _families(self) -> set[str]:
        return {c.family for c in self.candidates} | (
            {SOFT_VOTE_FAMILY} if self.soft_vote else set()
        )

    def selection_summary(self) -> dict[str, Any]:
        if self.selection is None:
            raise PipelineError(f"{self.id} has not been fitted")
        return dict(self.selection)

    # -- the inputs --------------------------------------------------------------

    def _train_sources(self, fold_id: str | None) -> list[PredictionSet]:
        """Each input's predictions for a fit's training records: its out-of-fold set for an
        outer fold, its pooled outer-fold sets for the holdout model."""
        if fold_id == HOLDOUT_MODEL_FIT:
            return [_pooled(item.run.outer) for item in self.inputs]
        k = _outer_index(fold_id, self.id)
        sources = [oof_sets(item.run)[k] for item in self.inputs]
        require_oof(sources, consumer=self.id)
        return sources

    def _predict_sources(self, stage: Stage, fold_id: str | None) -> list[PredictionSet]:
        """Each input's predictions for the records being predicted: its outer-fold set for an
        outer fold's test records, its holdout set for the holdout."""
        if stage is Stage.OUTER:
            k = _outer_index(fold_id, self.id)
            return [item.run.outer[k] for item in self.inputs]
        if stage is Stage.HOLDOUT:
            missing = [item.name for item in self.inputs if item.run.holdout is None]
            if missing:
                raise PipelineError(f"{self.id}: input(s) {missing} have no holdout set")
            return [item.run.holdout for item in self.inputs]  # type: ignore[misc]
        raise PipelineError(
            f"{self.id} predicts outer-fold test records and the holdout only; its out-of-fold "
            f"set comes from selection (asked for a {stage.value!r} set)"
        )

    def _features(self, sources: Sequence[PredictionSet], ids: Sequence[str]) -> np.ndarray:
        """The inputs' probability vectors for ``ids``, side by side, in input order."""
        blocks = []
        for item, source in zip(self.inputs, sources, strict=True):
            row = {r: i for i, r in enumerate(source.record_ids)}
            missing = [r for r in ids if r not in row]
            if missing:
                raise PipelineError(
                    f"{self.id}: {item.name} has no {source.provenance.stage.value!r} prediction "
                    f"for {len(missing)} record(s), e.g. {missing[0]!r}"
                )
            blocks.append(source.probs[[row[r] for r in ids]])
        return np.hstack(blocks)

    # -- the combiners -----------------------------------------------------------

    def _soft_vote(self, features: np.ndarray) -> np.ndarray:
        parts = features.reshape(len(features), len(self.inputs), self.n_causes)
        averaged = parts.mean(axis=1)
        return averaged / averaged.sum(axis=1, keepdims=True)

    def _combine(self, features: np.ndarray) -> np.ndarray:
        if self.chosen is None:
            raise PipelineError(f"{self.id} has not been fitted")
        if self.chosen.family == SOFT_VOTE_FAMILY:
            return self._soft_vote(features)
        assert self.model is not None
        return self.model.predict_proba(features)

    def _score(self, probs: np.ndarray, reference: Sequence[str]) -> dict[str, float]:
        top = [self.label_space.causes[j] for j in np.argmax(probs, axis=1)]
        return {
            "agreement": individual_agreement(top, list(reference)).agreement,
            "csmf_resampled": csmf_resampled(probs, list(reference), self.label_space),
        }

    def _summary(
        self,
        fold_id: str | None,
        order: Sequence[Candidate],
        scores: Mapping[str, Mapping[str, float]],
        constraint: Constraint | None,
        fallback: bool,
        failures: Mapping[str, str],
        warnings: Mapping[str, int],
        seconds: Mapping[str, float],
        n_features: int,
    ) -> dict[str, Any]:
        assert self.chosen is not None
        best_by_family: dict[str, dict[str, Any]] = {}
        for candidate in order:  # tie-break order, so a tie keeps the earlier one
            agreement = scores[candidate.name]["agreement"]
            best = best_by_family.get(candidate.family)
            if best is None or agreement > best["agreement"]:
                best_by_family[candidate.family] = {"name": candidate.name, "agreement": agreement}
        return {
            "fold_id": fold_id,
            "chosen": self.chosen.as_dict(),
            "chosen_agreement": scores[self.chosen.name]["agreement"],
            "chosen_csmf_resampled": scores[self.chosen.name]["csmf_resampled"],
            "best_by_family": best_by_family,
            "scores": {name: s["agreement"] for name, s in scores.items()},
            "csmf_resampled": {name: s["csmf_resampled"] for name, s in scores.items()},
            "constraint": constraint.as_dict() if constraint else None,
            "csmf_margin": self.csmf_margin,
            "constraint_fallback": fallback,
            "failures": dict(failures),
            "warnings": dict(warnings),
            "seconds": dict(seconds),
            "features": n_features,
            "candidates": len(order),
            "inputs": [item.name for item in self.inputs],
        }


def choose(
    order: Sequence[Candidate],
    scores: Mapping[str, Mapping[str, float]],
    constraint: Constraint | None,
    margin: float = CSMF_MARGIN,
) -> tuple[Candidate, bool]:
    """The A6 rule over the combiners' scores: ``(combiner, fallback used)``. A tie keeps the
    combiner listed first."""
    allowed = [
        c for c in order if constraint_passes(scores[c.name]["csmf_resampled"], constraint, margin)
    ]
    if allowed:
        return _first_max(allowed, lambda c: scores[c.name]["agreement"]), False
    return _first_max(order, lambda c: scores[c.name]["csmf_resampled"]), True


def _first_max(items: Sequence[Candidate], key: Any) -> Candidate:
    best = items[0]
    for item in items[1:]:
        if key(item) > key(best):
            best = item
    return best


def _check_inputs(
    inputs: Sequence[FusionInput],
    name: str,
    *,
    allow_conventional: bool = False,
    require_conventional: bool = False,
) -> None:
    # The control, also when restricted to some combiner families (P6.1.0-trained).
    minimum = 1 if name.split("-", 1)[0] == CONTROL_NAME else 2
    if len(inputs) < minimum:
        raise PipelineError(
            f"{name} combines at least {'one input' if minimum == 1 else 'two inputs'}; got "
            f"{len(inputs)}"
        )
    names = [item.model_id for item in inputs]
    if len(set(names)) != len(names):
        raise PipelineError(f"{name} was given the same input twice: {names}")
    conventional = [n for n in names if n in CONVENTIONAL_INPUTS]
    if require_conventional and not conventional:
        raise PipelineError(
            f"{name} combines a conventional algorithm ({' or '.join(CONVENTIONAL_INPUTS)}) with "
            f"other arms; none is among {names}"
        )
    if conventional and not allow_conventional:
        raise PipelineError(
            f"{name} rejects conventional-algorithm inputs {conventional}: an ensemble including "
            "a conventional algorithm is P7 (A7), not P6.1 (A6)"
        )
    fusions = [n for n in names if n.startswith(FUSION_PREFIXES)]
    if fusions:
        raise PipelineError(f"{name} does not combine other fusions: {fusions}")
    schemes = {item.run.fold_scheme_hash for item in inputs}
    if len(schemes) != 1:
        raise PipelineError(f"{name}'s inputs come from different fold schemes: {sorted(schemes)}")
    for item in inputs:
        oof_sets(item.run)  # refuses an input that makes no out-of-fold set
        for k, part in enumerate(item.run.oof):
            if part.provenance.fold_id != outer_fold_id(k):
                raise PipelineError(
                    f"{item.name}'s out-of-fold set {k} belongs to fold {part.provenance.fold_id!r}"
                )
    if len({item.run.holdout is None for item in inputs}) != 1:
        raise PipelineError(f"{name}: some inputs have a holdout set and some do not")


def _outer_index(fold_id: str | None, name: str) -> int:
    match = re.fullmatch(r"outer-(\d+)", fold_id or "")
    if match is None:
        raise PipelineError(f"{name} fits outer folds and the holdout model only; got {fold_id!r}")
    return int(match.group(1))


def _pooled(parts: Sequence[PredictionSet]) -> PredictionSet:
    """The outer-fold sets of one input as one set (the records each scored once)."""
    ids = tuple(r for part in parts for r in part.record_ids)
    return PredictionSet(
        record_ids=ids,
        probs=np.vstack([part.probs for part in parts]),
        provenance=parts[0].provenance,
    )


def _hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ConventionalNarrativeFusion(LearnedFusion):
    """P7 (A7): a conventional algorithm's probability vectors (P1 or P2) with a narrative
    model's, combined by one of P3's four classifier families, chosen inside each fold by the A6
    rule.

    Reopened on PHMRC on 2026-10-24 (``p7-reopened``) after being put on hold (``p7-on-hold``),
    as two options: P7.1 is P1 with P5 on Claude, P7.2 is P2 with P5 on Claude. On PHMRC,
    openVA's PHMRC mode trains P1 and P2 on each fold's training records, so their out-of-fold
    sets are used like any trained input's. No soft voting: the pipeline lists the four trained
    combiners only.
    """

    id = "P7"
    version = "0.1.0"
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({PREDICTIONS}),
        requires_oof_inputs=True,
        notes="A conventional algorithm's (P1 or P2) out-of-fold probability vectors with a "
        "narrative model's, combined by one of P3's four classifier families, chosen inside each "
        "fold by the A6 rule.",
    )
    name_pattern = P7_NAME_PATTERN
    name_rule = "P7's options are named P7 or P7.<n>"
    allows_conventional = True
    requires_conventional = True

    def __init__(self, label_space: LabelSpace, *, soft_vote: bool = False, **kwargs: Any) -> None:
        super().__init__(label_space, soft_vote=soft_vote, **kwargs)
