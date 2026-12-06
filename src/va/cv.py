"""The cross-validation runner: one arm, one fold file, every prediction set the scorer needs.

For each outer fold the runner fits a fresh copy of the arm on that fold's training records and
predicts its test records (``Stage.OUTER``). It also produces the out-of-fold set over the same
training records (``Stage.OOF``), which the comparator pick and the meta-learners use. When the
fold file has a holdout, it fits the final model on every non-holdout record, selecting on the
outer folds, and predicts the holdout once (``Stage.HOLDOUT``; HARNESS.md §2).

The runner is where HARNESS.md §2's fold boundaries become checks:

* a fit receives only the records, and the labels, of its own training partition;
* each outer-fold set covers exactly ``outer_test(k)``, each out-of-fold set exactly
  ``outer_train(k)``, and the holdout set exactly the holdout;
* every set carries the fold file's hash as ``fold_scheme_hash``;
* the fold file must cover exactly the dataset's labelled records, under the dataset's label
  space.

Engines emit raw probabilities with no abstention policy. :mod:`va.score` applies both runs.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from va.contract import PredictionSet, Stage, stack_oof, validate
from va.explain import mcfadden_r2, permutation_importance, top_groups
from va.folds import FoldAssignment
from va.ingest import Dataset
from va.labels import LabelSpace
from va.metrics.agreement import individual_agreement
from va.pipelines.base import PROGRESS, SELECTION_FOLDS, FitContext, Pipeline

#: ``fold_id`` of a set pooled across the outer folds.
POOLED_FOLD_ID = "pooled"

#: ``FitContext.fold_id`` of the final model's fit, whose predictions are the holdout set.
HOLDOUT_MODEL_FIT = "holdout-model"

#: The seed every explanation permutes with, so a rerun repeats it.
EXPLAIN_SEED = 0


class RunError(RuntimeError):
    """The runner was asked to do something that would break a fold boundary."""


def outer_fold_id(outer: int) -> str:
    """The ``fold_id`` of outer fold ``outer``'s sets."""
    return f"outer-{outer}"


@dataclass(frozen=True)
class ArmRun:
    """Every prediction set one arm produced under one fold file, before any abstention policy.

    Attributes:
        model_id: the arm's ``Pipeline.id``.
        fold_scheme_hash: the fold file's hash, which every set carries.
        outer: one ``Stage.OUTER`` set per outer fold, in fold order.
        oof: one ``Stage.OOF`` set per outer fold, over that fold's training records; empty
            for an arm that makes none (``Capabilities.makes_oof``, docs/decisions.md
            ``p6-3-no-oof``), which therefore cannot feed a meta-learner (:func:`oof_sets`).
        holdout: the ``Stage.HOLDOUT`` set from the final pick and fit, or ``None`` when the
            fold file has no holdout.
        explanations: one entry per outer fold: what that fit leaned on, measured on the
            records it was scored against (:mod:`va.explain`). Aggregates only.
    """

    model_id: str
    fold_scheme_hash: str
    outer: tuple[PredictionSet, ...]
    oof: tuple[PredictionSet, ...]
    holdout: PredictionSet | None = None
    explanations: tuple[dict[str, Any], ...] = ()

    def sets(self) -> tuple[PredictionSet, ...]:
        """All of the run's sets: outer folds, out-of-fold sets, then the holdout set."""
        return (*self.outer, *self.oof, *(() if self.holdout is None else (self.holdout,)))


def oof_sets(run: ArmRun) -> tuple[PredictionSet, ...]:
    """The run's out-of-fold sets, one per outer fold, for anything trained or selected on them.

    An arm that makes none (P6.3, docs/decisions.md ``p6-3-no-oof``) is refused here, so it can
    never be stacked by accident.
    """
    if len(run.oof) != len(run.outer):
        raise RunError(
            f"{run.model_id} makes no out-of-fold set (docs/decisions.md p6-3-no-oof), so it "
            "cannot be a comparator or feed a meta-learner"
        )
    return run.oof


def run_arm(
    make_pipeline: Callable[[], Pipeline],
    dataset: Dataset,
    assignment: FoldAssignment,
    *,
    seed: int = 0,
    progress: Callable[[str], None] | None = None,
) -> ArmRun:
    """Run one arm through every fold of ``assignment``.

    ``make_pipeline`` must return a fresh, unfitted instance on each call, so that no fit carries
    state into another. An arm that selects a configuration reads its selection folds, as
    ``(fit ids, score ids)`` pairs, from ``context.extras[SELECTION_FOLDS]``: the inner folds of
    an outer fold, or, for the holdout model, the outer folds.

    ``progress``, when given, receives one line at each milestone — a fold's fit begun and done,
    its test records scored, its out-of-fold set built, with the minutes each took — and is
    handed to every fit as ``context.extras[PROGRESS]``, so an arm can report from inside a long
    selection. A run of hours otherwise prints nothing until it ends.
    """
    check_fold_file(assignment, dataset)
    scheme = assignment.hash
    n_outer, n_inner = assignment.config.n_outer, assignment.config.n_inner
    say = progress or (lambda line: None)
    outer_sets: list[PredictionSet] = []
    oof_sets: list[PredictionSet] = []
    explanations: list[dict[str, Any]] = []
    for k in range(n_outer):
        fold_id = outer_fold_id(k)
        train = assignment.outer_train(k)
        selection = tuple(
            (assignment.inner_train(k, j), assignment.inner_test(k, j)) for j in range(n_inner)
        )
        started = time.perf_counter()
        say(
            f"{fold_id}: fitting on {len(train)} records ({n_inner} selection folds), "
            f"fold {k + 1} of {n_outer}"
        )
        pipeline = _fit(
            make_pipeline, dataset, train, selection, fold_id=fold_id, seed=seed, progress=progress
        )
        n_test = len(assignment.outer_test(k))
        say(f"{fold_id}: fitted in {_minutes(started)}; scoring {n_test} test records")
        outer_sets.append(
            _predict(pipeline, dataset, assignment.outer_test(k), Stage.OUTER, fold_id, scheme)
        )
        if pipeline.capabilities.makes_oof:
            oof_started = time.perf_counter()
            oof_sets.append(
                _out_of_fold(
                    pipeline,
                    make_pipeline,
                    dataset,
                    train,
                    selection,
                    fold_id,
                    scheme,
                    seed,
                    progress,
                )
            )
            say(f"{fold_id}: out-of-fold set built in {_minutes(oof_started)}")
        else:
            say(f"{fold_id}: no out-of-fold set (the arm makes none)")
        # After scoring, never before: the explanation is measured on the fold's test records.
        explanations.append(
            _explain(pipeline, dataset, assignment.outer_test(k), outer_sets[-1], train, fold_id)
        )
        say(f"{fold_id}: done in {_minutes(started)}")

    holdout_set = None
    if assignment.holdout_ids:
        non_holdout = tuple(row.record_id for row in assignment.rows if not row.holdout)
        selection = tuple(
            (assignment.outer_train(k), assignment.outer_test(k)) for k in range(n_outer)
        )
        started = time.perf_counter()
        say(
            f"{HOLDOUT_MODEL_FIT}: fitting on {len(non_holdout)} records "
            f"({n_outer} selection folds)"
        )
        pipeline = _fit(
            make_pipeline,
            dataset,
            non_holdout,
            selection,
            fold_id=HOLDOUT_MODEL_FIT,
            seed=seed,
            progress=progress,
        )
        say(
            f"{HOLDOUT_MODEL_FIT}: fitted in {_minutes(started)}; scoring "
            f"{len(assignment.holdout_ids)} holdout records"
        )
        holdout_set = _predict(
            pipeline, dataset, assignment.holdout_ids, Stage.HOLDOUT, None, scheme
        )
        say(f"{HOLDOUT_MODEL_FIT}: done in {_minutes(started)}")

    run = ArmRun(
        model_id=outer_sets[0].provenance.model_id,
        fold_scheme_hash=scheme,
        outer=tuple(outer_sets),
        oof=tuple(oof_sets),
        holdout=holdout_set,
        explanations=tuple(explanations),
    )
    model_ids = sorted({s.provenance.model_id for s in run.sets()})
    if len(model_ids) != 1:
        raise RunError(f"one arm produced sets under several model ids: {model_ids}")
    return run


def pool_outer(parts: Sequence[PredictionSet], label_space: LabelSpace) -> PredictionSet:
    """One arm's outer-fold sets pooled into the set H1 and H5 are decided on (HARNESS.md §2).

    Every part must be a ``Stage.OUTER`` set with the same provenance identity (model, config,
    label space, fold scheme and abstention policy), and no record may appear twice.
    """
    if not parts:
        raise RunError("there are no outer-fold sets to pool")
    for part in parts:
        if part.provenance.stage is not Stage.OUTER:
            raise RunError(
                f"only outer-fold sets are pooled; got a {part.provenance.stage.value!r} set "
                f"from {part.provenance.model_id!r}"
            )
        validate(part, label_space)
    identities = {part.provenance.identity for part in parts}
    if len(identities) != 1:
        raise RunError(f"outer-fold sets disagree on provenance: {len(identities)} distinct")
    ids = [r for part in parts for r in part.record_ids]
    repeated = sorted(r for r, n in Counter(ids).items() if n > 1)
    if repeated:
        raise RunError(f"record(s) {repeated[:5]} appear in more than one outer fold")
    pooled = PredictionSet(
        record_ids=tuple(ids),
        probs=np.vstack([part.probs for part in parts]),
        abstain=np.concatenate([part.abstain for part in parts]),
        provenance=replace(parts[0].provenance, fold_id=POOLED_FOLD_ID),
    )
    return validate(pooled, label_space)


def check_fold_file(assignment: FoldAssignment, dataset: Dataset) -> None:
    declared = assignment.config.label_space
    if declared != dataset.label_space.id:
        raise RunError(
            f"the fold file was cut under label space {declared!r}, but the dataset uses "
            f"{dataset.label_space.id!r}"
        )
    in_file = {row.record_id for row in assignment.rows}
    labelled = set(dataset.labelled_ids)
    if in_file != labelled:
        raise RunError(
            "the fold file must cover exactly the dataset's labelled records: "
            f"{len(labelled - in_file)} labelled record(s) are not in it, and "
            f"{len(in_file - labelled)} of its records are not labelled"
        )


def _minutes(started: float) -> str:
    return f"{(time.perf_counter() - started) / 60:.1f} min"


def _fit(
    make_pipeline: Callable[[], Pipeline],
    dataset: Dataset,
    train_ids: Sequence[str],
    selection: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...],
    *,
    fold_id: str,
    seed: int,
    progress: Callable[[str], None] | None = None,
) -> Pipeline:
    pipeline = make_pipeline()
    if pipeline.label_space.hash != dataset.label_space.hash:
        raise RunError(
            f"{pipeline.id} predicts over label space {pipeline.label_space.id!r}, but the "
            f"dataset uses {dataset.label_space.id!r}"
        )
    allowed = set(train_ids)
    for fit_ids, score_ids in selection:
        if not (set(fit_ids) | set(score_ids)) <= allowed:
            raise RunError(f"a selection fold of {fold_id} reaches outside its training records")
    labels = [dataset.truth[r] for r in train_ids] if pipeline.capabilities.trains else None
    extras: dict[str, Any] = {SELECTION_FOLDS: selection}
    if progress is not None:
        extras[PROGRESS] = progress
    context = FitContext(fold_id=fold_id, seed=seed, extras=extras)
    # The fit gets its labels as an argument, never inside the data.
    return pipeline.fit(dataset.subset(train_ids).blind(), labels, context=context)


def _predict(
    pipeline: Pipeline,
    dataset: Dataset,
    ids: Sequence[str],
    stage: Stage,
    fold_id: str | None,
    scheme: str,
) -> PredictionSet:
    # Blind: an arm never receives the reference cause of a record it is about to be scored on.
    predictions = pipeline.predict(dataset.subset(ids).blind(), stage=stage, fold_id=fold_id)
    return _stamp(predictions, dataset.label_space, ids, stage, fold_id, scheme)


def _stamp(
    predictions: PredictionSet,
    label_space: LabelSpace,
    ids: Sequence[str],
    stage: Stage,
    fold_id: str | None,
    scheme: str,
) -> PredictionSet:
    provenance = predictions.provenance
    if provenance.stage is not stage or provenance.fold_id != fold_id:
        raise RunError(
            f"{provenance.model_id} returned a {provenance.stage.value!r} set for fold "
            f"{provenance.fold_id!r}; the runner asked for {stage.value!r}, fold {fold_id!r}"
        )
    if provenance.fold_scheme_hash not in (None, scheme):
        raise RunError(
            f"{provenance.model_id} returned a set for fold scheme "
            f"{provenance.fold_scheme_hash!r}; the fold file hashes to {scheme!r}"
        )
    if provenance.abstention_policy is not None or bool(np.any(predictions.abstain)):
        raise RunError(
            f"{provenance.model_id} returned abstentions. Engines emit raw probabilities, and "
            "the scorer applies both runs (HARNESS.md §4)."
        )
    stamped = replace(predictions, provenance=replace(provenance, fold_scheme_hash=scheme))
    return validate(stamped, label_space, expected_records=ids)


def _explain(
    pipeline: Pipeline,
    dataset: Dataset,
    ids: Sequence[str],
    predictions: PredictionSet,
    train_ids: Sequence[str],
    fold_id: str,
) -> dict[str, Any]:
    """What this fit leaned on, measured on the records it was just scored against.

    The arm offers a :class:`va.explain.FeatureView`; the permuting and the scoring happen here,
    because the labels live here. An arm that offers no view still gets the pseudo-R², which
    needs only its probabilities.
    """
    causes = dataset.label_space.causes
    index = {cause: i for i, cause in enumerate(causes)}
    truth_index = [index[dataset.truth[record]] for record in ids]
    prior = np.bincount(
        [index[dataset.truth[record]] for record in train_ids], minlength=len(causes)
    ) / max(len(train_ids), 1)
    report: dict[str, Any] = {
        "fold_id": fold_id,
        "n": len(ids),
        **mcfadden_r2(predictions.probs, truth_index, prior).as_dict(),
    }
    view = pipeline.feature_view(dataset.subset(ids).blind())
    if view is None:
        return report

    reference = [causes[i] for i in truth_index]

    def score(probabilities: np.ndarray) -> float:
        top = [causes[i] for i in np.argmax(probabilities, axis=1)]
        return individual_agreement(top, reference).agreement

    baseline, importances = permutation_importance(
        view.values, view.groups, view.predict, score, seed=EXPLAIN_SEED
    )
    report["metric"] = "agreement"
    report["baseline"] = baseline
    report["groups"] = [item.as_dict() for item in top_groups(importances)]
    report["groups_measured"] = len(importances)
    report.update(dict(view.extras))
    return report


def _out_of_fold(
    pipeline: Pipeline,
    make_pipeline: Callable[[], Pipeline],
    dataset: Dataset,
    train_ids: Sequence[str],
    selection: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...],
    fold_id: str,
    scheme: str,
    seed: int,
    progress: Callable[[str], None] | None = None,
) -> PredictionSet:
    if not pipeline.capabilities.trains:
        # An arm that never sees a label cannot have learned anything from these records.
        return _predict(pipeline, dataset, train_ids, Stage.OOF, fold_id, scheme)
    offered = pipeline.out_of_fold()
    if offered is not None:
        return _stamp(offered, dataset.label_space, train_ids, Stage.OOF, fold_id, scheme)
    say = progress or (lambda line: None)
    parts = []
    for j, (fit_ids, score_ids) in enumerate(selection):
        inner_id = f"{fold_id}/inner-{j}"
        started = time.perf_counter()
        say(
            f"{inner_id}: fitting on {len(fit_ids)} records for the out-of-fold set, "
            f"inner fit {j + 1} of {len(selection)}"
        )
        inner = _fit(make_pipeline, dataset, fit_ids, (), fold_id=inner_id, seed=seed)
        parts.append(_predict(inner, dataset, score_ids, Stage.OOF, inner_id, scheme))
        say(f"{inner_id}: done in {_minutes(started)}")
    stacked = stack_oof(parts, dataset.label_space, expected_records=train_ids)
    return replace(stacked, provenance=replace(stacked.provenance, fold_id=fold_id))
