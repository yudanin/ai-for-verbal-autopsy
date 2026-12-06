"""Models refitted exactly as a stored run fitted them, for what the store did not keep (plan §7.2).

The harness stored predictions, not fitted models. The holdout stage needs three of them back:
P3's final model (for M7's question importance on the holdout) and the final combiners of P6.1.4
and P6.1.0-trained (for M1's input importance and M5). Each refit is accepted only if it
reproduces the stored predictions it is checked against; otherwise it is a different model and
nothing is read from it.

* **P3** runs P3's own fit, with the candidate search replaced by the choice the run's selection
  log records, so the features, the columns kept, the cause frequencies and the refit seed are all
  the run's own.
* **A combiner** is the recorded candidate fitted on the inputs' predictions for the fit's training
  cases, with the run's refit seed (as M5 does for the outer folds): out-of-fold sets for an outer
  fold, pooled outer-fold sets for the final model.

Any fit can be refitted: an outer fold (``outer-<k>``), checked against that fold's stored set, or
the final model (``holdout-model``), checked against the stored holdout set, which needs the
freeze decision (:func:`va.interpret.data.require_freeze`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from va.classifiers import draw_candidates, fit_model, fit_seed
from va.contract import PredictionSet, Stage
from va.cv import EXPLAIN_SEED, HOLDOUT_MODEL_FIT, pool_outer
from va.explain import permutation_importance, top_groups
from va.folds import FoldAssignment
from va.ingest import Dataset
from va.interpret.data import InterpretError, require_freeze, run_directory, run_file
from va.interpret.scope import FUSION_INPUTS, SCOPE
from va.metrics.agreement import individual_agreement
from va.pipelines.base import SELECTION_FOLDS, FitContext
from va.store import RUN_INDEX, _read_set

#: Largest difference from the stored probabilities a refit may show: floating-point noise only.
TOLERANCE = 1e-9


@dataclass
class Refit:
    """A refitted model, the cases it was checked on, and how close it came."""

    role: str
    fit_id: str
    chosen: str
    test_ids: tuple[str, ...]
    probs: np.ndarray
    max_difference: float
    predict: Any  # full-width feature matrix -> probabilities
    values: np.ndarray  # the test cases' features as the model reads them
    groups: dict[str, tuple[int, ...]]
    model: Any = None

    @property
    def reproduced(self) -> bool:
        return self.max_difference <= TOLERANCE


def _split(assignment: FoldAssignment, fit_id: str):
    """(training ids, test ids, selection folds, stored file) for a fit, as the runner made them."""
    if fit_id == HOLDOUT_MODEL_FIT:
        require_freeze()
        n_outer = assignment.config.n_outer
        train = tuple(row.record_id for row in assignment.rows if not row.holdout)
        selection = tuple(
            (assignment.outer_train(k), assignment.outer_test(k)) for k in range(n_outer)
        )
        return train, assignment.holdout_ids, selection, "holdout.npz"
    k = int(fit_id.removeprefix("outer-"))
    selection = tuple(
        (assignment.inner_train(k, j), assignment.inner_test(k, j))
        for j in range(assignment.config.n_inner)
    )
    return assignment.outer_train(k), assignment.outer_test(k), selection, f"outer-{k}.npz"


def _chosen(results, role: str, scheme: str, fit_id: str):
    log = run_file(results, role, scheme, "selection.json")
    if log is None:
        raise InterpretError(f"{role} has no stored selection log")
    fit = next(f for f in log["fits"] if f["fold_id"] == fit_id)
    seed = log["config"]["search_seed"]
    candidate = next(c for c in draw_candidates(seed=seed) if c.name == fit["chosen"]["name"])
    if candidate.as_dict() != fit["chosen"]:
        raise InterpretError(f"{role} {fit_id}: the candidate drawn now differs from the log")
    return candidate, seed


def _stored(results, role: str, scheme: str, name: str, space) -> PredictionSet:
    return _read_set(run_directory(results, SCOPE[role], scheme) / name, space)


def _aligned(source: PredictionSet, ids) -> np.ndarray:
    row = {r: i for i, r in enumerate(source.record_ids)}
    return source.probs[[row[r] for r in ids]]


def refit_p3(
    results: str | Path, scheme: str, dataset: Dataset, assignment: FoldAssignment, fit_id: str
) -> Refit:
    from va.pipelines import p3_structured

    space = dataset.label_space
    candidate, seed = _chosen(results, "P3", scheme, fit_id)
    arm = p3_structured.StructuredSupervised(space, search_seed=seed)
    if arm.config_hash != SCOPE["P3"].config_hash:
        raise InterpretError(f"the rebuilt P3 has config {arm.config_hash}, not the stored run's")
    train, test, selection, name = _split(assignment, fit_id)

    def recorded_choice(features, labels, ids, folds, causes, **_):
        return SimpleNamespace(chosen=candidate, oof=np.zeros((len(ids), len(causes))))

    labels = [dataset.truth[r] for r in train]
    context = FitContext(fold_id=fit_id, seed=0, extras={SELECTION_FOLDS: selection})
    with mock.patch.object(p3_structured, "select", recorded_choice):
        arm.fit(dataset.subset(train).blind(), labels, context=context)
    stage, fold = (Stage.HOLDOUT, None) if fit_id == HOLDOUT_MODEL_FIT else (Stage.OUTER, fit_id)
    predicted = arm.predict(dataset.subset(test).blind(), stage=stage, fold_id=fold).probs
    stored = _aligned(_stored(results, "P3", scheme, name, space), test)
    view = arm.feature_view(dataset.subset(test).blind())
    return Refit(
        role="P3",
        fit_id=fit_id,
        chosen=candidate.name,
        test_ids=tuple(test),
        probs=predicted,
        max_difference=float(np.max(np.abs(predicted - stored))),
        predict=view.predict,
        values=view.values,
        groups=dict(view.groups),
    )


def _pooled_outer(results, role: str, scheme: str, space) -> PredictionSet:
    import json

    directory = run_directory(results, SCOPE[role], scheme)
    n_outer = json.loads((directory / RUN_INDEX).read_text(encoding="utf-8"))["n_outer"]
    return pool_outer(
        [_read_set(directory / f"outer-{k}.npz", space) for k in range(n_outer)], space
    )


def refit_combiner(
    results: str | Path,
    scheme: str,
    dataset: Dataset,
    assignment: FoldAssignment,
    role: str,
    fit_id: str,
) -> Refit:
    space = dataset.label_space
    inputs = FUSION_INPUTS[role]
    candidate, seed = _chosen(results, role, scheme, fit_id)
    train, test, _, name = _split(assignment, fit_id)
    if fit_id == HOLDOUT_MODEL_FIT:
        train_sources = [_pooled_outer(results, r, scheme, space) for r in inputs]
        test_name = "holdout.npz"
    else:
        k = int(fit_id.removeprefix("outer-"))
        train_sources = [_stored(results, r, scheme, f"oof-{k}.npz", space) for r in inputs]
        test_name = f"outer-{k}.npz"
        # An outer fold's combiner was fitted on its training cases in the out-of-fold set's order.
        train = _stored(results, role, scheme, f"oof-{k}.npz", space).record_ids
    stored_set = _stored(results, role, scheme, name, space)
    test = stored_set.record_ids
    x_train = np.hstack([_aligned(s, train) for s in train_sources])
    x_test = np.hstack(
        [_aligned(_stored(results, r, scheme, test_name, space), test) for r in inputs]
    )
    model = fit_model(
        candidate,
        x_train,
        [dataset.truth[r] for r in train],
        space.causes,
        fit_seed(seed, candidate, f"refit/{fit_id}"),
    )
    predicted = model.predict_proba(x_test)
    k = len(space)
    return Refit(
        role=role,
        fit_id=fit_id,
        chosen=candidate.name,
        test_ids=tuple(test),
        probs=predicted,
        max_difference=float(np.max(np.abs(predicted - stored_set.probs))),
        predict=model.predict_proba,
        values=x_test,
        groups={name: tuple(range(j * k, (j + 1) * k)) for j, name in enumerate(inputs)},
        model=model,
    )


def importance(refit: Refit, dataset: Dataset) -> dict[str, Any]:
    """Grouped permutation importance on the refit's test cases, as the runner measures it
    (:func:`va.cv._explain`): the same scorer, repeats and seed. Refused for a refit that did not
    reproduce the stored predictions."""
    if not refit.reproduced:
        raise InterpretError(
            f"{refit.role} {refit.fit_id} did not reproduce the stored predictions "
            f"(max difference {refit.max_difference:.2e}); nothing is read from it"
        )
    causes = dataset.label_space.causes
    reference = [dataset.truth[r] for r in refit.test_ids]

    def score(probabilities: np.ndarray) -> float:
        top = [causes[i] for i in np.argmax(probabilities, axis=1)]
        return individual_agreement(top, reference).agreement

    baseline, measured = permutation_importance(
        refit.values, refit.groups, refit.predict, score, seed=EXPLAIN_SEED
    )
    return {
        "fit": refit.fit_id,
        "chosen": refit.chosen,
        "max_difference_from_stored": refit.max_difference,
        "n": len(refit.test_ids),
        "baseline": baseline,
        "groups": [item.as_dict() for item in top_groups(measured)],
        "groups_measured": len(measured),
    }
