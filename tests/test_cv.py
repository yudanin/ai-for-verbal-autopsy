"""The runner turns HARNESS.md §2's fold boundaries into checks."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from twin_fixture import write_data_file
from va.contract import ContractError, PredictionSet, Stage
from va.cv import POOLED_FOLD_ID, RunError, outer_fold_id, pool_outer, run_arm
from va.folds import FoldConfig, build_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.pipelines.base import SELECTION_FOLDS, STRUCTURED, Capabilities, Pipeline
from va.pipelines.null import NullUniform

SPACE = get_label_space("rakai_study34")


class Prior(Pipeline):
    """Predicts its training records' cause frequencies, and logs every fit and prediction.

    It fails if it is ever asked to predict a record it trained on, which is the leak the runner
    must never allow.
    """

    id = "T_prior"
    version = "1.0.0"
    capabilities = Capabilities(
        trains=True, is_conventional=False, consumes=frozenset({STRUCTURED})
    )
    log: list = []

    def _fit(self, data, labels, context):
        counts = np.array([labels.count(c) for c in self.label_space.causes], dtype=float)
        self.prior = counts / counts.sum()
        self.context = context
        self.trained_on = frozenset(data.record_ids)
        Prior.log.append(("fit", self.trained_on, context.extras.get(SELECTION_FOLDS)))

    def predict(self, data, *, stage, fold_id=None):
        self._require_fitted()
        ids = tuple(data.record_ids)
        leaked = self.trained_on & set(ids)
        assert not leaked, f"asked to predict {len(leaked)} record(s) it trained on"
        return PredictionSet(
            record_ids=ids,
            probs=np.tile(self.prior, (len(ids), 1)),
            provenance=self.provenance(stage, fold_id),
        )


class PriorWithOutOfFold(Prior):
    """Stands in for an arm whose selection already predicted every training record out-of-fold."""

    id = "T_prior_oof"

    def out_of_fold(self):
        ids = tuple(sorted(self.trained_on))
        return PredictionSet(
            record_ids=ids,
            probs=np.tile(self.prior, (len(ids), 1)),
            provenance=self.provenance(Stage.OOF, self.context.fold_id),
        )


@pytest.fixture(autouse=True)
def _clear_log():
    Prior.log.clear()


@pytest.fixture
def dataset(tmp_path):
    return load_dataset(write_data_file(tmp_path / "data.csv"), SPACE)


def _folds(dataset, ids=None, **config):
    ids = dataset.labelled_ids if ids is None else ids
    settings = {"n_outer": 3, "n_inner": 2, "holdout_fraction": 0.2, "label_space": SPACE.id}
    settings.update(config)
    return build_folds(ids, [dataset.truth[r] for r in ids], config=FoldConfig(**settings))


@pytest.fixture
def assignment(dataset):
    return _folds(dataset)


def _fits():
    return [entry for entry in Prior.log if entry[0] == "fit"]


@pytest.mark.parametrize("arm", [NullUniform, Prior, PriorWithOutOfFold])
def test_each_set_covers_exactly_its_fold_and_carries_the_fold_file_hash(arm, dataset, assignment):
    run = run_arm(lambda: arm(SPACE), dataset, assignment)
    for k, (outer, oof) in enumerate(zip(run.outer, run.oof, strict=True)):
        assert set(outer.record_ids) == set(assignment.outer_test(k))
        assert set(oof.record_ids) == set(assignment.outer_train(k))
        assert (outer.provenance.stage, outer.provenance.fold_id) == (Stage.OUTER, outer_fold_id(k))
        assert (oof.provenance.stage, oof.provenance.fold_id) == (Stage.OOF, outer_fold_id(k))
    assert set(run.holdout.record_ids) == set(assignment.holdout_ids)
    assert run.holdout.provenance.stage is Stage.HOLDOUT
    assert {s.provenance.fold_scheme_hash for s in run.sets()} == {assignment.hash}
    assert all(s.provenance.abstention_policy is None for s in run.sets())


def test_progress_lines_mark_each_fold_and_reach_the_fit(dataset, assignment):
    """A run of hours must say where it is. Each outer fold's fit, scoring, out-of-fold set and
    end are announced with minutes; an arm without its own out-of-fold set has every inner fit
    announced; the hook reaches each outer fit's context. No line carries a record id."""
    from va.pipelines.base import PROGRESS

    lines: list[str] = []
    hooks: list = []
    say = lines.append

    class Watching(Prior):
        id = "T_prior_watch"

        def _fit(self, data, labels, context):
            hooks.append(context.extras.get(PROGRESS))
            super()._fit(data, labels, context)

    run_arm(lambda: Watching(SPACE), dataset, assignment, progress=say)
    n_outer, n_inner = assignment.config.n_outer, assignment.config.n_inner
    for k in range(n_outer):
        fold = outer_fold_id(k)
        assert any(
            line.startswith(f"{fold}: fitting on ") and f"fold {k + 1} of {n_outer}" in line
            for line in lines
        )
        assert any(line.startswith(f"{fold}: fitted in ") for line in lines)
        assert any(line.startswith(f"{fold}: out-of-fold set built in ") for line in lines)
        assert any(line.startswith(f"{fold}: done in ") for line in lines)
        inner = [line for line in lines if line.startswith(f"{fold}/inner-")]
        assert sum("fitting on" in line for line in inner) == n_inner
        assert sum("done in" in line for line in inner) == n_inner
    assert any(line.startswith("holdout-model: fitting on ") for line in lines)
    assert any(line.startswith("holdout-model: done in ") for line in lines)
    # The outer fits and the holdout fit carry the hook; the inner fits, which select nothing,
    # do not.
    assert hooks.count(say) == n_outer + 1
    assert hooks.count(None) == n_outer * n_inner
    ids = set(dataset.labelled_ids)
    assert not any(token in ids for line in lines for token in line.replace(",", " ").split())


def test_without_a_progress_hook_no_fit_sees_one(dataset, assignment):
    from va.pipelines.base import PROGRESS

    seen: list = []

    class Watching(Prior):
        id = "T_prior_quiet"

        def _fit(self, data, labels, context):
            seen.append(PROGRESS in context.extras)
            super()._fit(data, labels, context)

    run_arm(lambda: Watching(SPACE), dataset, assignment)
    assert seen and not any(seen)


def test_no_fit_is_asked_to_predict_a_record_it_trained_on(dataset, assignment):
    run_arm(lambda: Prior(SPACE), dataset, assignment)
    holdout = set(assignment.holdout_ids)
    assert _fits()
    assert all(not trained & holdout for _, trained, _ in _fits()[:-1])


def test_selection_folds_are_the_inner_folds_and_for_the_holdout_model_the_outer_folds(
    dataset, assignment
):
    run_arm(lambda: PriorWithOutOfFold(SPACE), dataset, assignment)
    n_outer, n_inner = assignment.config.n_outer, assignment.config.n_inner
    fits = _fits()
    assert len(fits) == n_outer + 1  # the arm offers its own out-of-fold set, so nothing is refit
    for k, (_, trained, selection) in enumerate(fits[:n_outer]):
        assert trained == set(assignment.outer_train(k))
        assert selection == tuple(
            (assignment.inner_train(k, j), assignment.inner_test(k, j)) for j in range(n_inner)
        )
    _, trained, selection = fits[-1]
    assert trained == {row.record_id for row in assignment.rows if not row.holdout}
    assert selection == tuple(
        (assignment.outer_train(k), assignment.outer_test(k)) for k in range(n_outer)
    )


def test_a_trained_arm_without_out_of_fold_predictions_is_refit_on_each_selection_fold(
    dataset, assignment
):
    run_arm(lambda: Prior(SPACE), dataset, assignment)
    n_outer, n_inner = assignment.config.n_outer, assignment.config.n_inner
    assert len(_fits()) == n_outer * (1 + n_inner) + 1


def test_a_fold_file_for_other_records_is_refused(dataset):
    assignment = _folds(dataset, ids=dataset.labelled_ids[:-3])
    with pytest.raises(RunError, match="exactly the dataset's labelled records"):
        run_arm(lambda: NullUniform(SPACE), dataset, assignment)


def test_a_fold_file_that_names_no_label_space_is_refused(dataset):
    assignment = _folds(dataset, label_space=None)
    with pytest.raises(RunError, match="label space"):
        run_arm(lambda: NullUniform(SPACE), dataset, assignment)


def test_engine_output_with_abstentions_is_refused(dataset, assignment):
    class Abstains(Prior):
        id = "T_abstains"

        def predict(self, data, *, stage, fold_id=None):
            predictions = super().predict(data, stage=stage, fold_id=fold_id)
            return predictions.with_abstain([True] * len(predictions))

    with pytest.raises(RunError, match="raw probabilities"):
        run_arm(lambda: Abstains(SPACE), dataset, assignment)


def test_pooling_joins_the_outer_folds_and_refuses_what_is_not_one_arm(dataset, assignment):
    run = run_arm(lambda: NullUniform(SPACE), dataset, assignment)
    pooled = pool_outer(run.outer, SPACE)
    assert pooled.provenance.fold_id == POOLED_FOLD_ID
    assert set(pooled.record_ids) == {row.record_id for row in assignment.rows if not row.holdout}
    with pytest.raises(RunError, match="more than one outer fold"):
        pool_outer([run.outer[0], run.outer[0]], SPACE)
    with pytest.raises(RunError, match="only outer-fold sets"):
        pool_outer([run.oof[0]], SPACE)
    other = replace(run.outer[1], provenance=replace(run.outer[1].provenance, config_hash="x"))
    with pytest.raises(RunError, match="disagree on provenance"):
        pool_outer([run.outer[0], other], SPACE)


class DropsARecord(PriorWithOutOfFold):
    """Returns an out-of-fold set that misses one of its training records."""

    id = "T_drops_a_record"

    def out_of_fold(self):
        full = super().out_of_fold()
        return PredictionSet(
            record_ids=full.record_ids[1:], probs=full.probs[1:], provenance=full.provenance
        )


class WrongFold(PriorWithOutOfFold):
    """Returns its out-of-fold set under another fold id."""

    id = "T_wrong_fold"

    def out_of_fold(self):
        full = super().out_of_fold()
        return replace(full, provenance=replace(full.provenance, fold_id="outer-99"))


def test_a_set_that_misses_a_record_of_its_fold_is_refused(dataset, assignment):
    with pytest.raises(ContractError, match="coverage mismatch"):
        run_arm(lambda: DropsARecord(SPACE), dataset, assignment)


def test_a_set_returned_for_another_fold_is_refused(dataset, assignment):
    with pytest.raises(RunError, match="the runner asked for"):
        run_arm(lambda: WrongFold(SPACE), dataset, assignment)


class LabelProbe(Prior):
    """Records what the runner lets an arm see of the reference cause."""

    id = "T_probe"
    seen: list = []

    def _fit(self, data, labels, context):
        super()._fit(data, labels, context)
        LabelProbe.seen.append(("fit", dict(data.truth)))

    def predict(self, data, *, stage, fold_id=None):
        LabelProbe.seen.append((str(stage), dict(data.truth)))
        return super().predict(data, stage=stage, fold_id=fold_id)

    def feature_view(self, data):
        LabelProbe.seen.append(("explain", dict(data.truth)))
        return None


def test_an_arm_never_receives_the_reference_cause(dataset, assignment):
    """HARNESS 6b states this as a guarantee, so it is enforced by the runner, not by habit:
    every Dataset an arm is handed is blind."""
    LabelProbe.seen = []
    Prior.log = []
    run_arm(lambda: LabelProbe(SPACE), dataset, assignment)
    assert LabelProbe.seen, "the probe never ran"
    for where, truth in LabelProbe.seen:
        assert truth == {}, f"{where} was handed {len(truth)} reference causes"
    # The labels still reach a trained arm through fit's own argument.
    assert any(where == "fit" for where, _ in LabelProbe.seen)


def test_blind_keeps_everything_except_the_cause(dataset):
    blind = dataset.blind()
    assert blind.truth == {}
    assert blind.record_ids == dataset.record_ids
    assert blind.questions == dataset.questions
    assert (blind.answers() == dataset.answers()).all()
    assert blind.narratives() == dataset.narratives()
