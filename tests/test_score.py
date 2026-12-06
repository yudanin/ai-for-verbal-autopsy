"""Scoring against the physician's cause: both runs, the comparator pick, and H1 and H5."""

from __future__ import annotations

import numpy as np
import pytest

from twin_fixture import CAUSES, write_data_file
from va.contract import PredictionSet
from va.cv import POOLED_FOLD_ID, ArmRun, run_arm
from va.folds import FoldConfig, build_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.pipelines.base import STRUCTURED, Capabilities, Pipeline
from va.pipelines.null import NullUniform
from va.policy import ANCHOR_POLICY_NAME, ANSWER_ALWAYS_NAME
from va.score import COMPARATOR_ID, decide, pick_comparators, pooled_comparator, score_arm

SPACE = get_label_space("rakai_study34")


class ReadsTheAnswers(Pipeline):
    """An untrained arm that maps each record's one "yes" answer to its cause, so it agrees with
    the physician on every labelled record."""

    id = "T_reads_answers"
    version = "1.0.0"
    capabilities = Capabilities(
        trains=False, is_conventional=False, consumes=frozenset({STRUCTURED})
    )

    def predict(self, data, *, stage, fold_id=None):
        self._require_fitted()
        probs = np.zeros((len(data.record_ids), len(self.label_space)))
        for i, answers in enumerate(data.answers()):
            probs[i, self.label_space.index(CAUSES[list(answers).index("yes")])] = 1.0
        return PredictionSet(
            record_ids=data.record_ids, probs=probs, provenance=self.provenance(stage, fold_id)
        )


@pytest.fixture
def dataset(tmp_path):
    return load_dataset(write_data_file(tmp_path / "data.csv"), SPACE)


@pytest.fixture
def assignment(dataset):
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    return build_folds(ids, [dataset.truth[r] for r in ids], config=config)


def _run(arm, dataset, assignment):
    return run_arm(lambda: arm(SPACE), dataset, assignment)


def _non_holdout(assignment):
    return {row.record_id for row in assignment.rows if not row.holdout}


def test_every_arm_is_scored_in_both_runs_against_the_physician_cause(dataset, assignment):
    scores = score_arm(_run(ReadsTheAnswers, dataset, assignment), dataset.truth, SPACE)
    assert [s.policy for s in scores] == [ANSWER_ALWAYS_NAME, ANCHOR_POLICY_NAME]
    for s in scores:
        assert s.outer.agreement.agreement == 1.0
        assert s.outer.agreement.n == len(_non_holdout(assignment))
        assert s.holdout.agreement.n == len(assignment.holdout_ids)


def test_an_uninformative_arm_answers_nothing_under_the_cutoff(dataset, assignment):
    no_cutoff, cutoff = score_arm(_run(NullUniform, dataset, assignment), dataset.truth, SPACE)
    assert no_cutoff.outer.agreement.coverage == 1.0
    assert cutoff.outer.agreement.coverage == 0.0
    assert cutoff.outer.agreement.agreement == 0.0


def test_the_comparator_is_each_outer_folds_best_on_its_out_of_fold_set(dataset, assignment):
    candidates = {
        "P1": _run(NullUniform, dataset, assignment),
        "P3": _run(ReadsTheAnswers, dataset, assignment),
    }
    picks = pick_comparators(candidates, dataset.truth, SPACE)
    assert picks == ("P3",) * assignment.config.n_outer
    pooled = pooled_comparator(candidates, picks, SPACE)
    assert pooled.provenance.model_id == COMPARATOR_ID
    assert pooled.provenance.fold_id == POOLED_FOLD_ID
    assert pooled.provenance.model_version == "picks:" + ",".join(picks)
    assert set(pooled.record_ids) == _non_holdout(assignment)


def test_a_tie_goes_to_the_candidate_listed_first(dataset, assignment):
    uniform = _run(NullUniform, dataset, assignment)
    picks = pick_comparators({"P2": uniform, "P1": uniform}, dataset.truth, SPACE)
    assert picks == ("P2",) * assignment.config.n_outer


def test_h1_and_h5_run_end_to_end_on_pooled_sets(dataset, assignment):
    answers = _run(ReadsTheAnswers, dataset, assignment)
    uniform = _run(NullUniform, dataset, assignment)
    decisions = decide(
        {"P6.1": answers, "P6.2": uniform},
        {"P1": uniform, "P3": uniform},
        dataset.truth,
        SPACE,
    )
    assert decisions.picks == ("P1",) * assignment.config.n_outer
    assert set(decisions.h1) == {"P6.1", "P6.2"}
    assert set(decisions.h5) == {"P6.1", "P6.2"}


def test_the_pick_reads_the_out_of_fold_sets_not_the_outer_fold_test_records(dataset, assignment):
    """A candidate that is right only on its outer-fold test records must not be picked: those are
    the records the comparator is scored on (HARNESS.md §6)."""
    answers = _run(ReadsTheAnswers, dataset, assignment)
    uniform = _run(NullUniform, dataset, assignment)
    scheme = answers.fold_scheme_hash
    right_on_test = ArmRun("A", scheme, outer=answers.outer, oof=uniform.oof)
    right_on_training = ArmRun("B", scheme, outer=uniform.outer, oof=answers.oof)
    picks = pick_comparators({"A": right_on_test, "B": right_on_training}, dataset.truth, SPACE)
    assert picks == ("B",) * assignment.config.n_outer
