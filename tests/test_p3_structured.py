"""P3 through the harness: selection on the runner's folds, its own out-of-fold set, the
training cause frequencies for a record that answered nothing, and what each fit leaned on."""

from __future__ import annotations

import json

import numpy as np
import pytest

import va.classifiers as classifiers
from twin_fixture import CAUSES, QUESTIONS, rows, write_data_file
from va.classifiers import Candidate
from va.contract import Stage, validate
from va.cv import run_arm
from va.features import encode_answers
from va.folds import FoldConfig, build_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.pipelines.base import FitContext, PipelineError
from va.pipelines.p3_structured import StructuredSupervised

SPACE = get_label_space("rakai_study34")

#: A candidate that reads the answer pattern, listed after one that cannot.
CANDIDATES = (
    Candidate("logistic", 0, (("quality", "bad"),)),
    Candidate("random_forest", 0, (("quality", "good"),)),
)


class PatternEstimator:
    """A stand-in for a classifier family: "good" remembers each answer pattern's cause, "bad"
    predicts the same flat vector for every record."""

    def __init__(self, candidate: Candidate) -> None:
        self.good = candidate.settings()["quality"] == "good"

    def fit(self, features, codes):
        self.classes_ = np.unique(codes)
        self.code_of: dict[tuple, int] = {}
        for row, code in zip(features, codes, strict=True):
            self.code_of.setdefault(tuple(row), int(code))
        return self

    def predict_proba(self, features):
        out = np.full((len(features), len(self.classes_)), 1.0 / len(self.classes_))
        if self.good:
            for i, row in enumerate(features):
                code = self.code_of.get(tuple(row))
                if code is not None:
                    out[i] = 0.0
                    out[i, list(self.classes_).index(code)] = 1.0
        return out


@pytest.fixture(autouse=True)
def fake_families(monkeypatch):
    monkeypatch.setattr(classifiers, "build_estimator", lambda c, seed: PatternEstimator(c))


@pytest.fixture
def dataset(tmp_path):
    return load_dataset(write_data_file(tmp_path / "data.csv"), SPACE)


@pytest.fixture
def assignment(dataset):
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    return build_folds(ids, [dataset.truth[r] for r in ids], config=config)


def _maker(made=None, candidates=CANDIDATES, **kwargs):
    def make():
        arm = StructuredSupervised(SPACE, candidates=candidates, **kwargs)
        if made is not None:
            made.append(arm)
        return arm

    return make


def test_p3_reads_the_answers_trains_and_declares_what_it_is():
    arm = StructuredSupervised(SPACE, candidates=CANDIDATES)
    assert (arm.id, arm.capabilities.trains, arm.capabilities.is_conventional) == (
        "P3",
        True,
        False,
    )
    assert arm.capabilities.consumes == frozenset({"structured"})
    config = arm.config()
    assert config["features"]["context"] == ["sex", "age band"]
    assert config["features"]["excluded"] == ["site", "year"]
    assert config["no_answers"] == "training-cause-frequencies"


def test_a_fit_without_selection_folds_is_refused(dataset):
    arm = StructuredSupervised(SPACE, candidates=CANDIDATES)
    ids = dataset.labelled_ids[:10]
    with pytest.raises(PipelineError, match="selection folds"):
        arm.fit(dataset.subset(ids), [dataset.truth[r] for r in ids], context=FitContext())


def test_one_run_fills_every_fold_and_the_holdout(dataset, assignment):
    made: list[StructuredSupervised] = []
    run = run_arm(_maker(made), dataset, assignment)
    assert run.model_id == "P3"
    for predictions in run.sets():
        validate(predictions, SPACE)
        assert predictions.probs.sum(axis=1) == pytest.approx(np.ones(len(predictions)))
    scored = sorted(r for part in run.outer for r in part.record_ids)
    assert scored == sorted(set(dataset.labelled_ids) - set(assignment.holdout_ids))
    # Every fit chose the candidate that can read the answers.
    assert {arm.selection.chosen.name for arm in made if arm.selection} == {"random_forest-00"}


def test_the_out_of_fold_set_comes_from_selection_and_covers_every_training_record(
    dataset, assignment
):
    run = run_arm(_maker(), dataset, assignment)
    for k, oof in enumerate(run.oof):
        assert sorted(oof.record_ids) == sorted(assignment.outer_train(k))
        assert oof.provenance.stage is Stage.OOF


def test_the_nested_out_of_fold_option_is_part_of_the_config_only_when_it_is_on():
    plain = StructuredSupervised(SPACE, candidates=CANDIDATES)
    nested = StructuredSupervised(SPACE, candidates=CANDIDATES, nested_oof=True)
    assert "oof" not in plain.config()
    assert "oof" in nested.config()
    assert plain.config_hash != nested.config_hash


def test_the_nested_out_of_fold_set_is_a_valid_out_of_fold_set_and_logs_its_choices(
    dataset, assignment
):
    made: list[StructuredSupervised] = []
    run = run_arm(_maker(made, nested_oof=True), dataset, assignment)
    for k, oof in enumerate(run.oof):
        assert sorted(oof.record_ids) == sorted(assignment.outer_train(k))
        assert oof.provenance.stage is Stage.OOF
        validate(oof, SPACE)
        assert oof.probs.sum(axis=1) == pytest.approx(np.ones(len(oof)))
    names = {candidate.name for candidate in CANDIDATES}
    for arm in made:
        choices = arm.selection_summary()["oof_nested_choices"]
        assert choices and set(choices) <= names
    assert "oof_nested_choices" not in _first_summary(dataset, assignment)


def _first_summary(dataset, assignment):
    made: list[StructuredSupervised] = []
    run_arm(_maker(made), dataset, assignment)
    return made[0].selection_summary()


def test_a_record_that_answered_nothing_gets_the_fits_cause_frequencies(tmp_path):
    records = rows()
    for question in QUESTIONS:  # one record answers no question at all
        records[0][question] = ""
    data = load_dataset(write_data_file(tmp_path / "data.csv", records), SPACE)
    ids = data.labelled_ids
    assignment = build_folds(
        ids,
        [data.truth[r] for r in ids],
        config=FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id),
    )
    arm = StructuredSupervised(SPACE, candidates=CANDIDATES)
    train = assignment.outer_train(0)
    selection = tuple((assignment.inner_train(0, j), assignment.inner_test(0, j)) for j in range(2))
    arm.fit(
        data.subset(train),
        [data.truth[r] for r in train],
        context=FitContext(fold_id="outer-0", extras={"selection_folds": selection}),
    )
    silent = records[0]["sid"]
    predictions = arm.predict(data.subset([silent]), stage=Stage.OUTER, fold_id="outer-0")
    assert predictions.probs[0] == pytest.approx(arm.prior)


def test_each_fold_reports_what_it_leaned_on_and_how_much_it_explained(dataset, assignment):
    run = run_arm(_maker(), dataset, assignment)
    assert len(run.explanations) == assignment.config.n_outer
    for fold in run.explanations:
        assert fold["metric"] == "agreement"
        assert -1.0 <= fold["pseudo_r2"] <= 1.0
        groups = fold["groups"]
        assert 0 < len(groups) <= 20
        assert [g["mean"] for g in groups] == sorted((g["mean"] for g in groups), reverse=True)
        assert set(groups[0]) == {"group", "mean", "spread"}
        # The questions carry the answer, so one of them leads, not sex or age.
        assert groups[0]["group"] in QUESTIONS
        assert fold["groups_measured"] == len(dataset.questions) + 2  # questions, sex, age


def test_the_explanation_names_only_groups_never_a_record(dataset, assignment):
    run = run_arm(_maker(), dataset, assignment)
    text = json.dumps(list(run.explanations))
    assert [r for r in dataset.record_ids if r in text] == []


def test_va_run_p3_stores_the_run_its_picks_and_its_explanations(tmp_path, monkeypatch, capsys):
    import va.cli
    import va.pipelines.p3_structured as p3

    monkeypatch.setattr(p3, "draw_candidates", lambda seed=0: CANDIDATES)
    data = write_data_file(tmp_path / "data.csv")
    folds = tmp_path / "folds" / "folds_v1.csv"
    common = ["--data", str(data), "--label-space", SPACE.id]
    assert va.cli.main(["folds", "build", *common, "--out", str(folds)]) == 0
    capsys.readouterr()
    results = tmp_path / "results"
    assert (
        va.cli.main(["run", "p3", *common, "--folds", str(folds), "--results", str(results)]) == 0
    )
    printed = capsys.readouterr().out
    assert "stored P3" in printed and "pseudo-R2" in printed

    [log_path] = results.glob("P3/*/*/selection.json")
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["config"]["pipeline"] == "P3"
    assert {fit["chosen"]["name"] for fit in log["fits"]} == {"random_forest-00"}
    assert all(fit["features"] > 0 for fit in log["fits"])

    [importance_path] = results.glob("P3/*/*/importance.json")
    importance = json.loads(importance_path.read_text(encoding="utf-8"))
    assert len(importance["folds"]) == 5
    assert all("pseudo_r2" in fold and fold["groups"] for fold in importance["folds"])


def test_va_run_p3_nested_oof_is_a_separate_configuration_and_logs_its_choices(
    tmp_path, monkeypatch, capsys
):
    import va.cli
    import va.pipelines.p3_structured as p3

    monkeypatch.setattr(p3, "draw_candidates", lambda seed=0: CANDIDATES)
    data = write_data_file(tmp_path / "data.csv")
    folds = tmp_path / "folds" / "folds_v1.csv"
    common = ["--data", str(data), "--label-space", SPACE.id]
    assert va.cli.main(["folds", "build", *common, "--out", str(folds)]) == 0
    results = tmp_path / "results"
    run = ["run", "p3", *common, "--folds", str(folds), "--results", str(results)]
    assert va.cli.main(run) == 0
    assert va.cli.main([*run, "--nested-oof"]) == 0  # no --overwrite needed: another config
    capsys.readouterr()

    logs = sorted(results.glob("P3/*/*/selection.json"))
    assert len(logs) == 2
    parsed = [json.loads(path.read_text(encoding="utf-8")) for path in logs]
    with_nested = [log for log in parsed if "oof" in log["config"]]
    assert len(with_nested) == 1
    assert all(fit["oof_nested_choices"] for fit in with_nested[0]["fits"])


def test_coefficients_are_reported_only_when_the_chosen_family_is_regression(
    dataset, assignment, monkeypatch
):
    class Regressor(PatternEstimator):
        def fit(self, features, codes):
            super().fit(features, codes)
            self.coef_ = np.arange(len(self.classes_) * features.shape[1], dtype=float).reshape(
                len(self.classes_), features.shape[1]
            )
            return self

    monkeypatch.setattr(classifiers, "build_estimator", lambda c, seed: Regressor(c))
    regression = (Candidate("logistic", 0, (("quality", "good"),)),)
    chosen_regression = run_arm(_maker(candidates=regression), dataset, assignment)
    reported = chosen_regression.explanations[0]["coefficients"]
    assert reported["family"] == "logistic"
    assert set(reported["per_cause"]) <= set(CAUSES)
    first = next(iter(reported["per_cause"].values()))
    assert 0 < len(first) <= 5
    assert set(first[0]) == {"feature", "coefficient"}
    # Every reported feature is a real encoded column, named so a reader can look it up.
    assert first[0]["feature"] in set(encode_answers(dataset).columns)

    # The same estimator under a family that is not regression reports no coefficients.
    chosen_forest = run_arm(_maker(), dataset, assignment)
    assert "coefficients" not in chosen_forest.explanations[0]


def test_coefficients_are_found_through_the_familys_scaling_pipeline(
    dataset, assignment, monkeypatch
):
    """The logistic family is a scaler and a regression in one sklearn pipeline, so the
    coefficients live on the last step. Reading the wrapper alone reports nothing at all."""

    class Wrapped:
        def __init__(self, candidate):
            self.inner = PatternEstimator(candidate)
            self.steps = [("scaler", object()), ("regression", self.inner)]

        def fit(self, features, codes):
            self.inner.fit(features, codes)
            self.classes_ = self.inner.classes_
            self.inner.coef_ = np.ones((len(self.classes_), features.shape[1]))
            return self

        def predict_proba(self, features):
            return self.inner.predict_proba(features)

    monkeypatch.setattr(classifiers, "build_estimator", lambda c, seed: Wrapped(c))
    regression = (Candidate("logistic", 0, (("quality", "good"),)),)
    run = run_arm(_maker(candidates=regression), dataset, assignment)
    reported = run.explanations[0]["coefficients"]
    assert reported["scale"] == "per standard deviation"
    assert reported["per_cause"], "coefficients must survive the pipeline wrapper"
