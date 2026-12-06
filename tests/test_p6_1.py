"""P6.1: learned fusion of stored arms' out-of-fold predictions (docs/decisions.md p6-1-options)."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from test_p6_2 import _cli_data
from twin_fixture import rows, write_data_file
from va.classifiers import FAMILIES, draw_candidates
from va.contract import PredictionSet, Stage
from va.cv import run_arm
from va.folds import FoldConfig, build_folds, read_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.pipelines.base import STRUCTURED, Capabilities, Pipeline, PipelineError
from va.pipelines.null import NullUniform
from va.pipelines.p3_structured import StructuredSupervised
from va.pipelines.p6_1_fusion import (
    SOFT_VOTE,
    SOFT_VOTE_FAMILY,
    FusionInput,
    LearnedFusion,
    choose,
)
from va.select_a6 import Constraint
from va.store import save_arm_run

SPACE = get_label_space("rakai_study34")
#: The cause each stage's predictions point to, so a test can tell where a number came from.
MARK = {Stage.OOF: 0, Stage.OUTER: 1, Stage.HOLDOUT: 2}


class StageMarker(Pipeline):
    """A trained arm whose every prediction names the cause of the stage it was made for."""

    version = "0.0.1"
    capabilities = Capabilities(
        trains=True, is_conventional=False, consumes=frozenset({STRUCTURED})
    )

    def __init__(self, label_space, *, model_id: str = "PM", makes_oof: bool = True) -> None:
        self.id = model_id
        if not makes_oof:
            self.capabilities = replace(self.capabilities, makes_oof=False)
        super().__init__(label_space, config_hash=f"marker-{model_id}")

    def _fit(self, data: Any, labels, context) -> None:
        pass

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        ids = tuple(data.record_ids)
        probs = np.full((len(ids), len(self.label_space)), 0.3 / (len(self.label_space) - 1))
        probs[:, MARK[stage]] = 0.7
        return PredictionSet(
            record_ids=ids, probs=probs, provenance=self.provenance(stage, fold_id)
        )


@pytest.fixture
def dataset(tmp_path):
    return load_dataset(write_data_file(tmp_path / "data.csv", rows()), SPACE)


@pytest.fixture
def assignment(dataset):
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    return build_folds(ids, [dataset.truth[r] for r in ids], config=config)


def _input(make, dataset, assignment) -> FusionInput:
    run = run_arm(make, dataset, assignment)
    return FusionInput(run.model_id, run.outer[0].provenance.config_hash, run)


def _top(predictions: PredictionSet) -> set[str]:
    return {SPACE.causes[j] for j in np.argmax(predictions.probs, axis=1)}


def test_each_fit_reads_out_of_fold_inputs_and_predicts_from_the_matching_sets(dataset, assignment):
    a = _input(lambda: StageMarker(SPACE, model_id="PA"), dataset, assignment)
    b = _input(lambda: StageMarker(SPACE, model_id="PB"), dataset, assignment)
    made = []

    def make():
        arm = LearnedFusion(SPACE, name="P6.1.9", inputs=[a, b], candidates=())
        made.append(arm)
        return arm

    run = run_arm(make, dataset, assignment)
    assert run.model_id == "P6.1.9"
    # Fitted on the inputs' out-of-fold sets: its own out-of-fold set (soft voting) shows them.
    assert all(_top(s) == {SPACE.causes[MARK[Stage.OOF]]} for s in run.oof)
    # Each outer fold's test records predicted from the inputs' outer-fold sets.
    assert all(_top(s) == {SPACE.causes[MARK[Stage.OUTER]]} for s in run.outer)
    # The holdout predicted from the inputs' holdout sets.
    assert _top(run.holdout) == {SPACE.causes[MARK[Stage.HOLDOUT]]}
    summary = made[0].selection_summary()
    assert summary["chosen"]["family"] == SOFT_VOTE_FAMILY and summary["inputs"] == [
        a.name,
        b.name,
    ]
    # The explanation measures each input as one group.
    assert {g["group"] for g in run.explanations[0]["groups"]} <= {"PA", "PB"}


def test_the_h4_control_combines_a_single_input(dataset, assignment):
    # P6.1.0 is the combiner search over P3 alone (h2-h4-tests); no other option may have one.
    a = _input(lambda: StageMarker(SPACE, model_id="PA"), dataset, assignment)
    run = run_arm(
        lambda: LearnedFusion(SPACE, name="P6.1.0", inputs=[a], candidates=()), dataset, assignment
    )
    assert run.model_id == "P6.1.0"
    assert all(_top(s) == {SPACE.causes[MARK[Stage.OUTER]]} for s in run.outer)
    # Restricted to the trained families, as H4 reads it, it still takes one input.
    LearnedFusion(SPACE, name="P6.1.0-trained", inputs=[a], soft_vote=False)


def test_inputs_that_would_break_the_arm_are_refused(dataset, assignment):
    a = _input(lambda: StageMarker(SPACE, model_id="PA"), dataset, assignment)
    conventional = _input(lambda: StageMarker(SPACE, model_id="P1"), dataset, assignment)
    with pytest.raises(PipelineError, match="conventional-algorithm"):
        LearnedFusion(SPACE, name="P6.1.1", inputs=[a, conventional], candidates=())
    no_oof = _input(lambda: StageMarker(SPACE, model_id="PX", makes_oof=False), dataset, assignment)
    with pytest.raises(Exception, match="out-of-fold"):
        LearnedFusion(SPACE, name="P6.1.1", inputs=[a, no_oof], candidates=())
    with pytest.raises(PipelineError, match="at least two inputs"):
        LearnedFusion(SPACE, name="P6.1.1", inputs=[a], candidates=())
    with pytest.raises(PipelineError, match="named P6.1"):
        LearnedFusion(SPACE, name="P8", inputs=[a, a], candidates=())
    with pytest.raises(PipelineError, match="at least one input"):
        LearnedFusion(SPACE, name="P6.1.0", inputs=[], candidates=())
    other = replace(a, model_id="PB", run=replace(a.run, fold_scheme_hash="another"))
    with pytest.raises(PipelineError, match="different fold schemes"):
        LearnedFusion(SPACE, name="P6.1.1", inputs=[a, other], candidates=())
    fusion = replace(a, model_id="P6.1.2")
    b = _input(lambda: StageMarker(SPACE, model_id="PB"), dataset, assignment)
    with pytest.raises(PipelineError, match="other fusions"):
        LearnedFusion(SPACE, name="P6.1.1", inputs=[b, fusion], candidates=())


def test_the_a6_rule_picks_agreement_within_the_csmf_constraint_and_falls_back_on_csmf():
    candidates = [SOFT_VOTE, *draw_candidates(n=1, families=("logistic", "xgboost"))]
    names = [c.name for c in candidates]
    scores = {
        names[0]: {"agreement": 0.50, "csmf_resampled": 0.70},
        names[1]: {"agreement": 0.55, "csmf_resampled": 0.60},
        names[2]: {"agreement": 0.52, "csmf_resampled": 0.68},
    }
    constraint = Constraint("outer-0", "P3", 0.48, 0.70, 100)
    # 0.60 is more than 5 points below 0.70, so the best agreement is out.
    assert choose(candidates, scores, constraint) == (candidates[2], False)
    assert choose(candidates, scores, None) == (candidates[1], False)
    strict = Constraint("outer-0", "P3", 0.48, 0.80, 100)
    assert choose(candidates, scores, strict) == (candidates[0], True)
    tied = {n: {"agreement": 0.5, "csmf_resampled": 0.7} for n in names}
    assert choose(candidates, tied, constraint) == (candidates[0], False)


def test_a_real_option_searches_every_combiner_and_logs_its_choice(dataset, assignment):
    p3 = _input(
        lambda: StructuredSupervised(SPACE, candidates=draw_candidates(n=1)), dataset, assignment
    )
    null = _input(lambda: NullUniform(SPACE), dataset, assignment)
    made = []

    def make():
        arm = LearnedFusion(
            SPACE, name="P6.1.4", inputs=[p3, null], candidates=draw_candidates(n=1)
        )
        made.append(arm)
        return arm

    run = run_arm(make, dataset, assignment)
    assert len(run.outer) == 3 and len(run.oof) == 3 and run.holdout is not None
    summary = made[0].selection_summary()
    assert set(summary["best_by_family"]) == {SOFT_VOTE_FAMILY, *FAMILIES}
    assert summary["features"] == 2 * len(SPACE) and summary["candidates"] == 1 + len(FAMILIES)
    assert set(summary["csmf_resampled"]) == set(summary["scores"])
    config = made[0].config()
    assert config["inputs"] == [
        {"model_id": "P3", "config_hash": p3.config_hash},
        {"model_id": "P0_null_uniform", "config_hash": null.config_hash},
    ]
    # Another list of inputs is another configuration.
    swapped = LearnedFusion(
        SPACE, name="P6.1.4", inputs=[null, p3], candidates=draw_candidates(n=1)
    )
    assert swapped.config_hash != made[0].config_hash


def test_va_run_p6_1_stores_the_option_and_its_selection_log(tmp_path, capsys):
    from va.cli import main

    data, folds, codebook = _cli_data(tmp_path)
    dataset = load_dataset(data, SPACE)
    assignment = read_folds(folds)
    results = tmp_path / "results"
    p3 = run_arm(
        lambda: StructuredSupervised(SPACE, candidates=draw_candidates(n=1)), dataset, assignment
    )
    save_arm_run(p3, results)
    save_arm_run(run_arm(lambda: StageMarker(SPACE, model_id="PB"), dataset, assignment), results)
    args = ["run", "p6.1", "--name", "P6.1.1", "--inputs", "P3", "PB", "--data", str(data)]
    args += ["--label-space", SPACE.id, "--folds", str(folds), "--results", str(results)]
    assert main([*args, "--per-family", "1"]) == 0
    printed = capsys.readouterr().out
    assert "stored P6.1.1" in printed and "outer-0: chose" in printed
    [log_path] = results.glob("P6.1.1/*/*/selection.json")
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["config"]["families"][0] == SOFT_VOTE_FAMILY
    assert [f["fold_id"] for f in log["fits"]][-1] == "holdout-model"
    # An input that is not stored is named, and nothing is stored.
    bad = ["run", "p6.1", "--name", "P6.1.2", "--inputs", "P3", "P9", *args[6:]]
    assert main([*bad, "--per-family", "1"]) == 1
    assert "P9 is not stored" in capsys.readouterr().err
    assert not list(results.glob("P6.1.2/*"))


def test_a_run_restricted_to_one_family_keeps_that_familys_settings(tmp_path, capsys):
    from va.cli import main

    data, folds, codebook = _cli_data(tmp_path)
    dataset = load_dataset(data, SPACE)
    assignment = read_folds(folds)
    results = tmp_path / "results"
    save_arm_run(
        run_arm(
            lambda: StructuredSupervised(SPACE, candidates=draw_candidates(n=1)),
            dataset,
            assignment,
        ),
        results,
    )
    save_arm_run(run_arm(lambda: StageMarker(SPACE, model_id="PB"), dataset, assignment), results)
    common = ["--inputs", "P3", "PB", "--data", str(data), "--label-space", SPACE.id]
    common += ["--folds", str(folds), "--results", str(results), "--per-family", "2"]
    args = ["run", "p6.1", "--name", "P6.1.4-mlp", "--combiners", "mlp", *common]
    assert main(args) == 0
    [log_path] = results.glob("P6.1.4-mlp/*/*/selection.json")
    config = json.loads(log_path.read_text(encoding="utf-8"))["config"]
    # Only that family, with the settings it has in the full list (drawn family by family).
    full = [c.as_dict() for c in draw_candidates(n=2) if c.family == "mlp"]
    assert config["families"] == ["mlp"] and config["candidates"] == full
    # The name must say which family the run is restricted to.
    bad = ["run", "p6.1", "--name", "P6.1.4", "--combiners", "mlp", *common]
    assert main(bad) == 1
    assert "is named <option>-mlp" in capsys.readouterr().err
    # All four trained families, no soft voting: "-trained" (H4's control, h2-h4-tests).
    trained = ["--combiners", "logistic", "random_forest", "xgboost", "mlp"]
    assert main(["run", "p6.1", "--name", "P6.1.4-trained", *trained, *common]) == 0
    [log_path] = results.glob("P6.1.4-trained/*/*/selection.json")
    config = json.loads(log_path.read_text(encoding="utf-8"))["config"]
    assert "soft_vote" not in config["families"] and len(config["families"]) == 4


def test_p7_pairs_a_conventional_algorithm_with_another_arm(dataset, assignment):
    from va.pipelines.p6_1_fusion import ConventionalNarrativeFusion

    p1 = _input(lambda: StageMarker(SPACE, model_id="P1"), dataset, assignment)
    other = _input(lambda: StageMarker(SPACE, model_id="PB"), dataset, assignment)
    third = _input(lambda: StageMarker(SPACE, model_id="PC"), dataset, assignment)
    made = []

    def make():
        arm = ConventionalNarrativeFusion(
            SPACE, name="P7.1", inputs=[p1, other], candidates=draw_candidates(n=1)
        )
        made.append(arm)
        return arm

    run = run_arm(make, dataset, assignment)
    assert run.model_id == "P7.1" and len(run.outer) == 3 and run.holdout is not None
    # The four trained families only: no soft voting.
    families = made[0].config()["families"]
    assert SOFT_VOTE_FAMILY not in families and set(families) == set(FAMILIES)
    with pytest.raises(PipelineError, match="conventional algorithm"):
        ConventionalNarrativeFusion(SPACE, name="P7.2", inputs=[other, third], candidates=())
    with pytest.raises(PipelineError, match="named P7"):
        ConventionalNarrativeFusion(SPACE, name="P6.1.5", inputs=[p1, other], candidates=())
    # P6.1 still refuses the conventional algorithms.
    with pytest.raises(PipelineError, match="conventional-algorithm"):
        LearnedFusion(SPACE, name="P6.1.5", inputs=[p1, other], candidates=())


def test_va_run_p7_stores_the_option(tmp_path, capsys):
    from va.cli import main

    data, folds, codebook = _cli_data(tmp_path)
    dataset = load_dataset(data, SPACE)
    assignment = read_folds(folds)
    results = tmp_path / "results"
    p3 = run_arm(
        lambda: StructuredSupervised(SPACE, candidates=draw_candidates(n=1)), dataset, assignment
    )
    save_arm_run(p3, results)
    save_arm_run(run_arm(lambda: StageMarker(SPACE, model_id="P2"), dataset, assignment), results)
    save_arm_run(run_arm(lambda: StageMarker(SPACE, model_id="PB"), dataset, assignment), results)
    args = ["run", "p7", "--name", "P7.2", "--inputs", "P2", "PB", "--data", str(data)]
    args += ["--label-space", SPACE.id, "--folds", str(folds), "--results", str(results)]
    assert main([*args, "--per-family", "1"]) == 0
    assert "stored P7.2" in capsys.readouterr().out
    [log_path] = results.glob("P7.2/*/*/selection.json")
    config = json.loads(log_path.read_text(encoding="utf-8"))["config"]
    assert [i["model_id"] for i in config["inputs"]] == ["P2", "PB"]
    assert SOFT_VOTE_FAMILY not in config["families"]
