"""P6.2.1: the questionnaire verbalised with the narrative; the rule chosen by the A6 rule."""

from __future__ import annotations

import csv
import json
import threading

import pytest

from twin_fixture import CAUSES, HEADER, QUESTIONS, rows, write_data_file
from va.contract import Stage
from va.cv import run_arm
from va.folds import FoldConfig, build_folds, write_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.llm import AnswerCache, Reply, load_prompt
from va.pipelines.base import SELECTION_FOLDS, FitContext, PipelineError
from va.pipelines.null import NullUniform
from va.pipelines.p6_2_fusion import DataLevelFusion
from va.select_a6 import Constraint, comparator_constraints, constraint_passes
from va.store import save_arm_run
from va.verbalize import FULL, POSITIVES_ONLY, Verbaliser

SPACE = get_label_space("rakai_study34")
TEXTS = {q: f"Was there sign {q}?" for q in QUESTIONS}


class QuestionnaireBackend:
    """Reads the cause off the questionnaire: under V3 it answers the named cause at 0.9; under
    V1 it answers it at 0.6 (so V3 wins on agreement when both are right) — unless ``v3_wrong``
    names the narrative's record ids, where V3 answers another cause."""

    def __init__(self, *, v3_wrong=()):
        self.v3_wrong = set(v3_wrong)
        self.base_url = "https://fake/v1"
        self.calls = []
        self._lock = threading.Lock()

    def models(self):
        return ["mistralai/Ministral-3-14B-Instruct-2512-BF16"]

    def chat(self, model, system, user, *, decoding, max_tokens=None, schema=None):
        with self._lock:
            self.calls.append(user)
        full = "[Conditions diagnosed" in user  # V3 writes section headings
        # Which question was answered yes: the cause's position in CAUSES.
        named = None
        for i, q in enumerate(QUESTIONS):
            if full and f"Was there sign {q}: yes" in user:
                named = CAUSES[i]
            if not full and f"Was there sign {q}" in user:
                named = CAUSES[i]
        record = (
            user.split("narrative for record ")[-1].split("\n")[0]
            if "narrative for record" in user
            else ""
        )
        if named is None:
            causes = [{"cause": "Malaria", "probability": 1.0}]
        elif full and record in self.v3_wrong:
            other = next(c for c in CAUSES if c != named)
            causes = [{"cause": other, "probability": 0.9}, {"cause": named, "probability": 0.1}]
        elif full:
            causes = [{"cause": named, "probability": 0.9}]
            if named != "Malaria":
                causes.append({"cause": "Malaria", "probability": 0.1})
        else:
            causes = [{"cause": named, "probability": 0.6}]
            if named != "Malaria":
                causes.append({"cause": "Malaria", "probability": 0.4})
        content = json.dumps({"reasoning": "r", "rationale": "s", "causes": causes})
        return Reply(content, "stop", model, "vllm-fake", 30, 20, 0.01)


@pytest.fixture
def dataset(tmp_path):
    return load_dataset(write_data_file(tmp_path / "data.csv", rows()), SPACE)


@pytest.fixture
def assignment(dataset):
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    return build_folds(ids, [dataset.truth[r] for r in ids], config=config)


@pytest.fixture
def prompt(tmp_path):
    path = tmp_path / "p6_2_test.txt"
    path.write_text(
        "[system]\n{cause_list}\n{redaction_tokens}\n"
        "[user]\n{demographics}\n{questionnaire}\nNARRATIVE:\n{narrative}\n",
        encoding="utf-8",
    )
    return load_prompt(path, SPACE.causes)


def make_arm(prompt, tmp_path, dataset, backend=None, rules=(POSITIVES_ONLY, FULL), **kwargs):
    verbalisers = [Verbaliser(rule, tuple(dataset.questions), TEXTS) for rule in rules]
    return DataLevelFusion(
        SPACE,
        backend=backend or QuestionnaireBackend(),
        prompt=prompt,
        cache=AnswerCache(tmp_path / "cache"),
        verbalisers=verbalisers,
        concurrency=4,
        **kwargs,
    )


def test_p6_2_declares_data_level_fusion_and_hashes_its_rules(prompt, tmp_path, dataset):
    arm = make_arm(prompt, tmp_path, dataset)
    assert (
        arm.id == "P6.2.1-ministral3-14b"
        and arm.capabilities.trains
        and not arm.capabilities.is_conventional
    )
    assert arm.capabilities.consumes == {"structured", "narrative"}
    config = arm.config()
    assert [r["rule"] for r in config["verbalisation"]["rules"]] == ["V1", "V3"]
    assert "comparator" in config["verbalisation"]["selection"]
    other = make_arm(prompt, tmp_path, dataset, rules=(FULL,))
    assert other.config_hash != arm.config_hash
    samples = arm.sample_prompts()
    assert set(samples) == {"V1", "V3"} and "DEMOGRAPHICS: 58-year-old female" in samples["V3"]
    with pytest.raises(PipelineError, match="same rule twice"):
        make_arm(prompt, tmp_path, dataset, rules=(FULL, FULL))
    # P5's prompt has nowhere to put the questionnaire: refused, not silently narrative-only.
    narrative_only = tmp_path / "p5_like.txt"
    narrative_only.write_text(
        "[system]\n{cause_list}\n[user]\nNarrative:\n{narrative}\n", encoding="utf-8"
    )
    with pytest.raises(PipelineError, match="user template carries"):
        make_arm(load_prompt(narrative_only, SPACE.causes), tmp_path, dataset)


def test_the_fit_chooses_the_rule_with_the_highest_agreement_and_builds_the_oof_set(
    prompt, tmp_path, dataset, assignment
):
    arm = make_arm(prompt, tmp_path, dataset)
    train = assignment.outer_train(0)
    folds = tuple(
        (assignment.inner_train(0, j), assignment.inner_test(0, j))
        for j in range(assignment.config.n_inner)
    )
    labels = [dataset.truth[r] for r in train]
    subset = dataset.subset(train).blind()
    arm.fit(subset, labels, context=FitContext(fold_id="outer-0", extras={SELECTION_FOLDS: folds}))
    # Both rules name the right cause for every narrated record; V3 at 0.9 and V1 at 0.6 agree
    # equally, so the tie keeps the earlier rule, V1.
    log = arm.selection_summary()
    assert log["chosen"]["name"] == "V1" and log["scores"]["V1"] == log["scores"]["V3"]
    assert log["constraint"] is None and log["constraint_fallback"] is False
    assert log["selection_fold_picks"] == ["V1", "V1"]
    assert set(log["csmf_resampled"]) == {"V1", "V3"}
    oof = arm.out_of_fold()
    assert oof is not None and oof.record_ids == tuple(train)
    assert oof.provenance.stage is Stage.OOF and oof.provenance.fold_id == "outer-0"
    # The outer prediction uses the chosen rule's answers: the named cause on top, at 0.6 (or
    # 1.0 when the named cause is Malaria, which V1 lists alone).
    test_ids = assignment.outer_test(0)
    test = dataset.subset(test_ids).blind()
    predictions = arm.predict(test, stage=Stage.OUTER, fold_id="outer-0")
    tops = [SPACE.causes[j] for j in predictions.probs.argmax(axis=1)]
    assert tops == [dataset.truth[r] for r in test_ids]
    assert {round(float(predictions.probs[i].max()), 1) for i in range(len(test_ids))} == {0.6, 1.0}
    # A record without a narrative is still asked: the questionnaire names its cause.
    assert any(not r.narrative for r in test.records)
    assert arm.stats.no_narrative == 0


def test_the_constraint_drops_a_rule_whose_csmf_falls_short_and_falls_back_when_none_pass(
    prompt, tmp_path, dataset, assignment
):
    # V3 names the wrong cause for half of the records: higher confidence, lower agreement and
    # a worse CSMF. With a tight constraint V3 is excluded; with an impossible one, the fallback
    # takes the rule with the higher CSMF.
    train = assignment.outer_train(0)
    wrong = {r.split("-")[-1].lstrip("0") for r in train[::2]}
    backend = QuestionnaireBackend(v3_wrong=wrong)
    folds = tuple(
        (assignment.inner_train(0, j), assignment.inner_test(0, j))
        for j in range(assignment.config.n_inner)
    )
    labels = [dataset.truth[r] for r in train]
    subset = dataset.subset(train).blind()
    arm = make_arm(prompt, tmp_path, dataset, backend=backend)
    arm.fit(subset, labels, context=FitContext(fold_id="outer-0", extras={SELECTION_FOLDS: folds}))
    log = arm.selection_summary()
    assert log["chosen"]["name"] == "V1" and log["scores"]["V1"] > log["scores"]["V3"]
    v1_csmf = log["csmf_resampled"]["V1"]

    impossible = Constraint("outer-0", "P3", 0.99, 1.5, len(train))
    strict = make_arm(
        prompt, tmp_path, dataset, backend=backend, constraints={"outer-0": impossible}
    )
    strict.fit(
        subset, labels, context=FitContext(fold_id="outer-0", extras={SELECTION_FOLDS: folds})
    )
    assert strict.selection_summary()["constraint_fallback"] is True
    assert strict.selection_summary()["constraint"]["comparator"] == "P3"
    assert constraint_passes(v1_csmf, impossible) is False
    assert constraint_passes(v1_csmf, None) is True
    assert constraint_passes(0.70, Constraint("x", "P3", 0.5, 0.74, 10)) is True
    assert constraint_passes(0.68, Constraint("x", "P3", 0.5, 0.74, 10)) is False


def test_comparator_constraints_come_from_the_stored_arms_or_are_empty(
    prompt, tmp_path, dataset, assignment
):
    results = tmp_path / "results"
    assert comparator_constraints(results, dataset, assignment) == {}
    # A stored P3 stand-in: the null arm under P3's name.
    stand_in = type("P3StandIn", (NullUniform,), {"id": "P3"})
    save_arm_run(run_arm(lambda: stand_in(SPACE), dataset, assignment), results)
    constraints = comparator_constraints(results, dataset, assignment)
    assert set(constraints) == {"outer-0", "outer-1", "outer-2", "holdout-model"}
    c = constraints["outer-0"]
    assert c.comparator == "P3" and c.n == len(assignment.outer_train(0))
    assert 0.0 <= c.csmf_resampled <= 1.0
    assert constraints["holdout-model"].n == len(dataset.labelled_ids) - len(assignment.holdout_ids)


def _cli_data(tmp_path):
    data = write_data_file(tmp_path / "data.csv", rows())
    dataset = load_dataset(data, SPACE)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    folds, _ = write_folds(
        build_folds(ids, [dataset.truth[r] for r in ids], config=config), tmp_path / "folds.csv"
    )
    # The loader checks the codebook lists every data column in order; the verbaliser reads the
    # question texts from it.
    codebook = tmp_path / "codebook.csv"
    with codebook.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["variable", "question", "module"])
        for column in HEADER:
            writer.writerow([column, TEXTS.get(column, ""), "adult"])
    return data, folds, codebook


def test_va_run_p6_2_1_stores_the_run_its_record_and_its_selection_log(
    tmp_path, monkeypatch, capsys
):
    import va.cli_llm as cli_llm
    from va.cli import main

    backend = QuestionnaireBackend()
    monkeypatch.setattr(cli_llm, "backend_from_env", lambda: backend)
    data, folds, codebook = _cli_data(tmp_path)
    prompt = tmp_path / "p6_2_t.txt"
    prompt.write_text(
        "[system]\n{cause_list}\n{redaction_tokens}\n"
        "[user]\n{demographics}\n{questionnaire}\nNARRATIVE:\n{narrative}\n",
        encoding="utf-8",
    )
    common = [
        "--data",
        str(data),
        "--label-space",
        SPACE.id,
        "--folds",
        str(folds),
        "--codebook",
        str(codebook),
        "--prompt",
        str(prompt),
        "--cache",
        str(tmp_path / "cache"),
    ]
    results = tmp_path / "results"
    capsys.readouterr()
    assert main(["run", "p6.2.1", *common, "--results", str(results)]) == 0
    printed = capsys.readouterr().out
    assert "stored P6.2.1-ministral3-14b in" in printed and "rules chosen" in printed
    [record_path] = results.glob("P6.2.1-ministral3-14b/*/*/prompted.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["config"]["pipeline"] == "P6.2.1-ministral3-14b"
    assert set(record["sample_prompts"]) == {"V1", "V3"}
    assert record["constraints"] == {}  # no comparator run stored
    assert len(record["fits"]) == 4 and all(f["chosen"] == "V1" for f in record["fits"])
    assert "narrative for record" not in record_path.read_text(encoding="utf-8")
    log = json.loads((record_path.parent / "selection.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in log["config"]["candidates"]] == ["V1", "V3"]
    assert log["fits"][0]["chosen"]["family"] == "verbalisation"
    # Every development record was asked once per rule, every holdout record once under the
    # chosen rule; the OOF sets and the holdout model's selection came from the cache.
    from va.folds import read_folds

    assignment = read_folds(folds)
    n_holdout = len(assignment.holdout_ids)
    n_dev = len(load_dataset(data, SPACE).labelled_ids) - n_holdout
    assert len(backend.calls) == 2 * n_dev + n_holdout

    # The site summary and the records table read the fusion run.
    monkeypatch.setenv("VA_SITE_CODE", "a-test-code-only")
    from va.report import summarize_store

    dataset = load_dataset(data, SPACE)
    summary = summarize_store(results, dataset, assignment, data_path=data)
    [run] = summary["runs"]
    assert run["model_id"] == "P6.2.1-ministral3-14b" and run["llm"]["sample_prompts"]["V3"]
    assert run["fits"][0]["csmf_resampled"]["V1"] is not None
    assert run["engine"] is None

    # The smoke test under one rule — and without --prompt it takes the fusion prompt, not P5's.
    smoke = [
        "llm",
        "smoke",
        *common[:4],
        "--codebook",
        str(codebook),
        "--cache",
        str(tmp_path / "cache"),
    ]
    assert main([*smoke, "--arm", "p6.2.1", "--rule", "V1", "--n", "2"]) == 0
    assert "prompt p6_2_v1" in capsys.readouterr().out
    assert (
        main(
            [
                "llm",
                "smoke",
                *common[:4],
                *common[6:],
                "--arm",
                "p6.2.1",
                "--rule",
                "V3",
                "--n",
                "3",
            ]
        )
        == 0
    )
    assert "rule V3" in capsys.readouterr().out
