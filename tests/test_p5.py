"""P5: the prompted arm. A fake backend answers from the narrative; no model is involved."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from twin_fixture import CAUSES, rows, write_data_file
from va.contract import Stage, validate
from va.cv import pool_outer, run_arm
from va.folds import FoldConfig, build_folds, read_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.llm import AnswerCache, Decoding, Reply, load_prompt
from va.pipelines.base import FitContext, PipelineError
from va.pipelines.p5_prompted import PromptedLLM
from va.policy import ANSWER_ALWAYS

SPACE = get_label_space("rakai_study34")


class FakeBackend:
    """Answers with the cause the narrative names at 0.8 and Malaria at 0.2; scripted failures.

    ``cut_off`` narratives are answered with ``finish_reason`` ``length`` on the first budget and
    a full answer on the second; ``broken`` ones are cut off on both budgets.
    """

    def __init__(
        self, *, cut_off=(), broken=(), served=("mistralai/Ministral-3-14B-Instruct-2512-BF16",)
    ):
        self.cut_off = set(cut_off)
        self.broken = set(broken)
        self.served = list(served)
        self.base_url = "https://fake/v1"
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def models(self):
        return self.served

    def chat(self, model, system, user, *, decoding, max_tokens=None, schema=None):
        with self._lock:
            self.calls.append(
                {"model": model, "user": user, "max_tokens": max_tokens, "schema": schema}
            )
        narrative = user.split("Narrative:\n", 1)[1]
        cut = narrative in self.broken or (
            narrative in self.cut_off and max_tokens == decoding.max_tokens
        )
        if cut:
            return Reply(
                '{"reasoning": "half', "length", model, "vllm-fake", 30, max_tokens or 0, 0.01
            )
        named = next((c for c in CAUSES if c in narrative), "Malaria")
        causes = [{"cause": named, "probability": 0.8}]
        if named != "Malaria":
            causes.append({"cause": "Malaria", "probability": 0.2})
        content = json.dumps({"reasoning": "r", "rationale": "s", "causes": causes})
        return Reply(content, "stop", model, "vllm-fake", 30, 20, 0.01)


@pytest.fixture
def dataset(tmp_path):
    records = rows()
    for record in records:
        if record["narrative"] and record["physician_cause"] in CAUSES:
            record["narrative"] = (
                f"record {record['sid']}: the family said the death was from "
                f"{record['physician_cause']}"
            )
    return load_dataset(write_data_file(tmp_path / "data.csv", records), SPACE)


@pytest.fixture
def assignment(dataset):
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    return build_folds(ids, [dataset.truth[r] for r in ids], config=config)


@pytest.fixture
def prompt(tmp_path):
    path = tmp_path / "p5_test.txt"
    path.write_text(
        "[system]\nPick from:\n{cause_list}\nTokens {redaction_tokens}.\n"
        "[user]\nNarrative:\n{narrative}\n",
        encoding="utf-8",
    )
    return load_prompt(path, SPACE.causes)


def make_arm(prompt, tmp_path, backend=None, **kwargs):
    return PromptedLLM(
        SPACE,
        backend=backend or FakeBackend(),
        prompt=prompt,
        cache=AnswerCache(tmp_path / "cache"),
        concurrency=kwargs.pop("concurrency", 4),
        **kwargs,
    )


def test_p5_declares_no_training_and_hashes_its_prompt_model_and_decoding(prompt, tmp_path):
    arm = make_arm(prompt, tmp_path)
    # Another registered model is another arm id, and the arm carries that model's request extras.
    gemma = make_arm(prompt, tmp_path, model="google/gemma-4-26B-A4B-it", revision="4d7ae498")
    assert gemma.id == "P5-gemma4-26b-a4b" and gemma.request_extra == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert gemma.config()["model_tag"] == "gemma4-26b-a4b" and arm.request_extra == {}
    assert (arm.id, arm.capabilities.trains, arm.capabilities.is_conventional) == (
        "P5-ministral3-14b",
        False,
        False,
    )
    config = arm.config()
    assert config["prompt"]["hash"] == prompt.hash and config["inputs"] == "narrative only"
    assert config["decoding"] == {
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": 1000,
        "retry_max_tokens": 2000,
    }
    other_prompt = load_prompt(prompt.path, SPACE.causes[:5])
    assert make_arm(other_prompt, tmp_path).config_hash != arm.config_hash
    assert (
        make_arm(prompt, tmp_path, decoding=Decoding(max_tokens=500)).config_hash != arm.config_hash
    )
    assert make_arm(prompt, tmp_path, revision="other").config_hash != arm.config_hash


def test_predictions_come_from_the_listed_causes_and_uniform_where_there_is_no_narrative(
    prompt, tmp_path, dataset
):
    arm = make_arm(prompt, tmp_path)
    ids = dataset.labelled_ids[:14]
    subset = dataset.subset(ids).blind()
    predictions = arm.fit(subset, context=FitContext(fold_id="outer-0")).predict(
        subset, stage=Stage.OUTER, fold_id="outer-0"
    )
    validate(predictions, SPACE)
    narratives = subset.narratives()
    for i, (r, text) in enumerate(zip(ids, narratives, strict=True)):
        row = predictions.probs[i]
        if not text:
            assert np.allclose(row, 1 / len(SPACE))
        else:
            named = dataset.truth[r]
            if named == "Malaria":
                assert row[SPACE.index("Malaria")] == pytest.approx(1.0)
            else:
                assert row[SPACE.index(named)] == pytest.approx(0.8)
                assert row[SPACE.index("Malaria")] == pytest.approx(0.2)
            assert row.sum() == pytest.approx(1.0)
    summary = arm.run_summary()
    assert summary["fold_id"] == "outer-0"
    assert summary["no_narrative"] == sum(1 for t in narratives if not t)
    assert summary["asked"] == len(ids) - summary["no_narrative"] and summary["cached"] == 0
    assert summary["fingerprints"] == ["vllm-fake"] and summary["failed"] == 0


def test_a_cut_off_answer_is_retried_once_with_the_larger_budget_then_uniform(
    prompt, tmp_path, dataset
):
    ids = [r for r in dataset.labelled_ids if dataset.subset([r]).narratives()[0]][:3]
    texts = dataset.subset(ids).narratives()
    backend = FakeBackend(cut_off={texts[0]}, broken={texts[1]})
    arm = make_arm(prompt, tmp_path, backend=backend, concurrency=1)
    subset = dataset.subset(ids).blind()
    predictions = arm.fit(subset).predict(subset, stage=Stage.OUTER, fold_id="outer-0")
    budgets = [(c["user"].split("Narrative:\n", 1)[1], c["max_tokens"]) for c in backend.calls]
    assert budgets.count((texts[0], 1000)) == 1 and budgets.count((texts[0], 2000)) == 1
    assert budgets.count((texts[1], 1000)) == 1 and budgets.count((texts[1], 2000)) == 1
    assert budgets.count((texts[2], 1000)) == 1 and budgets.count((texts[2], 2000)) == 0
    expected = 1.0 if dataset.truth[ids[0]] == "Malaria" else 0.8
    assert predictions.probs[0][SPACE.index(dataset.truth[ids[0]])] == pytest.approx(expected)
    assert np.allclose(predictions.probs[1], 1 / len(SPACE))  # broken: uniform, counted
    summary = arm.run_summary()
    assert (summary["retried"], summary["failed"]) == (2, 1)


def test_answers_are_cached_so_a_second_instance_asks_nothing(prompt, tmp_path, dataset):
    ids = dataset.labelled_ids[:8]
    subset = dataset.subset(ids).blind()
    backend = FakeBackend()
    first = make_arm(prompt, tmp_path, backend=backend)
    a = first.fit(subset).predict(subset, stage=Stage.OUTER, fold_id="outer-0")
    calls = len(backend.calls)
    second = make_arm(prompt, tmp_path, backend=backend)
    b = second.fit(subset).predict(subset, stage=Stage.OOF, fold_id="outer-0")
    assert len(backend.calls) == calls
    assert (a.probs == b.probs).all()
    assert second.run_summary()["cached"] == first.run_summary()["asked"]
    # A repeat pass asks again on purpose.
    third = make_arm(prompt, tmp_path, backend=backend, repeat=1)
    third.fit(subset).predict(subset, stage=Stage.OUTER, fold_id="outer-0")
    assert len(backend.calls) == 2 * calls


def test_the_backend_must_serve_the_pinned_model(prompt, tmp_path):
    arm = make_arm(prompt, tmp_path, backend=FakeBackend(served=["other-model"]))
    with pytest.raises(PipelineError, match="pinned to"):
        arm.check_backend()
    assert make_arm(prompt, tmp_path).check_backend() == [
        "mistralai/Ministral-3-14B-Instruct-2512-BF16"
    ]


def test_p5_runs_through_the_folds_and_asks_each_record_once(prompt, tmp_path, dataset, assignment):
    backend = FakeBackend()
    made = []

    def make():
        arm = make_arm(prompt, tmp_path, backend=backend)
        made.append(arm)
        return arm

    run = run_arm(make, dataset, assignment)
    for predictions in run.sets():
        validate(predictions, SPACE)
    assert len(made) == assignment.config.n_outer + 1  # nothing is refit for the out-of-fold sets
    labelled = set(dataset.labelled_ids)
    with_narrative = {r for r in labelled if dataset.subset([r]).narratives()[0]}
    # One request per narrated record, across every outer fold, out-of-fold set and the holdout.
    asked = {c["user"].split("Narrative:\n", 1)[1] for c in backend.calls}
    assert len(backend.calls) == len(with_narrative) and len(asked) == len(with_narrative)
    pooled = ANSWER_ALWAYS.apply(pool_outer(run.outer, SPACE))
    predicted = dict(zip(pooled.record_ids, pooled.top_cause(SPACE), strict=True))
    assert all(predicted[r] == dataset.truth[r] for r in with_narrative if r in predicted)
    total = sum((arm.stats for arm in made[1:]), made[0].stats)
    assert total.asked == sum(len(s.record_ids) for s in run.sets()) - total.no_narrative
    assert total.cached == total.asked - len(with_narrative)


def _cli_data(tmp_path):
    from va.cli import main

    records = rows()
    for record in records:
        if record["narrative"] and record["physician_cause"] in CAUSES:
            record["narrative"] = (
                f"record {record['sid']}: the family said the death was from "
                f"{record['physician_cause']}"
            )
    data = write_data_file(tmp_path / "data.csv", records)
    folds = tmp_path / "folds" / "folds_v1.csv"
    assert (
        main(
            ["folds", "build", "--data", str(data), "--label-space", SPACE.id, "--out", str(folds)]
        )
        == 0
    )
    return data, folds


def test_va_run_p5_stores_the_run_and_its_record(tmp_path, monkeypatch, capsys):
    import va.cli_llm as cli_llm
    from va.cli import main

    backend = FakeBackend()
    monkeypatch.setattr(cli_llm, "backend_from_env", lambda: backend)
    data, folds = _cli_data(tmp_path)
    capsys.readouterr()
    prompt = tmp_path / "p5_t.txt"
    prompt.write_text(
        "[system]\n{cause_list}\n{redaction_tokens}\n[user]\nNarrative:\n{narrative}\n",
        encoding="utf-8",
    )
    common = [
        "--data",
        str(data),
        "--label-space",
        SPACE.id,
        "--folds",
        str(folds),
        "--prompt",
        str(prompt),
        "--cache",
        str(tmp_path / "cache"),
    ]
    results = tmp_path / "results"
    assert main(["llm", "check"]) == 0
    # Without a server nothing is cached yet: a cache-only run refuses rather than answering.
    assert main(["run", "p5", *common, "--results", str(results), "--cache-only"]) == 1
    assert "cache-only" in capsys.readouterr().err
    assert main(["run", "p5", *common, "--results", str(results)]) == 0
    printed = capsys.readouterr().out
    assert "stored P5-ministral3-14b in" in printed and "prompt p5_t" in printed
    [record_path] = results.glob("P5-ministral3-14b/*/*/p5.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert (
        record["config"]["prompt"]["version"] == "p5_t"
        and record["config"]["inputs"] == "narrative only"
    )
    assert record["totals"]["failed"] == 0 and record["totals"]["fingerprints"] == ["vllm-fake"]
    assert record["prompt_text"]["user"] == "Narrative:\n{narrative}"
    assert len(record["fits"]) == 6  # 5 outer + holdout
    assert "narrative for record" not in record_path.read_text(encoding="utf-8")
    asked_once = record["totals"]["asked"] - record["totals"]["cached"]
    assert asked_once == len(backend.calls)

    # Development-fold scoring reads the out-of-fold sets; reportable scoring the outer ones.
    assert (
        main(
            [
                "score",
                "--data",
                str(data),
                "--label-space",
                SPACE.id,
                "--folds",
                str(folds),
                "--results",
                str(results),
                "--stage",
                "oof",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "DEVELOPMENT RECORDS" in printed and "oof outer-0" in printed and "oof mean" in printed
    assert (
        main(
            [
                "score",
                "--data",
                str(data),
                "--label-space",
                SPACE.id,
                "--folds",
                str(folds),
                "--results",
                str(results),
            ]
        )
        == 0
    )
    assert "P5-ministral3-14b [outer]" in capsys.readouterr().out

    # A second run asks nothing new — and a cache-only run needs no server at all.
    calls = len(backend.calls)
    assert main(["run", "p5", *common, "--results", str(results), "--overwrite"]) == 0

    def no_server():
        raise AssertionError("a cache-only run must not reach for the server")

    monkeypatch.setattr(cli_llm, "backend_from_env", no_server)
    assert (
        main(["run", "p5", *common, "--results", str(results), "--overwrite", "--cache-only"]) == 0
    )
    assert len(backend.calls) == calls
    capsys.readouterr()
    monkeypatch.setattr(cli_llm, "backend_from_env", lambda: backend)

    # The repeatability check asks again on purpose and writes its record beside the run.
    assert (
        main(["llm", "repeat", *common, "--results", str(results), "--n", "6", "--passes", "2"])
        == 0
    )
    printed = capsys.readouterr().out
    assert '"top_cause_same_min": 1.0' in printed
    assert (record_path.parent / "repeatability.json").exists()
    assert len(backend.calls) == calls + 2 * 6

    # The smoke test prints ids and top causes only.
    assert (
        main(
            [
                "llm",
                "smoke",
                "--data",
                str(data),
                "--label-space",
                SPACE.id,
                "--folds",
                str(folds),
                "--prompt",
                str(prompt),
                "--cache",
                str(tmp_path / "cache"),
                "--n",
                "3",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert printed.count("physician:") == 3 and "the family said" not in printed
    # Development records only: no confirmation-set (holdout) record is read.
    shown = {line.split(":", 1)[0] for line in printed.splitlines() if "physician:" in line}
    assert not shown & set(read_folds(folds).holdout_ids)


def test_va_run_p5_refuses_a_backend_that_serves_another_model(tmp_path, monkeypatch, capsys):
    import va.cli_llm as cli_llm
    from va.cli import main

    monkeypatch.setattr(cli_llm, "backend_from_env", lambda: FakeBackend(served=["other"]))
    data, folds = _cli_data(tmp_path)
    prompt = tmp_path / "p5_t.txt"
    prompt.write_text("[system]\n{cause_list}\n[user]\n{narrative}\n", encoding="utf-8")
    code = main(
        [
            "run",
            "p5",
            "--data",
            str(data),
            "--label-space",
            SPACE.id,
            "--folds",
            str(folds),
            "--prompt",
            str(prompt),
            "--cache",
            str(tmp_path / "cache"),
            "--results",
            str(tmp_path / "results"),
        ]
    )
    assert code == 1 and "pinned to" in capsys.readouterr().err
    assert main(["llm", "check"]) == 1


def test_thinking_on_is_its_own_configuration_and_only_for_a_model_with_the_switch(tmp_path):
    from va.llm import AnswerCache, Prompt
    from va.pipelines.p5_prompted import PromptedLLM

    prompt = Prompt(path="p", version="p5_vX", system="s", user_template="{narrative}")
    cache = AnswerCache(tmp_path / "cache")
    gemma = "google/gemma-4-26B-A4B-it"
    off = PromptedLLM(SPACE, backend=FakeBackend(), prompt=prompt, cache=cache, model=gemma)
    on = PromptedLLM(
        SPACE, backend=FakeBackend(), prompt=prompt, cache=cache, model=gemma, thinking=True
    )
    assert off.config()["request_extra"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert on.config()["request_extra"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert on.config_hash != off.config_hash and on.id == off.id
    assert (off.cache_mode, on.cache_mode) == ("", "thinking")
    with pytest.raises(PipelineError, match="no thinking switch"):
        PromptedLLM(
            SPACE,
            backend=FakeBackend(),
            prompt=prompt,
            cache=cache,
            model="google/medgemma-27b-text-it",
            thinking=True,
        )


def test_equal_budgets_mean_one_attempt_and_a_larger_retry_budget_means_two(tmp_path):
    from va.llm import AnswerCache, Decoding, Prompt
    from va.pipelines.p5_prompted import PromptedLLM

    prompt = Prompt(path="p", version="p5_vX", system="s", user_template="Narrative:\n{narrative}")
    text = "Narrative:\ncut me off"
    for decoding, attempts in (
        (Decoding(max_tokens=500, retry_max_tokens=500), 1),
        (Decoding(), 2),
    ):
        backend = FakeBackend(broken={"cut me off"})
        arm = PromptedLLM(
            SPACE,
            backend=backend,
            prompt=prompt,
            cache=AnswerCache(tmp_path / str(attempts)),
            decoding=decoding,
        )
        assert len(arm._ask(text)) == attempts
