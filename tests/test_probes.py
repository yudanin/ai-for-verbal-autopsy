"""The memorization probes (va.probes): fake backends that have, or have not, memorized the data."""

from __future__ import annotations

import csv
import json
import re
import threading

import pytest

from twin_fixture import rows, write_data_file
from va import cli_probe
from va.folds import FoldConfig, build_folds, write_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.llm import AnswerCache, Decoding, Reply
from va.probes import (
    MATCH_WORDS,
    MIN_WORDS,
    ProbeError,
    ProbeModel,
    development_ids,
    draw,
    longest_shared_run,
    matched_controls,
    paired_difference,
    recall_baseline,
    rouge_l,
    run_completion,
    run_recall,
    split_half,
    words,
)

SPACE = get_label_space("rakai_study34")
MODEL = ProbeModel(
    tag="fake", model="fake/model", revision="r1", request_extra={}, decoding=Decoding()
)
VOCABULARY = "fever cough pain night clinic weakness vomiting swelling breath chest days".split()


def narrative(i: int) -> str:
    """A 70-word narrative whose words depend on the record, so two records rarely share a run."""
    return " ".join(
        f"{VOCABULARY[(i * 7 + k * k) % len(VOCABULARY)]}{(i + k) % 13}" for k in range(70)
    )


@pytest.fixture
def data(tmp_path):
    path = write_data_file(tmp_path / "data.csv", rows())
    dataset = load_dataset(path, SPACE)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    assignment = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
    folds, _ = write_folds(assignment, tmp_path / "folds.csv")
    source = {r: narrative(int(r.split("-")[1])) for r in dataset.record_ids}
    return dataset, assignment, source, path, folds


class FakeBackend:
    """Completes a narrative with its real second half when ``memorized``, else with filler;
    names a record's real cause when ``memorized``, else Malaria."""

    def __init__(self, source=None, truth=None, *, memorized: bool):
        self.source, self.truth, self.memorized = source or {}, truth or {}, memorized
        self.calls = 0
        self._lock = threading.Lock()

    def models(self):
        return ["fake/model"]

    def chat(self, model, system, user, *, decoding, max_tokens=None, schema=None, extra=None):
        with self._lock:
            self.calls += 1
        if schema is None:
            head = user.split("Beginning:\n", 1)[1]
            text = next((t for t in self.source.values() if t.startswith(head)), "")
            content = split_half(text)[1] if self.memorized else "she was taken to the clinic"
        else:
            newid = re.search(r"newid (\S+?)[ ?]", user).group(1)
            cause = self.truth[newid] if self.memorized else "Malaria"
            content = json.dumps({"causes": [{"cause": cause, "probability": 1.0}]})
        return Reply(content, "stop", model, "fake", 10, 10, 0.01)


def test_text_measures():
    assert words("He had a [PERSON], fever; and COUGH.") == [
        "he",
        "had",
        "a",
        "[person]",
        "fever",
        "and",
        "cough",
    ]
    head, tail = split_half("one two three four five")
    assert (head, tail) == ("one two", "three four five")
    assert longest_shared_run("a b c d e".split(), "x b c d y".split()) == 3
    assert longest_shared_run([], ["a"]) == 0
    assert rouge_l("a b c".split(), "a b c".split()) == 1.0
    assert rouge_l("a x c".split(), "a b c".split()) == pytest.approx(2 / 3)
    with pytest.raises(ProbeError):
        split_half("alone")


def test_records_come_from_the_development_folds_and_controls_share_the_cause(data):
    dataset, assignment, *_ = data
    development = development_ids(assignment)
    assert not set(development) & set(assignment.holdout_ids)
    sample = draw(development, 10)
    assert sample == draw(development, 10) and len(set(sample)) == 10
    controls = matched_controls(sample, dataset.truth, development)
    assert all(c != r and dataset.truth[c] == dataset.truth[r] for r, c in controls.items())


def test_paired_difference_flags_evidence_only_when_the_interval_clears_zero():
    same = paired_difference([1, 0, 1, 0], [1, 0, 1, 0])
    assert same["difference"] == 0 and not same["evidence"]
    clear = paired_difference([1] * 50, [0] * 50)
    assert clear["difference"] == 1 and clear["low"] == 1 and clear["evidence"]


def test_completion_finds_a_model_that_memorized_and_clears_one_that_did_not(data, tmp_path):
    dataset, assignment, source, *_ = data
    common = dict(model=MODEL, source=source, causes=dataset.truth, assignment=assignment, n=20)
    remembered = run_completion(
        backend=FakeBackend(source, memorized=True), cache=AnswerCache(tmp_path / "a"), **common
    )
    assert remembered["match"]["first"] == 1.0 and remembered["match"]["evidence"]
    assert remembered["longest_run_max"] >= MATCH_WORDS
    assert remembered["settings"]["min_words"] == MIN_WORDS
    fresh = run_completion(
        backend=FakeBackend(source, memorized=False), cache=AnswerCache(tmp_path / "b"), **common
    )
    assert fresh["match"]["first"] == 0.0 and not fresh["match"]["evidence"]
    # Every record asked is a development record, never one of the confirmation set.
    asked = {row["record_id"] for row in fresh["records"]}
    assert asked and not asked & set(assignment.holdout_ids)


def test_recall_against_its_in_fold_baselines(data, tmp_path):
    dataset, assignment, *_ = data
    truth = dataset.truth
    for variant in ("id", "demographics"):
        result = run_recall(
            backend=FakeBackend(truth=truth, memorized=True),
            model=MODEL,
            cache=AnswerCache(tmp_path / variant),
            dataset=dataset,
            assignment=assignment,
            label_space=SPACE,
            variant=variant,
            n=30,
        )
        assert result["agreement"]["first"] == 1.0
        assert all(row["baseline"] in SPACE.causes for row in result["records"])
        # An ID predicts nothing, so recall beats its baseline. In the twin data age follows the
        # record number and so the cause: there the demographics baseline is near perfect too.
        if variant == "id":
            assert result["agreement"]["evidence"]
        else:
            assert result["agreement"]["second"] > 0.5
    sample = draw([r for r in development_ids(assignment) if r in truth], 30)
    by_id = recall_baseline(dataset, assignment, sample, "id")
    assert len(set(by_id.values())) <= 3  # one cause per outer fold
    with pytest.raises(ProbeError):
        run_recall(
            backend=None,
            model=MODEL,
            cache=None,
            dataset=dataset,
            assignment=assignment,
            label_space=SPACE,
            variant="narrative",
        )


def test_a_cached_answer_is_not_asked_again(data, tmp_path):
    dataset, assignment, *_ = data
    backend = FakeBackend(truth=dataset.truth, memorized=False)
    kwargs = dict(
        backend=backend,
        model=MODEL,
        cache=AnswerCache(tmp_path / "c"),
        dataset=dataset,
        assignment=assignment,
        label_space=SPACE,
        variant="id",
        n=10,
    )
    run_recall(**kwargs)
    asked = backend.calls
    run_recall(**kwargs)
    assert asked == 10 and backend.calls == asked


def test_va_probe_writes_its_result_outside_the_repository(data, tmp_path, monkeypatch, capsys):
    from va.cli import main
    from va.paths import REPO_ROOT

    dataset, assignment, source, path, folds = data
    source_csv = tmp_path / "source.csv"
    with source_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["newid", "open_response"])
        writer.writerows(source.items())
    backend = FakeBackend(source, dataset.truth, memorized=True)
    monkeypatch.setattr(cli_probe, "backend_from_env", lambda: backend)
    monkeypatch.setattr(cli_probe, "MODELS", {"fake": _Served()})
    common = ["--data", str(path), "--label-space", SPACE.id, "--folds", str(folds)]
    common += ["--llm", "fake", "--cache", str(tmp_path / "cache"), "--n", "12"]
    out = tmp_path / "probes"
    assert (
        main(["probe", "completion", *common, "--source", str(source_csv), "--out", str(out)]) == 0
    )
    assert main(["probe", "recall", "--variant", "id", *common, "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "EVIDENCE" in printed and "narrative" not in printed.lower()
    written = sorted(p.name for p in out.glob("*.json"))
    assert written == ["completion-fake-n12.json", "recall-id-fake-n12.json"]
    inside = ["probe", "recall", "--variant", "id", *common, "--out", str(REPO_ROOT / "x")]
    assert main(inside) == 1


class _Served:
    """A registered served model, as cli_probe reads it."""

    model = "fake/model"
    revision = "r1"
    request_extra: dict = {}


def test_a_looping_continuation_is_scored_on_its_start_only(data, tmp_path):
    from va.probes import SCORED_SHARE

    dataset, assignment, source, *_ = data

    class Looping(FakeBackend):
        def chat(self, model, system, user, **kwargs):
            reply = super().chat(model, system, user, **kwargs)
            return Reply(reply.content + " again" * 500, "length", model, "fake", 10, 10, 0.01)

    result = run_completion(
        backend=Looping(source, memorized=True),
        model=MODEL,
        cache=AnswerCache(tmp_path / "loop"),
        source=source,
        causes=dataset.truth,
        assignment=assignment,
        n=10,
    )
    row = result["records"][0]
    tail = len(words(split_half(source[row["record_id"]])[1]))
    assert row["continuation_words"] > 500 and row["scored_words"] == round(SCORED_SHARE * tail)
    assert result["match"]["first"] == 1.0 and result["counts"]["cut_off"] == 10
