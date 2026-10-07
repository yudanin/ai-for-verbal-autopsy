"""P4.2 and P6.3 through the real worker, on the CPU, with the stand-in trainer.

The worker runs as it would on the pod: its own process, its HTTP API behind a token, one
subprocess per job. Only the trainer differs (``fake``), so these tests cover the client, the
cache, the job keys, the search, the out-of-fold assembly, the contract change for P6.3, the
bootstrap and the CLI — everything except Gemma 4 itself, which the smoke test covers on the pod.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from twin_fixture import CAUSES, HEADER, QUESTIONS, rows, write_data_file
from va.cv import RunError, oof_sets, pool_outer, run_arm
from va.finetune import (
    IMAGE,
    SEARCH_GRID,
    FinetuneError,
    FitCache,
    FitRunner,
    HttpTrainer,
    TrainSettings,
    bootstrap_command,
    build_spec,
    pod_settings,
)
from va.finetune_worker import BOOTSTRAP, TOKEN_ENV, check_spec, spec_key
from va.folds import FoldConfig, build_folds, write_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.pipelines.base import NARRATIVE, Capabilities
from va.pipelines.p4_2_lora import (
    LoraFusion,
    LoraNarrative,
    LoraStructured,
    fusion_texts,
    narrative_texts,
    structured_texts,
)
from va.policy import ANSWER_ALWAYS
from va.score import pick_comparators
from va.store import load_arm_run, save_arm_run
from va.verbalize import FULL, POSITIVES_ONLY, Verbaliser

SPACE = get_label_space("rakai_study34")
TOKEN = "test-token-0123456789abcdef"
TEXTS = {q: f"Was there sign {q}?" for q in QUESTIONS}
WORKER = Path(__file__).resolve().parent.parent / "src" / "va" / "finetune_worker.py"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_up(url: str, *, stage: str | None = None, timeout: float = 30.0) -> dict:
    trainer = HttpTrainer(url, TOKEN, attempts=1, timeout=5)
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            health = trainer.health()
            if stage is None or health.get("stage") == stage:
                return health
        except FinetuneError:
            pass
        time.sleep(0.1)
    raise AssertionError(f"{url} did not come up")


@pytest.fixture
def worker(tmp_path):
    port = _free_port()
    env = dict(os.environ, **{TOKEN_ENV: TOKEN})
    command = [sys.executable, str(WORKER), "serve", "--root", str(tmp_path / "pod")]
    command += ["--port", str(port), "--slots", "2", "--host", "127.0.0.1"]
    process = subprocess.Popen(command, env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        _wait_up(url, stage="worker")
        yield url
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture
def dataset(tmp_path):
    records = rows()
    for record in records:
        if record["narrative"] and record["physician_cause"] in CAUSES:
            record["narrative"] = f"the family said the death was from {record['physician_cause']}"
    return load_dataset(write_data_file(tmp_path / "data.csv", records), SPACE)


@pytest.fixture
def assignment(dataset):
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    return build_folds(ids, [dataset.truth[r] for r in ids], config=config)


def _runner(url, tmp_path, **kwargs):
    trainer = HttpTrainer(url, TOKEN) if url else None
    return FitRunner(trainer, FitCache(tmp_path / "cache"), poll_seconds=0.05, **kwargs)


def _maker(cls, runner, texts, made):
    def make():
        arm = cls(SPACE, runner=runner, texts=texts, settings=TrainSettings(64), trainer="fake")
        made.append(arm)
        return arm

    return make


# -- keys and refusals ---------------------------------------------------------------------------


def test_a_job_never_trains_on_a_record_it_predicts():
    texts = narrative_texts.__globals__["TextSet"]("p4.2-narrative-v1", {"a": "x", "b": "y"})
    config = TrainSettings(64).job_config(SEARCH_GRID[0], epochs=1)
    spec = build_spec(
        texts=texts,
        causes=SPACE.causes,
        train={"a": "Malaria"},
        score=["b"],
        config=config,
        mode="fixed",
        trainer="fake",
    )
    assert spec_key(spec) == spec_key(json.loads(json.dumps(spec)))
    with pytest.raises(ValueError, match="predicts a record it trains on"):
        check_spec({**spec, "score": ["a"]})
    search = {**spec, "mode": "search", "val": [["a", 0]], "score": []}
    with pytest.raises(ValueError, match="validates on a record it trains on"):
        check_spec(search)
    with pytest.raises(ValueError, match="outside the"):
        check_spec({**spec, "train": [["a", 99]]})


def test_untrained_arms_always_make_an_out_of_fold_set():
    with pytest.raises(ValueError, match="makes one"):
        Capabilities(
            trains=False, is_conventional=False, consumes=frozenset({NARRATIVE}), makes_oof=False
        )


def test_the_worker_refuses_a_request_without_the_token(worker):
    with pytest.raises(FinetuneError, match="401"):
        HttpTrainer(worker, "wrong-token-0123456789", attempts=1).health()


# -- P4.2 ----------------------------------------------------------------------------------------


def test_p4_2_searches_refits_and_builds_its_out_of_fold_set_on_the_pod(
    worker, tmp_path, dataset, assignment
):
    texts = narrative_texts(dataset, dataset.labelled_ids)
    runner = _runner(worker, tmp_path)
    made: list = []
    run = run_arm(_maker(LoraNarrative, runner, texts, made), dataset, assignment)
    n_outer, n_inner = assignment.config.n_outer, assignment.config.n_inner
    assert [arm.fold_id for arm in made] == [f"outer-{k}" for k in range(n_outer)] + [
        "holdout-model"
    ]
    # Per outer fold: 4 searches, n_inner out-of-fold fits, 1 final fit; the holdout model: 4 + 1.
    assert runner.stats.jobs == n_outer * (4 + n_inner + 1) + 5
    assert len(run.oof) == n_outer and run.holdout is not None
    summary = made[0].selection_summary()
    assert summary["chosen"]["family"] == "lora" and summary["chosen"]["epochs"] >= 1
    assert set(summary["scores"]) == {c.name for c in SEARCH_GRID}

    # The stand-in reads the cause off the narrative; records without one get the prior.
    pooled = ANSWER_ALWAYS.apply(pool_outer(run.outer, SPACE))
    top = dict(zip(pooled.record_ids, pooled.top_cause(SPACE), strict=True))
    narrated = [r for r in pooled.record_ids if r in texts]
    assert narrated and all(top[r] == dataset.truth[r] for r in narrated)
    for k, outer in enumerate(run.outer):
        train = assignment.outer_train(k)
        counts = [sum(dataset.truth[r] == c for r in train) / len(train) for c in SPACE.causes]
        for i, r in enumerate(outer.record_ids):
            if r not in texts:
                assert np.allclose(outer.probs[i], counts)

    # A second run reads every fit from the cache, with no pod at all.
    again = run_arm(
        _maker(LoraNarrative, _runner(None, tmp_path, cache_only=True), texts, []),
        dataset,
        assignment,
    )
    assert np.array_equal(again.holdout.probs, run.holdout.probs)
    for a, b in zip(again.oof, run.oof, strict=True):
        assert np.array_equal(a.probs, b.probs)


def test_cache_only_names_the_missing_fit(tmp_path, dataset, assignment):
    texts = narrative_texts(dataset, dataset.labelled_ids)
    runner = _runner(None, tmp_path, cache_only=True)
    with pytest.raises(FinetuneError, match="not in the cache"):
        run_arm(_maker(LoraNarrative, runner, texts, []), dataset, assignment)


def test_a_failed_fit_is_reported_with_its_error(worker, tmp_path, dataset):
    texts = narrative_texts(dataset, dataset.labelled_ids)
    runner = _runner(worker, tmp_path)
    runner.register(texts)
    ids = sorted(texts.texts)
    spec = build_spec(
        texts=texts,
        causes=SPACE.causes,
        train={ids[0]: dataset.truth[ids[0]]},
        score=["no-such-record"],  # passes the harness's checks; the pod finds no text for it
        config=TrainSettings(64).job_config(SEARCH_GRID[0], epochs=1),
        mode="fixed",
        trainer="fake",
    )
    with pytest.raises(FinetuneError, match="failed on the pod.*not in its text set"):
        runner.run([spec], ["broken"])


# -- P6.3 ----------------------------------------------------------------------------------------


def test_p6_3_reads_the_v3_text_and_makes_no_out_of_fold_set(worker, tmp_path, dataset, assignment):
    verbaliser = Verbaliser(FULL, tuple(dataset.questions), TEXTS)
    texts = fusion_texts(dataset, dataset.labelled_ids, verbaliser)
    assert len(texts.texts) == len(dataset.labelled_ids)  # every record has a questionnaire
    some = next(iter(texts.texts.values()))
    assert some.startswith("DEMOGRAPHICS:") and "NARRATIVE:" in some
    with pytest.raises(Exception, match="V3"):
        fusion_texts(
            dataset, dataset.labelled_ids, Verbaliser(POSITIVES_ONLY, verbaliser.questions, TEXTS)
        )

    runner = _runner(worker, tmp_path)
    run = run_arm(_maker(LoraFusion, runner, texts, []), dataset, assignment)
    n_outer = assignment.config.n_outer
    assert run.oof == ()
    assert runner.stats.jobs == n_outer * (4 + 1) + 5  # no out-of-fold fits at all

    directory = save_arm_run(run, tmp_path / "results")
    index = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    assert index["n_oof"] == 0 and not list(directory.glob("oof-*.npz"))
    back = load_arm_run(directory, SPACE)
    assert back.oof == () and len(back.outer) == n_outer
    with pytest.raises(RunError, match="p6-3-no-oof"):
        oof_sets(back)
    with pytest.raises(RunError, match="p6-3-no-oof"):
        pick_comparators({"P6.3": back}, dataset.truth, SPACE)


# -- P3.3 ----------------------------------------------------------------------------------------


def test_p3_3_reads_the_v3_questionnaire_without_the_narrative_and_makes_no_oof(
    worker, tmp_path, dataset, assignment
):
    verbaliser = Verbaliser(FULL, tuple(dataset.questions), TEXTS)
    texts = structured_texts(dataset, dataset.labelled_ids, verbaliser)
    assert len(texts.texts) == len(dataset.labelled_ids)
    assert all(
        t.startswith("DEMOGRAPHICS:") and "NARRATIVE" not in t and "narrative" not in t.lower()
        for t in texts.texts.values()
    )
    with pytest.raises(Exception, match="V3"):
        structured_texts(
            dataset, dataset.labelled_ids, Verbaliser(POSITIVES_ONLY, verbaliser.questions, TEXTS)
        )
    runner = _runner(worker, tmp_path)
    made: list = []
    run = run_arm(_maker(LoraStructured, runner, texts, made), dataset, assignment)
    assert made[0].id == "P3.3" and run.oof == ()
    assert runner.stats.jobs == assignment.config.n_outer * (4 + 1) + 5
    assert made[0].config()["template"].startswith("p3.3-v3-v1+")


def test_a_running_job_can_be_cancelled_without_touching_the_pod(worker, tmp_path, dataset):
    texts = narrative_texts(dataset, dataset.labelled_ids)
    trainer = HttpTrainer(worker, TOKEN)
    trainer.ensure_texts(texts)
    ids = sorted(texts.texts)
    config = {**TrainSettings(64).job_config(SEARCH_GRID[0], epochs=1), "fake_seconds": 60}
    spec = build_spec(
        texts=texts,
        causes=SPACE.causes,
        train={r: dataset.truth[r] for r in ids[:5]},
        score=ids[5:7],
        config=config,
        mode="fixed",
        trainer="fake",
    )
    key = trainer.submit(spec)
    deadline = time.time() + 20
    while trainer.state(key).get("state") != "running" and time.time() < deadline:
        time.sleep(0.1)
    assert trainer.state(key)["state"] == "running"
    started = time.time()
    reply = trainer.cancel(key)
    assert reply["state"] == "failed" and reply["cancelled"] is True
    assert time.time() - started < 15  # the training process ended, not the 60-second job
    deadline = time.time() + 10
    while trainer.health()["running"] and time.time() < deadline:
        time.sleep(0.1)
    assert trainer.health()["running"] == {}  # the slot is free; the worker keeps serving
    assert trainer.state(key)["state"] == "failed"  # and it is never requeued
    with pytest.raises(FinetuneError, match="not on the pod"):
        trainer.cancel("0" * 32)


# -- the bootstrap and the pod settings ------------------------------------------------------------


def test_the_bootstrap_takes_the_worker_upload_then_serves(tmp_path):
    port = _free_port()
    env = dict(
        os.environ,
        **{TOKEN_ENV: TOKEN, "VA_TRAIN_ROOT": str(tmp_path / "pod"), "VA_TRAIN_PORT": str(port)},
    )
    command = bootstrap_command()
    process = subprocess.Popen(["bash", "-c", command[len("bash -c ") :].strip("'")], env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        assert _wait_up(url)["stage"] == "bootstrap"
        health = HttpTrainer(url, TOKEN).ensure_worker(WORKER)
        assert health["stage"] == "worker"
        assert (tmp_path / "pod" / "finetune_worker.py").read_bytes() == WORKER.read_bytes()
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_the_json_start_command_is_three_words_that_start_the_bootstrap(tmp_path):
    from va.finetune import bootstrap_cmd_json

    cmd = json.loads(bootstrap_cmd_json())["cmd"]
    assert cmd[:2] == ["bash", "-c"] and len(cmd) == 3
    port = _free_port()
    env = dict(
        os.environ,
        **{TOKEN_ENV: TOKEN, "VA_TRAIN_ROOT": str(tmp_path / "pod"), "VA_TRAIN_PORT": str(port)},
    )
    process = subprocess.Popen(cmd, env=env)
    try:
        assert _wait_up(f"http://127.0.0.1:{port}")["stage"] == "bootstrap"
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_pod_settings_name_the_pinned_image_and_print_no_secret(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    text = "\n".join(pod_settings(4))
    assert IMAGE in text and "4 × H100" in text and TOKEN not in text
    encoded = text.split('b64decode(\\"')[1].split('\\"')[0]
    assert base64.b64decode(encoded).decode("utf-8") == BOOTSTRAP


# -- the CLI -------------------------------------------------------------------------------------


def _cli_data(tmp_path):
    records = rows()
    for record in records:
        if record["narrative"] and record["physician_cause"] in CAUSES:
            record["narrative"] = f"the family said the death was from {record['physician_cause']}"
    data = write_data_file(tmp_path / "data.csv", records)
    dataset = load_dataset(data, SPACE)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    folds, _ = write_folds(
        build_folds(ids, [dataset.truth[r] for r in ids], config=config), tmp_path / "folds.csv"
    )
    codebook = tmp_path / "codebook.csv"
    with codebook.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["variable", "question", "module"])
        for column in HEADER:
            writer.writerow([column, TEXTS.get(column, ""), "adult"])
    return data, folds, codebook


def test_va_run_p4_2_and_p6_3_store_their_runs_and_records(worker, tmp_path, monkeypatch, capsys):
    from va.cli import main

    monkeypatch.setenv("VA_TRAIN_URL", worker)
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    data, folds, codebook = _cli_data(tmp_path)
    common = ["--data", str(data), "--label-space", SPACE.id, "--folds", str(folds)]
    common += ["--codebook", str(codebook), "--cache", str(tmp_path / "cache")]
    common += ["--trainer", "fake", "--poll", "0.05"]
    results = tmp_path / "results"
    for arm in ("p4.2", "p6.3", "p3.3"):
        assert main(["run", arm, *common, "--results", str(results)]) == 0
    printed = capsys.readouterr().out
    assert "stored P4.2 in" in printed and "stored P6.3 in" in printed
    assert "stored P3.3 in" in printed
    [record_path] = results.glob("P4.2/*/*/finetune.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["config"]["head"].startswith("a linear classification layer")
    assert len(record["fits"]) == 4 and record["totals"]["jobs"] > 0
    assert "the family said" not in record_path.read_text(encoding="utf-8")
    log = json.loads((record_path.parent / "selection.json").read_text(encoding="utf-8"))
    assert log["fits"][0]["chosen"]["family"] == "lora"
    # The searches queued up front were the fits' own: no job ran twice on the pod.
    n_outer = 3
    expected = n_outer * (4 + 2 + 1) + 5 + 2 * (n_outer * (4 + 1) + 5)  # P4.2, P6.3, P3.3
    assert HttpTrainer(worker, TOKEN).health()["jobs"] == {"done": expected}
    [p63] = results.glob("P6.3/*/*/run.json")
    assert json.loads(p63.read_text(encoding="utf-8"))["n_oof"] == 0
    [p33] = results.glob("P3.3/*/*/run.json")
    assert json.loads(p33.read_text(encoding="utf-8"))["n_oof"] == 0

    # The scores read both runs; P6.3 says it has no out-of-fold set.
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
    assert "P6.3: no out-of-fold set" in capsys.readouterr().out

    # The site summary reads the fine-tuned runs too.
    from va.folds import read_folds
    from va.report import summarize_store

    summary = summarize_store(results, load_dataset(data, SPACE), read_folds(folds), data_path=data)
    runs = {run["model_id"]: run for run in summary["runs"]}
    assert runs["P6.3"]["finetune"]["head"].startswith("a linear classification layer")
    assert runs["P4.2"]["finetune"]["fits"][0]["chosen"]["family"] == "lora"


def test_va_finetune_smoke_reports_speed_adapters_and_the_gate(
    worker, tmp_path, monkeypatch, capsys
):
    from va.cli import main

    monkeypatch.setenv("VA_TRAIN_URL", worker)
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    data, folds, codebook = _cli_data(tmp_path)
    common = ["--data", str(data), "--label-space", SPACE.id, "--folds", str(folds)]
    common += ["--codebook", str(codebook), "--cache", str(tmp_path / "cache")]
    common += ["--trainer", "fake", "--poll", "0.05"]
    for arm in ("p4.2", "p6.3"):
        assert main(["finetune", "smoke", "--arm", arm, *common]) == 0
    out = capsys.readouterr().out
    assert "adapters on the expert layers" in out and "timing gate (proposed" in out


def test_a_running_job_is_never_started_twice_even_if_its_file_reads_queued(tmp_path):
    from va.finetune_worker import QUEUED, RUNNING, Worker, _write_json

    worker = Worker(tmp_path / "pod", slots=2)
    for key in ("a" * 32, "b" * 32):
        (worker.jobs / key).mkdir()
        _write_json(worker.jobs / key / "state.json", {"state": QUEUED, "at": 1.0})
    worker.running[0] = "a" * 32  # running, but its file reads stale: queued
    assert worker.state("a" * 32)["state"] == RUNNING
    assert worker.next_job() == "b" * 32
    worker.running[1] = "b" * 32
    assert worker.next_job() is None
