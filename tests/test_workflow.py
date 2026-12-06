"""Workflow integration, failure handling, and the agent's data boundary."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace

import pytest

from twin_fixture import write_data_file
from va.cli import main as va_main
from va.paths import REPO_ROOT
from va.workflow import Step, Workflow, execute, main, plan, run, status, summary
from va.workflow_agent import Agent, turn


@pytest.fixture
def workflow(tmp_path):
    return Workflow(
        data=write_data_file(tmp_path / "data with spaces.csv"),
        label_space="rakai_study34",
        output=tmp_path / "workflows",
    )


def _args(workflow):
    return [
        "--data",
        str(workflow.data),
        "--label-space",
        workflow.label_space,
        "--out",
        str(workflow.output),
    ]


def _local_executor(step, log, timeout):
    """Real CLI for folds/scoring; small null stand-in for an expensive P3 fit."""
    from va.cv import run_arm
    from va.folds import read_folds
    from va.ingest import load_dataset
    from va.labels import get_label_space
    from va.pipelines.null import NullUniform
    from va.store import save_arm_run

    if step.name == "p3":
        args = list(step.arguments)
        space = get_label_space(args[args.index("--label-space") + 1])
        dataset = load_dataset(args[args.index("--data") + 1], space)
        assignment = read_folds(args[args.index("--folds") + 1])
        save_arm_run(
            run_arm(lambda: NullUniform(space), dataset, assignment),
            args[args.index("--results") + 1],
        )
        return 0
    return va_main(step.arguments)


def test_plan_is_read_only_and_is_available_through_va(workflow, capsys):
    assert va_main(["workflow", "plan", *_args(workflow)]) == 0
    assert not workflow.output.exists()
    output = capsys.readouterr().out
    assert "Evaluation workflow" in output
    lines = [json.loads(line) for line in output.splitlines()[1:]]
    assert [line["stage"] for line in lines] == ["folds", "p3", "score"]
    assert str(workflow.data) in lines[1]["argv"]


def test_real_folds_predictions_and_scoring_produce_success_manifest(workflow):
    directory = run(workflow, executor=_local_executor, progress=lambda _: None)
    result = status(directory)
    assert result["status"] == "succeeded"
    assert [s["status"] for s in result["steps"]] == ["succeeded"] * 3
    assert len(result["inputs"]["data"]["sha256"]) == 64
    assert len(result["generated_folds"]["sha256"]) == 64
    assert list((directory / "results").rglob("holdout.npz"))
    assert main(["status", str(directory)]) == 0
    if os.name == "posix":
        assert directory.stat().st_mode & 0o077 == 0
        assert (directory / "manifest.json").stat().st_mode & 0o077 == 0


def test_supplied_folds_are_validated_hashed_and_not_rebuilt(workflow):
    from va.cli import main as cli

    folds = workflow.output.parent / "folds_v1.csv"
    assert (
        cli(
            [
                "folds",
                "build",
                "--data",
                str(workflow.data),
                "--label-space",
                workflow.label_space,
                "--out",
                str(folds),
            ]
        )
        == 0
    )
    configured = replace(workflow, folds=folds)
    directory = run(configured, executor=_local_executor, progress=lambda _: None)
    result = status(directory)
    assert [s["name"] for s in result["steps"]] == ["p3", "score"]
    assert "folds_metadata" in result["inputs"]
    assert not (directory / "folds").exists()


def test_failure_skips_every_following_stage_and_retains_exit_code(workflow):
    calls = []

    def fail(step, log, timeout):
        calls.append(step.name)
        return 7

    directory = run(workflow, executor=fail, progress=lambda _: None)
    result = status(directory)
    assert calls == ["folds"]
    assert result["status"] == "failed"
    assert [s["status"] for s in result["steps"]] == ["failed", "skipped", "skipped"]
    assert result["steps"][0]["returncode"] == 7


def test_missing_fold_outputs_cannot_be_reported_as_success(workflow):
    directory = run(workflow, executor=lambda *args: 0, progress=lambda _: None)
    result = status(directory)
    assert result["status"] == "failed"
    assert result["steps"][0]["error_type"] == "MissingFoldOutput"


def test_cancellation_is_persisted_and_exception_text_is_not(workflow):
    def cancel(*args):
        raise KeyboardInterrupt

    directory = run(workflow, executor=cancel, progress=lambda _: None)
    assert status(directory)["status"] == "cancelled"

    def fail(*args):
        raise ValueError("SECRET patient identifier")

    directory = run(workflow, executor=fail, progress=lambda _: None)
    assert "SECRET" not in (directory / "manifest.json").read_text()
    assert status(directory)["steps"][0]["error_type"] == "ValueError"


def test_each_invocation_uses_a_fresh_directory(workflow):
    first = run(workflow, executor=lambda *a: 1, progress=lambda _: None)
    second = run(workflow, executor=lambda *a: 1, progress=lambda _: None)
    assert first != second
    assert (first / "manifest.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"output": REPO_ROOT / "workflow-output"},
        {"jobs": 0},
        {"arms": ("p3", "p3")},
        {"arms": ("p5",)},
        {"timeout": -1},
        {"timeout": float("nan")},
    ],
)
def test_invalid_config_is_rejected_before_creating_output(workflow, change):
    configured = replace(workflow, **change)
    with pytest.raises(ValueError):
        run(configured)
    assert not workflow.output.exists()


def test_input_validation_failure_does_not_start_a_run(workflow):
    workflow.data.write_text("invalid\n")
    with pytest.raises(ValueError):
        run(workflow)
    assert not workflow.output.exists()


def test_all_arms_use_only_supported_flags(workflow):
    configured = replace(workflow, arms=("p1", "p2", "p3", "p4.1"), score=False)
    steps = plan(configured, workflow.output)
    assert [s.name for s in steps] == ["folds", "p1", "p2", "p3", "p4.1"]
    assert "--work" in steps[1].arguments
    assert "--jobs" not in steps[1].arguments
    assert "--cache" in steps[4].arguments


def test_execute_uses_argv_and_private_logs(workflow, monkeypatch, tmp_path):
    seen = {}

    class Process:
        def __init__(self, argv, **kwargs):
            seen.update(argv=argv, **kwargs)

        def wait(self, timeout=None):
            return 3

    monkeypatch.setattr("va.workflow.subprocess.Popen", Process)
    log = tmp_path / "stage.log"
    assert execute(Step("check", ("selfcheck",)), log, 1) == 3
    assert seen["argv"] == [sys.executable, "-m", "va.cli", "selfcheck"]
    assert "shell" not in seen
    if os.name == "posix":
        assert log.stat().st_mode & 0o077 == 0


def test_real_subprocess_executes_existing_selfcheck(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(REPO_ROOT / "src"))
    log = tmp_path / "check.log"
    assert execute(Step("selfcheck", ("selfcheck",)), log, 30) == 0
    assert log.read_text()


def test_real_stage_timeout_stops_subprocess(tmp_path, monkeypatch):
    import subprocess

    import va.workflow as module

    original = subprocess.Popen
    process_seen = []

    def sleeper(argv, **kwargs):
        process = original([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        process_seen.append(process)
        return process

    monkeypatch.setattr(module.subprocess, "Popen", sleeper)
    assert execute(Step("test", ("selfcheck",)), tmp_path / "timeout.log", 0.05) == 124
    assert process_seen[0].poll() is not None


def test_agent_tools_do_not_expose_paths_rows_logs_or_accept_commands(workflow, monkeypatch):
    agent = Agent(workflow)
    assert agent.call("run_pipeline", {"command": "rm -rf anything"}).get("error")
    assert agent.call("read_file", {}).get("error")
    assert agent.call("get_run_status", {}) == {"status": "not_started"}
    assert str(workflow.data) not in json.dumps(agent.call("plan_pipeline", {}))
    directory = run(workflow, executor=lambda *a: 9, progress=lambda _: None)
    monkeypatch.setattr("va.workflow_agent.run", lambda _: directory)
    outcome = agent.call("run_pipeline", {})
    assert outcome["status"] == "failed"
    assert str(workflow.data) not in json.dumps(outcome)
    assert "inputs" not in outcome
    assert "arguments" not in outcome["steps"][0]
    assert agent.call("run_pipeline", {}).get("error")
    assert summary(status(directory)) == outcome


def test_agent_tool_round_trip_and_loop_limit(workflow):
    agent = Agent(workflow)
    sent = []
    replies = iter(
        [
            {
                "content": [{"type": "tool_use", "name": "plan_pipeline", "input": {}, "id": "t1"}],
                "stop_reason": "tool_use",
            },
            {
                "content": [{"type": "text", "text": "Three stages are configured."}],
                "stop_reason": "end_turn",
            },
        ]
    )

    def send(payload):
        sent.append(payload)
        return next(replies)

    messages = [{"role": "user", "content": "Show the stages"}]
    output = []
    turn(messages, agent, model="test-model", send=send, emit=output.append)
    assert output == ["Three stages are configured."]
    assert len(sent) == 2
    result = messages[2]["content"][0]
    assert result["type"] == "tool_result"
    assert json.loads(result["content"])["stages"] == ["folds", "p3", "score"]
    assert str(workflow.data) not in json.dumps(sent)
    with pytest.raises(RuntimeError, match="step limit"):
        turn(
            [],
            agent,
            model="test",
            send=lambda _: {
                "content": [{"type": "tool_use", "name": "plan_pipeline", "input": {}, "id": "t"}]
            },
            max_steps=2,
        )


def test_truncated_agent_response_cannot_run_tools(workflow):
    agent = Agent(workflow)
    with pytest.raises(RuntimeError, match="truncated"):
        turn(
            [],
            agent,
            model="test",
            send=lambda _: {
                "stop_reason": "max_tokens",
                "content": [{"type": "tool_use", "name": "run_pipeline", "input": {}, "id": "t"}],
            },
        )
    assert not agent.run_requested


def test_chat_requires_explicit_hosted_opt_in(workflow, capsys):
    assert main(["chat", *_args(workflow)]) == 2
    assert "--allow-hosted-agent" in capsys.readouterr().err


def test_real_p3_fit_predict_explain_and_score_on_synthetic_records(workflow, monkeypatch):
    """Exercise the actual fitted classifier, feature encoding, CV and aggregate explanations.

    Only this test narrows the candidate search to one real sklearn estimator for speed.
    Production candidate settings and fold policy are untouched.
    """
    pytest.importorskip("sklearn")
    import va.pipelines.p3_structured as p3
    from va.classifiers import Candidate

    monkeypatch.setattr(
        p3,
        "draw_candidates",
        lambda **kwargs: (Candidate("random_forest", 0, (("n_estimators", 5),)),),
    )

    def local(step, log, timeout):
        return va_main(step.arguments)

    directory = run(workflow, executor=local, progress=lambda _: None)
    result = status(directory)
    assert result["status"] == "succeeded"
    assert list((directory / "results" / "P3").rglob("holdout.npz"))
    assert list((directory / "results" / "P3").rglob("importance.json"))
    assert list((directory / "results" / "P3").rglob("selection.json"))
