"""Local orchestration over the existing evaluation CLI, with durable run status.

This runs the registered CV arms. It does not load a saved deployment model, change the
pre-registered folds, or infer a physician cause for a new unlabelled record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from va import __version__
from va.cv import check_fold_file
from va.folds import read_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.paths import refuse_inside_repository

ARMS = ("p1", "p2", "p3", "p4.1")


@dataclass(frozen=True)
class Workflow:
    data: Path
    label_space: str
    output: Path
    arms: tuple[str, ...] = ("p3",)
    folds: Path | None = None
    codebook: Path | None = None
    jobs: int = 1
    seed: int = 0
    score: bool = True
    timeout: float | None = None

    def validate(self) -> None:
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ValueError("select at least one arm, with no duplicates")
        if any(arm not in ARMS for arm in self.arms):
            raise ValueError(f"supported arms: {', '.join(ARMS)}")
        if self.jobs < 1:
            raise ValueError("jobs must be positive")
        if self.timeout is not None and (not math.isfinite(self.timeout) or self.timeout <= 0):
            raise ValueError("timeout must be finite and positive")
        refuse_inside_repository(self.output, "Workflow output and logs")
        space = get_label_space(self.label_space)
        dataset = load_dataset(self.data, space, codebook=self.codebook)
        if not dataset.labelled_ids:
            raise ValueError(
                "evaluation requires labelled records; this is not deployment inference"
            )
        if self.folds is not None:
            check_fold_file(read_folds(self.folds), dataset)


@dataclass(frozen=True)
class Step:
    name: str
    arguments: tuple[str, ...]


def plan(workflow: Workflow, directory: Path) -> tuple[Step, ...]:
    """Construct allow-listed CLI arguments, never shell text or model-authored commands."""
    folds = workflow.folds or directory / "folds" / "folds_v1.csv"
    common = ["--data", str(workflow.data.resolve()), "--label-space", workflow.label_space]
    if workflow.codebook is not None:
        common += ["--codebook", str(workflow.codebook.resolve())]
    steps: list[Step] = []
    if workflow.folds is None:
        steps.append(
            Step(
                "folds",
                tuple(
                    ["folds", "build", *common, "--out", str(folds), "--seed", str(workflow.seed)]
                ),
            )
        )
    inputs = [*common, "--folds", str(folds.resolve()), "--results", str(directory / "results")]
    for arm in workflow.arms:
        extra: list[str] = []
        if arm in ("p1", "p2"):
            extra += ["--work", str(directory / "engine" / arm)]
        else:
            extra += ["--jobs", str(workflow.jobs)]
        if arm == "p4.1":
            extra += ["--cache", str(directory / "embedding-cache")]
        steps.append(Step(arm, tuple(["run", arm, *inputs, *extra])))
    if workflow.score:
        steps.append(Step("score", tuple(["score", *inputs])))
    return tuple(steps)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(directory: Path, value: dict[str, Any]) -> None:
    # Replace atomically so a status reader cannot see half-written JSON.
    temporary = directory / ".manifest.tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(directory / "manifest.json")


def _stop(process: subprocess.Popen) -> None:
    """Stop the process group on POSIX, including model-fit workers."""
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def execute(step: Step, log: Path, timeout: float | None) -> int:
    """Run one existing command in this Python environment. Raw output stays local."""
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            [sys.executable, "-m", "va.cli", *step.arguments],
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix",
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop(process)
            return 124
        except BaseException:
            _stop(process)
            raise


def run(
    workflow: Workflow,
    *,
    executor: Callable[[Step, Path, float | None], int] = execute,
    progress: Callable[[str], None] = print,
) -> Path:
    """Preflight, allocate a fresh run, then fail fast with an on-disk stage manifest.

    No automatic retry/resume: a partial fit may have written artifacts. A fresh invocation
    always receives its own directory, so it cannot mix old and new results.
    """
    workflow.validate()
    root = refuse_inside_repository(workflow.output, "Workflow output and logs")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory = root / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:12])
    directory.mkdir(mode=0o700)
    steps = plan(workflow, directory)
    references = {"data": workflow.data, "codebook": workflow.codebook, "folds": workflow.folds}
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "run_id": directory.name,
        "kind": "evaluation-workflow",
        "va_version": __version__,
        "label_space": workflow.label_space,
        "label_space_hash": get_label_space(workflow.label_space).hash,
        "status": "running",
        "started_at": _now(),
        "finished_at": None,
        "inputs": {},
        "steps": [
            {
                "name": step.name,
                "arguments": list(step.arguments),
                "status": "pending",
                "log": f"{i:02d}-{step.name}.log",
                "returncode": None,
            }
            for i, step in enumerate(steps)
        ],
    }
    # Hash before executing. Fold metadata carries the configuration and must be pinned too.
    if workflow.folds is not None:
        references["folds_metadata"] = workflow.folds.with_suffix(".meta.yaml")
    for name, path in references.items():
        if path is not None:
            manifest["inputs"][name] = {"path": str(path.resolve()), "sha256": _hash(path)}
    _write_manifest(directory, manifest)
    progress(f"Run {directory.name}: {len(steps)} stages; local output: {directory}")
    for index, step in enumerate(steps):
        record = manifest["steps"][index]
        record.update(status="running", started_at=_now())
        _write_manifest(directory, manifest)
        progress(f"[{index + 1}/{len(steps)}] {step.name}: running")
        started = time.monotonic()
        try:
            code = executor(step, directory / record["log"], workflow.timeout)
            record["returncode"] = code
            record["status"] = "succeeded" if code == 0 else "failed"
        except KeyboardInterrupt:
            record.update(status="cancelled", returncode=130)
        except Exception as exc:
            # Exception text may contain record IDs or input values. Keep only its type here.
            record.update(status="failed", returncode=1, error_type=type(exc).__name__)
        record.update(finished_at=_now(), duration_seconds=round(time.monotonic() - started, 3))
        if record["status"] != "succeeded":
            manifest["status"] = record["status"]
            for remaining in manifest["steps"][index + 1 :]:
                remaining["status"] = "skipped"
            break
        if step.name == "folds":
            generated = directory / "folds" / "folds_v1.csv"
            try:
                manifest["generated_folds"] = {
                    "sha256": _hash(generated),
                    "metadata_sha256": _hash(generated.with_suffix(".meta.yaml")),
                }
            except OSError:
                record.update(status="failed", returncode=1, error_type="MissingFoldOutput")
                manifest["status"] = "failed"
                for remaining in manifest["steps"][index + 1 :]:
                    remaining["status"] = "skipped"
                break
        _write_manifest(directory, manifest)
    else:
        manifest["status"] = "succeeded"
    manifest["finished_at"] = _now()
    _write_manifest(directory, manifest)
    progress(f"Workflow {manifest['status']}; manifest: {directory / 'manifest.json'}")
    return directory


def status(directory: Path) -> dict[str, Any]:
    """Read the local manifest. A process killed externally may leave status 'running'."""
    value = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if value.get("schema_version") != 1 or value.get("kind") != "evaluation-workflow":
        raise ValueError("not a supported workflow manifest")
    return value


def summary(value: dict[str, Any]) -> dict[str, Any]:
    """Only allow-listed operational metadata may be sent to a hosted control-plane agent."""
    return {
        "run_id": value["run_id"],
        "status": value["status"],
        "steps": [
            {"name": s["name"], "status": s["status"], "returncode": s["returncode"]}
            for s in value["steps"]
        ],
    }


def _options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--label-space", required=True)
    parser.add_argument("--out", required=True, type=Path, help="run root outside the repository")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["p3"])
    parser.add_argument(
        "--folds", type=Path, help="reuse approved folds; otherwise build fresh folds"
    )
    parser.add_argument("--codebook", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="new fold construction only")
    parser.add_argument("--no-score", action="store_true")
    parser.add_argument("--timeout", type=float, help="optional seconds per stage")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="va workflow", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "chat"):
        child = sub.add_parser(name)
        _options(child)
        if name == "chat":
            child.add_argument("--model", default=os.environ.get("ANTHROPIC_MODEL"))
            child.add_argument(
                "--allow-hosted-agent",
                action="store_true",
                help="acknowledge that typed chat and operational summaries go to Anthropic",
            )
    inspect = sub.add_parser("status")
    inspect.add_argument("directory", type=Path)
    inspect.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            value = status(args.directory)
            if args.json:
                print(json.dumps(value, indent=2))
            else:
                print(f"{value['run_id']}: {value['status']}")
                for s in value["steps"]:
                    print(f"  {s['name']}: {s['status']} (exit={s['returncode']})")
            return 0
        workflow = Workflow(
            data=args.data,
            label_space=args.label_space,
            output=args.out,
            arms=tuple(args.arms),
            folds=args.folds,
            codebook=args.codebook,
            jobs=args.jobs,
            seed=args.seed,
            score=not args.no_score,
            timeout=args.timeout,
        )
        workflow.validate()
        if args.command == "plan":
            # Preview never creates folders, invokes engines, or sends network requests.
            print("Evaluation workflow (not saved-model inference):")
            for step in plan(workflow, workflow.output.resolve() / "<new-run>"):
                print(json.dumps({"stage": step.name, "argv": list(step.arguments)}))
            return 0
        if args.command == "chat":
            from va.workflow_agent import chat

            if not args.allow_hosted_agent:
                raise ValueError("chat requires --allow-hosted-agent and environment approval")
            return chat(workflow, model=args.model)
        directory = run(workflow)
        value = status(directory)
        if value["status"] == "cancelled":
            return 130
        return 0 if value["status"] == "succeeded" else 1
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
