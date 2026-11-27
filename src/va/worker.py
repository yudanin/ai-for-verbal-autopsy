"""Run a package's components, each in its own Python process, passing results through files.

XGBoost and torch must never share a process: two OpenMP runtimes deadlock (the P6.1.3 export hung
in exactly that way, with XGBoost used and then e5 run), and fitting XGBoost beside torch crashes
(``va/classifiers.py``). So :func:`run_pipeline` starts one ``python -m va.worker <task.json>``
per component, in the package's order. Each worker reads its inputs from the run folder and
writes its output there:

* ``embedder`` → ``<id>.npz``: ``record_ids``, ``with_text``, ``vectors``;
* ``classifier`` (answers or embedding), ``combiner`` → ``<id>.npz``: ``record_ids``, ``probs``;
* ``hosted-prompt`` → ``<id>.npz`` (a row of NaN where a record has no result), ``<id>.errors.json``
  and ``<id>.answers.json``.

A combiner gives no result for a record that any of its inputs gave none (D8). The key for a
hosted model reaches only that component's worker, through its environment (``VA_HOSTED_KEY``),
and is never written to a file. Everything here is record-level data: the run folder is outside
the repository.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from va.package import Package, load_package
from va.paths import refuse_inside_repository

KEY_VARIABLE = "VA_HOSTED_KEY"


class WorkerError(RuntimeError):
    """A component's worker failed; its message says which component and why."""


def _save(path: Path, **arrays: Any) -> None:
    with path.open("xb") as handle:
        np.savez(handle, **{k: np.asarray(v) for k, v in arrays.items()})


def load_output(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _dataset(package: Package, main: Path):
    from va.ingest import load_dataset

    return load_dataset(main, package.label_space, for_inference=True)


def run_component(task: Mapping[str, Any]) -> None:
    """One component, in this process: what ``python -m va.worker`` does."""
    package = load_package(task["package"])
    component = package.component(task["component"])
    run = Path(task["run"])
    out = run / f"{component.id}.npz"
    inputs = {k: Path(v) for k, v in task["inputs"].items()}
    if component.kind == "embedder":
        from va.adapters import embedder

        cache = Path(task["cache"]) if task.get("cache") else None
        result = embedder.embed(package, component, _dataset(package, inputs["main"]), cache=cache)
        _save(out, record_ids=result.record_ids, with_text=result.with_text, vectors=result.vectors)
    elif component.kind == "classifier" and component.settings["features"] == "answers":
        from va.adapters import classifier

        predictions = classifier.predict(package, component, _dataset(package, inputs["main"]))
        _save(out, record_ids=predictions.record_ids, probs=predictions.probs)
    elif component.kind == "classifier":
        from va.adapters import classifier
        from va.adapters.embedder import Embeddings

        vectors = load_output(run / f"{component.uses[0]}.npz")
        embeddings = Embeddings(
            tuple(vectors["record_ids"]), tuple(vectors["with_text"]), vectors["vectors"]
        )
        probs = classifier.predict_embedding(package, component, embeddings)
        _save(out, record_ids=embeddings.record_ids, probs=probs)
    elif component.kind == "hosted-prompt":
        from va.adapters import hosted
        from va.verbalize import read_raw_answers, read_raw_codebook

        questions = read_raw_codebook(package.path(component, component.settings["codebook_file"]))
        dataset = _dataset(package, inputs["main"])
        result = hosted.predict(
            package,
            component,
            dataset,
            read_raw_answers(inputs["raw"], questions),
            api_key=os.environ.get(KEY_VARIABLE),
            batch=task.get("batch"),
            progress=lambda line: print(line, flush=True),
        )
        _save(out, record_ids=result.record_ids, probs=result.probs)
        for suffix, value in (
            ("errors", result.errors),
            ("answers", result.answers),
            ("usage", {**result.usage, "batch": result.batch}),
        ):
            with (run / f"{component.id}.{suffix}.json").open("x", encoding="utf-8") as handle:
                json.dump(value, handle, indent=2)
    elif component.kind == "combiner":
        from va.adapters import combiner

        parts = [load_output(run / f"{used}.npz") for used in component.uses]
        ids = parts[0]["record_ids"]
        if any(not np.array_equal(p["record_ids"], ids) for p in parts):
            raise WorkerError(f"{component.id}: its inputs cover different records")
        blocks = [p["probs"] for p in parts]
        missing = np.any([np.isnan(b).any(axis=1) for b in blocks], axis=0)
        probs = np.full((len(ids), len(package.label_space)), np.nan)
        if (~missing).any():
            probs[~missing] = combiner.predict(package, component, [b[~missing] for b in blocks])
        _save(out, record_ids=ids, probs=probs)
    else:
        raise WorkerError(f"{component.id}: no worker for kind {component.kind!r}")


def run_pipeline(
    package: Package,
    inputs: Mapping[str, Path],
    run: Path,
    *,
    api_key: str | None = None,
    batch: bool | None = None,
    cache: Path | None = None,
    substitutes: Mapping[str, Path] | None = None,
    progress: Callable[[str], None] = lambda line: None,
) -> dict[str, np.ndarray]:
    """Every component of ``package``, in order, each in its own process; the final output.

    ``substitutes`` maps a component id to a file holding its output already (the export's
    end-to-end check uses a hosted component's stored answers this way, so no call is made).
    """
    run = refuse_inside_repository(run, "A run's intermediate results")
    run.mkdir(parents=True, exist_ok=True)
    substitutes = dict(substitutes or {})
    for component in package.components:
        target = run / f"{component.id}.npz"
        if component.id in substitutes:
            target.write_bytes(Path(substitutes[component.id]).read_bytes())
            progress(f"{component.id}: stored output used")
            continue
        task = {
            "package": str(package.folder),
            "component": component.id,
            "run": str(run),
            "inputs": {k: str(v) for k, v in inputs.items()},
            "batch": batch,
            "cache": str(cache) if cache else None,
        }
        task_file = run / f"{component.id}.task.json"
        task_file.write_text(json.dumps(task), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != KEY_VARIABLE}
        if component.kind == "hosted-prompt" and api_key:
            env[KEY_VARIABLE] = api_key
        progress(f"{component.id} ({component.kind}): starting")
        process = subprocess.Popen(
            [sys.executable, "-m", "va.worker", str(task_file)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lines = []
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line.rstrip())
            if line.strip() and "Loading weights" not in line:
                progress(f"{component.id}: {line.rstrip()}")
        if process.wait() != 0:
            tail = "\n".join(lines[-15:])
            raise WorkerError(f"{component.id} ({component.kind}) failed:\n{tail}")
    return load_output(run / f"{package.final}.npz")


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m va.worker <task.json>", file=sys.stderr)
        return 2
    task = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    try:
        run_component(task)
    except Exception as exc:  # the parent shows the message with the component's name
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
