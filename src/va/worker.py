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
    if task.get("explain"):
        explain_component(package, component, run, task)
        return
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


def explain_component(package: Package, component: Any, run: Path, task: Mapping[str, Any]) -> None:
    """Explain the pipeline's top cause for each record, as this component saw it (§6).

    Writes ``<id>.explain.json``: record id → this component's own top cause and probability,
    and its part of the explanation.
    """
    from va import interpretation as interp

    causes = package.label_space.causes
    final = load_output(run / f"{package.final}.npz")
    ids = [str(r) for r in final["record_ids"]]
    targets = {
        r: int(np.argmax(row))
        for r, row in zip(ids, final["probs"], strict=True)
        if not np.isnan(row).any()
    }
    own = load_output(run / f"{component.id}.npz")
    out: dict[str, dict[str, Any]] = {}
    if "probs" in own:
        for r, row in zip(own["record_ids"], own["probs"], strict=True):
            if not np.isnan(row).any():
                j = int(np.argmax(row))
                out[str(r)] = {"top_cause": causes[j], "probability": round(float(row[j]), 4)}
    inputs = {k: Path(v) for k, v in task["inputs"].items()}
    if component.kind == "classifier" and component.settings["features"] == "answers":
        from va.adapters import classifier
        from va.features import encode_answers

        arm = classifier.load(package, component)
        dataset = _dataset(package, inputs["main"])
        matrix = encode_answers(dataset)
        rows = [i for i, r in enumerate(dataset.record_ids) if r in targets]
        if rows and arm.model.estimator is not None and arm.model.candidate.family == "xgboost":
            text = {c.name: c.question for c in package.input("main").columns}
            names = [n for n, k in zip(arm.columns, arm.keep, strict=True) if k]
            found = interp.p3_questions(
                arm.model.estimator,
                arm.model,
                matrix.values[rows][:, arm.keep],
                names,
                causes,
                [targets[dataset.record_ids[i]] for i in rows],
                text,
            )
            for i, questions in zip(rows, found, strict=True):
                out.setdefault(dataset.record_ids[i], {})["questions"] = questions
    elif component.kind == "classifier":
        from va.adapters import classifier, embedder

        source = package.component(component.uses[0])
        cache = Path(task["cache"]) if task.get("cache") else None
        # skops first: its trusted-type check walks every loaded module, and once transformers
        # is imported that walk triggers one of its lazy imports, which fails.
        model = classifier.load_estimator(package, component)
        encode = embedder.encoder(source, cache=cache)
        dataset = _dataset(package, inputs["main"])
        narratives = dict(zip(dataset.record_ids, dataset.narratives(), strict=True))
        probs = {str(r): row for r, row in zip(own["record_ids"], own["probs"], strict=True)}
        chosen = [r for r in ids if r in targets and narratives.get(r)]
        for r in chosen:
            parts = interp.sentences(narratives[r])
            if len(parts) < 2:
                continue
            variants = [" ".join(parts[:k] + parts[k + 1 :]) for k in range(len(parts))]
            shortened = model.predict_proba(encode(variants))[:, targets[r]]
            lookup = dict(zip(variants, shortened, strict=True))
            found = interp.narrative_sentences(
                [narratives[r]],
                lambda i, text, lookup=lookup: lookup[text],
                [float(probs[r][targets[r]])],
            )
            out.setdefault(r, {})["sentences"] = found[0]
    elif component.kind == "combiner":
        from va.adapters.classifier import load_estimator

        soft = component.settings["combiner"] == "soft-vote"
        model = None if soft else load_estimator(package, component)
        parts = [load_output(run / f"{used}.npz") for used in component.uses]
        for i, r in enumerate(ids):
            if r not in targets:
                continue
            row = final["probs"][i]
            second = int(np.argsort(-row, kind="stable")[1])
            split = interp.combiner_split(
                model,
                soft,
                [p["probs"][i] for p in parts],
                list(component.uses),
                causes,
                targets[r],
                second,
            )
            if split is not None:
                out.setdefault(r, {})["split"] = split
    elif component.kind == "hosted-prompt":
        answers = json.loads((run / f"{component.id}.answers.json").read_text("utf-8"))
        for r, answer in answers.items():
            reason = interp.stated_reason(answer)
            if reason:
                out.setdefault(r, {})["stated_reason"] = reason
    with (run / f"{component.id}.explain.json").open("x", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)


def run_pipeline(
    package: Package,
    inputs: Mapping[str, Path],
    run: Path,
    *,
    api_key: str | None = None,
    batch: bool | None = None,
    cache: Path | None = None,
    substitutes: Mapping[str, Path] | None = None,
    explain: bool = False,
    progress: Callable[[str], None] = lambda line: None,
) -> dict[str, np.ndarray]:
    """Every component of ``package``, in order, each in its own process; the final output.

    ``substitutes`` maps a component id to a file holding its output already (the export's
    end-to-end check uses a hosted component's stored answers this way, so no call is made).
    """
    run = refuse_inside_repository(run, "A run's intermediate results")
    run.mkdir(parents=True, exist_ok=True)
    substitutes = dict(substitutes or {})
    passes = [(c, False) for c in package.components]
    if explain:
        passes += [(c, True) for c in package.components if c.kind != "embedder"]
    for component, explaining in passes:
        target = run / f"{component.id}.npz"
        if component.id in substitutes and not explaining:
            target.write_bytes(Path(substitutes[component.id]).read_bytes())
            progress(f"{component.id}: stored output used")
            continue
        if explaining and component.kind == "hosted-prompt" and component.id in substitutes:
            continue
        task = {
            "explain": explaining,
            "package": str(package.folder),
            "component": component.id,
            "run": str(run),
            "inputs": {k: str(v) for k, v in inputs.items()},
            "batch": batch,
            "cache": str(cache) if cache else None,
        }
        task_file = run / f"{component.id}{'.explain' if explaining else ''}.task.json"
        task_file.write_text(json.dumps(task), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != KEY_VARIABLE}
        if component.kind == "hosted-prompt" and api_key:
            env[KEY_VARIABLE] = api_key
        progress(f"{component.id} ({component.kind}): {'explaining' if explaining else 'starting'}")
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
