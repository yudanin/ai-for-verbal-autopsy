"""``va predict``: a model package on new records, from the checks to the results folder.

1. The user's file(s) are checked against the package (``va/checks.py``). A refused file stops
   everything; excluded records are listed with their reasons.
2. The accepted records are written into the run folder, in the training layout (with an
   upload, derived from the user's one file, D18).
3. A package that sends records to a hosted service needs the user's confirmation and their key.
   Without both, nothing is sent and nothing runs.
4. The components run, each in its own process (``va/worker.py``).
5. The package's abstention rule assigns "Undetermined" where the top probability is below the
   threshold. A record whose hosted call failed has no result and keeps the error (D8).
6. ``predictions.csv`` and ``manifest.json`` are written; the key never is.

The run folder is record-level data, outside the repository:

``check_report.json``, ``checked/`` (the accepted records), ``work/`` (each component's output,
the hosted model's answers and errors), ``predictions.csv``, ``manifest.json``.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from va.checks import check_inputs, write_accepted
from va.package import Package, file_sha256, load_package
from va.paths import refuse_inside_repository
from va.worker import run_pipeline

UNDETERMINED = "Undetermined"
TOP = 3


class PredictError(ValueError):
    """The run cannot start, or stopped; the message says why."""


def sends_records(package: Package) -> bool:
    return any(c.kind == "hosted-prompt" for c in package.components)


def predict_run(
    package_dir: Path,
    files: Mapping[str, Path],
    out: Path,
    *,
    api_key: str | None = None,
    confirm_sending: bool = False,
    batch: bool | None = None,
    cache: Path | None = None,
    progress: Callable[[str], None] = lambda line: None,
) -> dict[str, Any]:
    """Run ``package_dir`` on ``files``; returns the manifest written into ``out``."""
    out = refuse_inside_repository(out, "Predictions")
    if out.exists() and any(out.iterdir()):
        raise PredictError(f"{out} is not empty; each run gets a new folder")
    package = load_package(package_dir)
    started = datetime.now(UTC)
    report = check_inputs(package, files)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (out / "check_report.json").write_text(json.dumps(report.as_dict(), indent=2), "utf-8")
    progress(report.summary())
    if report.refused:
        raise PredictError("the input was refused; see check_report.json")
    if not report.accepted:
        raise PredictError("no record passed the checks; nothing to predict")
    hosted = sends_records(package)
    if hosted and not confirm_sending:
        raise PredictError(
            f"{package.name} sends each record to {package.requirements.get('hosted_service')}; "
            "confirm that the data may be sent there before running it"
        )
    if hosted and not api_key:
        raise PredictError(f"{package.name} needs the user's key for the hosted service")
    checked = write_accepted(package, files, report, out / "checked")
    final = run_pipeline(
        package,
        checked,
        out / "work",
        api_key=api_key,
        batch=batch,
        cache=cache,
        explain=True,
        progress=progress,
    )
    errors: dict[str, str] = {}
    usage: dict[str, Any] = {}
    for component in package.components:
        if component.kind == "hosted-prompt":
            errors.update(_read_json(out / "work" / f"{component.id}.errors.json"))
            usage[component.id] = _read_json(out / "work" / f"{component.id}.usage.json")
    rows = write_predictions(
        out / "predictions.csv",
        package,
        list(final["record_ids"]),
        final["probs"],
        errors,
    )
    interpretation = collect_interpretation(package, out / "work")
    (out / "interpretation.json").write_text(json.dumps(interpretation, indent=2), "utf-8")
    write_interpretation_csv(out / "interpretation.csv", package, rows, interpretation)
    counts = {
        "checked": report.files[0].rows,
        "excluded": len(report.excluded),
        "predicted": sum(1 for r in rows if r["status"] == "assigned"),
        "undetermined": sum(1 for r in rows if r["status"] == "undetermined"),
        "no_result": sum(1 for r in rows if r["status"] == "no result"),
    }
    manifest = {
        "kind": "va-predict",
        "package": package.name,
        "pipeline": package.pipeline,
        "package_sha256": file_sha256(package.folder / "package.yaml"),
        "inputs": {
            k: {"file": Path(v).name, "sha256": file_sha256(Path(v))} for k, v in files.items()
        },
        "abstention": dict(package.abstention),
        "records": counts,
        "sent_to_hosted_service": hosted,
        "hosted_service": package.requirements.get("hosted_service") if hosted else None,
        "hosted_usage": usage,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    from va.report_html import write_report

    write_report(out / "report.html", package, manifest, report, rows, interpretation)
    return manifest


def collect_interpretation(package: Package, work: Path) -> dict[str, dict[str, Any]]:
    """Record id → component id → that component's explanation (``<id>.explain.json``)."""
    merged: dict[str, dict[str, Any]] = {}
    for component in package.components:
        path = work / f"{component.id}.explain.json"
        if not path.exists():
            continue
        for rid, part in json.loads(path.read_text("utf-8")).items():
            merged.setdefault(rid, {})[component.id] = part
    return merged


def write_interpretation_csv(
    path: Path,
    package: Package,
    rows: Sequence[Mapping[str, Any]],
    interpretation: Mapping[str, Mapping[str, Any]],
) -> None:
    """One row per record: each component's top cause, the combiner's split, P3's questions,
    P4.1's sentences and the hosted model's stated reason, flattened for a spreadsheet."""
    components = [c for c in package.components if c.kind != "embedder"]
    fields = ["sid", "status", "assigned_cause"]
    for c in components:
        fields += [f"{c.id}_top_cause", f"{c.id}_probability"]
    final = package.component(package.final)
    if final.kind == "combiner":
        fields += [f"split_{used}" for used in final.uses] + ["split_constant", "split_against"]
    fields += ["questions", "sentences", "stated_reason"]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            rid = row["sid"]
            parts = interpretation.get(rid, {})
            entry: dict[str, Any] = {k: row[k] for k in ("sid", "status", "assigned_cause")}
            for c in components:
                part = parts.get(c.id, {})
                entry[f"{c.id}_top_cause"] = part.get("top_cause", "")
                entry[f"{c.id}_probability"] = part.get("probability", "")
                if "questions" in part:
                    entry["questions"] = "; ".join(
                        f"{q['text']} ({q['contribution']:+.3f})" for q in part["questions"]
                    )
                if "sentences" in part:
                    entry["sentences"] = " | ".join(
                        f"{s['sentence']} (-{s['drop']:.3f})" for s in part["sentences"]
                    )
                if "stated_reason" in part:
                    entry["stated_reason"] = part["stated_reason"]
                if "split" in part and "parts" in part["split"]:
                    split = part["split"]
                    for name, value in split["parts"].items():
                        entry[f"split_{name}"] = round(value, 4)
                    if "constant" in split:
                        entry["split_constant"] = round(split["constant"], 4)
                        entry["split_against"] = split.get("against", "")
            writer.writerow(entry)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def write_predictions(
    path: Path,
    package: Package,
    record_ids: Sequence[str],
    probs: np.ndarray,
    errors: Mapping[str, str],
) -> list[dict[str, Any]]:
    """One row per record: the assigned cause (or Undetermined, or no result), the top causes,
    all probabilities. Returns the rows."""
    causes = package.label_space.causes
    threshold = float(package.abstention["threshold"])
    fields = ["sid", "status", "assigned_cause", "error"]
    for k in range(1, TOP + 1):
        fields += [f"cause_{k}", f"probability_{k}"]
    fields += [f"p::{cause}" for cause in causes]
    rows = []
    for rid, row in zip(record_ids, probs, strict=True):
        entry: dict[str, Any] = {"sid": rid, "error": errors.get(rid, "")}
        if np.isnan(row).any():
            entry.update(status="no result", assigned_cause="")
            if not entry["error"]:
                entry["error"] = "an input component gave no result"
        else:
            order = np.argsort(-row, kind="stable")
            top = float(row[order[0]])
            # The shared rule (va.policy.ThresholdPolicy): abstain below the cutoff.
            undetermined = top < threshold
            entry.update(
                status="undetermined" if undetermined else "assigned",
                assigned_cause=UNDETERMINED if undetermined else causes[order[0]],
            )
            for k in range(TOP):
                entry[f"cause_{k + 1}"] = causes[order[k]]
                entry[f"probability_{k + 1}"] = round(float(row[order[k]]), 6)
            entry.update({f"p::{c}": round(float(p), 6) for c, p in zip(causes, row, strict=True)})
        rows.append(entry)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv: Sequence[str]) -> int:
    import argparse
    import os
    import sys

    from va.package import PackageError
    from va.worker import WorkerError

    parser = argparse.ArgumentParser(
        prog="va predict", description="run a model package on new records"
    )
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("files", nargs="+", metavar="INPUT=FILE", help="e.g. main=deaths.csv")
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the results")
    parser.add_argument(
        "--send-records-to-hosted-service",
        action="store_true",
        help="confirm that the records may be sent to the package's hosted service",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--batch", action="store_true", help="ask through the batch API")
    mode.add_argument("--live", action="store_true", help="ask live, record by record")
    args = parser.parse_args(list(argv))
    files = {}
    for pair in args.files:
        name, sep, value = pair.partition("=")
        if not sep:
            parser.error(f"{pair!r} is not INPUT=FILE")
        files[name] = Path(value)
    key = os.environ.get("VA_HOSTED_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    try:
        manifest = predict_run(
            args.package,
            files,
            args.out,
            api_key=key,
            confirm_sending=args.send_records_to_hosted_service,
            batch=True if args.batch else (False if args.live else None),
            progress=lambda line: print(line, flush=True),
        )
    except (PredictError, PackageError, WorkerError, ValueError, OSError) as exc:
        print(f"Prediction stopped: {exc}", file=sys.stderr)
        return 2
    counts = manifest["records"]
    print(
        f"{counts['predicted']} assigned, {counts['undetermined']} undetermined, "
        f"{counts['no_result']} without a result, {counts['excluded']} excluded by the checks. "
        f"Results: {args.out / 'predictions.csv'}"
    )
    return 0
