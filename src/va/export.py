"""``va model export``: a stored run's final model, refitted and checked, as a model package.

The package must be the model that was evaluated, not a new one. So the export repeats the
harness's own final fit (``va/cv.py``, ``holdout-model``) exactly: the same records (every
non-holdout record), the same selection folds (the outer folds), the same fit id and so the same
seeds, with the arm restricted to the candidate the stored run chose. It uses the arm's own
``fit``, not a copy of it. Then it predicts the holdout records and compares the result with the
run's stored holdout predictions. If they differ by more than :data:`TOLERANCE` anywhere, or any
record's top cause differs, nothing is written. This is the release test for every package; its
result is written into the package's provenance.

The holdout records are predicted only to compare them with predictions already stored. No
score is computed from them, and nothing is chosen on them (``holdout-confirmation-set``).

The input specification is built from the training file and its codebook: the header as the
training file has it, each column's type from the codebook, and, for categories, only the values
seen in the training records (D11: a value not seen in training refuses the record). Ages: from
the adult cut-off (15) to the oldest age in the training records.

The user fills in one file (D18): the PHMRC adult questionnaire as collected, from which the
tool derives the training-layout files (``va/derive.py``). Its specification comes from the
training records in that layout, built from the PHMRC questionnaire file (``--questionnaire``)
and the training file's narratives. Before anything is written, every record of the training
files is derived from its row and compared cell by cell (the ``derivation_check``); one
differing cell stops the export.

The P6.1 options' export (P6.1.2, P6.1.3, P6.1.6) is in ``va/export_fusion.py``.

Each package's card carries the model's pooled outer-fold correctness (agreement) and CSMF
accuracy, with no cut-off, scored from the stored run as ``va score`` scores it: the figures the
final report gives. They come from cross-validation, never from the holdout.
"""

from __future__ import annotations

import csv
import json
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from va.contract import Stage
from va.cv import HOLDOUT_MODEL_FIT, check_fold_file
from va.folds import read_folds
from va.ingest import Columns, load_dataset
from va.labels import get_label_space
from va.package import (
    Column,
    InputFile,
    Package,
    PackageError,
    Upload,
    file_sha256,
    write_package,
)
from va.paths import REPO_ROOT, refuse_inside_repository
from va.pipelines.base import SELECTION_FOLDS, FitContext
from va.store import arm_run, find_arm_runs, load_arm_run

#: The largest difference allowed between a refitted probability and the stored one.
TOLERANCE = 1e-9
#: The adult cut-off the harness applies (``va/population.py``).
ADULT_AGE = 15.0
#: Context columns that are in the layout but are not model inputs: any value is accepted.
NOT_READ = ("site", "year")


class ExportError(ValueError):
    """The stored run cannot be exported, or its refit does not reproduce it."""


def _code_commit() -> dict[str, Any]:
    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        )
        return result.stdout.strip()

    # Changes to tracked files only: an untracked note in docs/ does not change the code.
    changed = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(changed)}


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or ()), list(reader)


def main_input(
    data: Path,
    codebook: Path,
    training_ids: Sequence[str],
    *,
    narrative_read: bool,
    site_read: bool = False,
    min_content_words: int = 0,
    columns: Columns | None = None,
) -> InputFile:
    """The main input file's specification, from the training file and its codebook.

    ``narrative_read`` says whether any component reads the narrative: P3 does not (it reads the
    questions, sex and age band), so for P3 the narrative column is in the layout but not read.
    ``site_read``: P6.2.2's prompt names the site, so for P6.1.3 the site is read, and only the
    sites seen in training are allowed (D11). ``min_content_words`` is R3's minimum.
    """
    columns = columns or Columns()
    header, rows = _read_csv(data)
    _, book = _read_csv(codebook)
    by_name = {row["variable"]: row for row in book}
    if [row["variable"] for row in book] != header:
        raise ExportError(f"{codebook} does not list {data}'s columns in order")
    wanted = set(training_ids)
    training = [row for row in rows if row[columns.record_id] in wanted]
    if len(training) != len(wanted):
        raise ExportError(f"{data} does not hold every training record exactly once")
    labels = {columns.reviewed, columns.cause}
    specs = []
    for name in header:
        entry = by_name[name]
        question = entry.get("question", "").strip()
        seen = {row[name].strip() for row in training}
        if name == columns.record_id:
            # Matches records across files and to results; never a model input.
            spec = Column(name, "id", read=False, question=question)
        elif name in labels:
            spec = Column(name, "label", question=question)
        elif name == columns.site and site_read:
            spec = Column(
                name,
                "category",
                allowed=tuple(sorted(v for v in seen if v)),
                blank=False,
                question=question,
            )
        elif name in NOT_READ:
            spec = Column(name, "text", read=False, question=question)
        elif name == columns.narrative:
            spec = Column(
                name,
                "text",
                read=narrative_read,
                question=question,
                min_content_words=min_content_words if narrative_read else 0,
            )
        elif entry["type"] == "text":
            spec = Column(name, "text", question=question)
        elif name == columns.age:
            ages = [float(v) for v in seen if v]
            if not ages:
                raise ExportError(f"no training record has an age in {name}")
            spec = Column(
                name,
                "number",
                range=(ADULT_AGE, max(ages)),
                blank=False,
                question=question,
                unit="years",
            )
        elif entry["type"] == "categorical":
            coding = entry.get("coding", "").split()
            values = sorted(v for v in seen if v)
            outside = sorted(set(values) - set(coding)) if coding else []
            if outside:
                raise ExportError(f"{name}: training values {outside} are not in the codebook")
            if len(coding) == 1 and values == coding and "" not in seen:
                # Checked, never a model input (study, module).
                spec = Column(
                    name, "constant", allowed=tuple(coding), read=False, question=question
                )
            else:
                spec = Column(
                    name,
                    "category",
                    allowed=tuple(values),
                    blank="" in seen,
                    question=question,
                )
        else:
            raise ExportError(f"{name}: codebook type {entry['type']!r} has no column rule")
        specs.append(spec)
    return InputFile(
        id="main",
        template="main_template.csv",
        description=(
            "One row per death, in the exact layout of the training file "
            f"({data.name}): the same columns in the same order."
        ),
        columns=tuple(specs),
    )


def training_upload(questionnaire: Path, data: Path) -> list[dict[str, str]]:
    """Every record of the training file, as a row of the user's one file (D18)."""
    from va.derive import NARRATIVE, UPLOAD_HEADER

    with questionnaire.open(encoding="utf-8-sig", newline="") as handle:
        source = {row["newid"]: row for row in csv.DictReader(handle)}
    _, rows = _read_csv(data)
    upload = []
    for row in rows:
        found = source.get(row["sid"])
        if found is None:
            raise ExportError(f"{questionnaire} has no record {row['sid']} of {data.name}")
        record = {"sid": row["sid"], NARRATIVE: row[NARRATIVE]}
        missing = [c for c in UPLOAD_HEADER if c not in record and c not in found]
        if missing:
            raise ExportError(f"{questionnaire} has no columns {missing[:8]}")
        upload.append({c: record[c] if c in record else found[c] for c in UPLOAD_HEADER})
    return upload


def upload_for(
    *,
    questionnaire: Path,
    data: Path,
    raw_data: Path | None,
    raw_codebook: Path,
    inputs: Sequence[InputFile],
    read_inputs: set[str],
    train: Sequence[str],
    progress=print,
) -> tuple[Upload, dict[str, Any]]:
    """The package's one file and its derivation check, on every training-file record."""
    from va.derive import PHMRC_ADULT, derivation_check, upload_input

    upload_rows = training_upload(questionnaire, data)
    tables = {"main": _read_csv(data)[1]}
    if raw_data is not None:
        tables["raw"] = _read_csv(raw_data)[1]
    check = derivation_check(PHMRC_ADULT, upload_rows, inputs, tables)
    for input_id, found in check["files"].items():
        progress(
            f"derivation check, {input_id}: {check['records']} records, {found['cells']} cells, "
            f"{found['differing']} differ"
        )
        if found["differing"]:
            raise ExportError(
                f"the derived {input_id} file differs from the training file in "
                f"{found['differing']} cells (first {found['first_differences']}); nothing was "
                "written"
            )
    wanted = set(train)
    spec = upload_input(
        method=PHMRC_ADULT,
        training=[row for row in upload_rows if row["sid"] in wanted],
        raw_codebook=_read_csv(raw_codebook)[1],
        inputs=inputs,
        read_inputs=read_inputs,
    )
    upload = Upload(
        id=spec.id,
        template=spec.template,
        description=spec.description,
        columns=spec.columns,
        derive=PHMRC_ADULT,
    )
    return upload, check


def _stored_choice(run_dir: Path) -> dict[str, Any]:
    log = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    fits = [fit for fit in log["fits"] if fit.get("fold_id") == HOLDOUT_MODEL_FIT]
    if len(fits) != 1:
        raise ExportError(f"{run_dir}: the selection log has no single {HOLDOUT_MODEL_FIT} fit")
    return fits[0]["chosen"]


def outer_metrics(run: Any, truth: Any, space: Any) -> dict[str, Any]:
    """The stored run's pooled outer-fold correctness and CSMF accuracy, with no cut-off."""
    from va.policy import ANSWER_ALWAYS
    from va.score import score_arm

    scores = next(s for s in score_arm(run, truth, space) if s.policy == ANSWER_ALWAYS.name)
    return {
        "correctness": scores.outer.agreement.agreement,
        # Over 500 resampled cause mixes, as reported; the folds' own mix says little.
        "csmf_accuracy": scores.outer.csmf_accuracy_resampled,
        "deaths": sum(len(fold.record_ids) for fold in run.outer),
        "basis": (
            "pooled outer folds of the cross-validation, PHMRC adults, no cut-off; CSMF accuracy "
            "over 500 resampled cause mixes"
        ),
    }


def export_p3(
    *,
    results: Path,
    data: Path,
    codebook: Path,
    folds: Path,
    label_space: str,
    out: Path,
    name: str,
    questionnaire: Path | None = None,
    raw_codebook: Path | None = None,
    progress=print,
    candidates=None,
) -> Package:
    """Refit the stored P3 run's final model, check it on the stored holdout set, package it.

    ``candidates`` replaces P3's candidate list, for tests on small stored runs only: the run is
    found by the config hash of the arm with that list. Without ``questionnaire`` (tests on the
    format twin), the package has no upload and the user supplies the training-layout file.
    """
    from va.adapters import classifier
    from va.pipelines.p3_structured import StructuredSupervised

    out = refuse_inside_repository(out, "A model package")
    if out.exists():
        raise ExportError(f"{out} exists; export into a new folder")
    space = get_label_space(label_space)
    dataset = load_dataset(data, space, codebook=codebook)
    assignment = read_folds(folds)
    check_fold_file(assignment, dataset)

    reference = StructuredSupervised(space, candidates=candidates)
    run_dir = arm_run(find_arm_runs(results, assignment.hash), reference.id, reference.config_hash)
    if run_dir is None:
        raise ExportError(
            f"no stored {reference.id} run with config {reference.config_hash} for fold scheme "
            f"{assignment.hash} under {results}"
        )
    stored = load_arm_run(run_dir, space)
    if stored.holdout is None:
        raise ExportError(f"{run_dir} has no stored holdout set to check the refit against")
    chosen = _stored_choice(run_dir)
    matches = [c for c in reference.candidates if c.as_dict() == chosen]
    if len(matches) != 1:
        raise ExportError(
            f"{run_dir}: the chosen candidate {chosen.get('name')} is not in P3's list"
        )
    candidate = matches[0]

    train = tuple(row.record_id for row in assignment.rows if not row.holdout)
    selection = tuple(
        (assignment.outer_train(k), assignment.outer_test(k))
        for k in range(assignment.config.n_outer)
    )
    progress(f"refitting {reference.id}'s final model ({candidate.name}) on {len(train)} records")
    arm = StructuredSupervised(space, candidates=(candidate,))
    arm.fit(
        dataset.subset(train),
        [dataset.truth[r] for r in train],
        context=FitContext(fold_id=HOLDOUT_MODEL_FIT, seed=0, extras={SELECTION_FOLDS: selection}),
    )
    arm.config_hash = reference.config_hash

    holdout_ids = stored.holdout.record_ids
    refit = arm.predict(dataset.subset(holdout_ids).blind(), stage=Stage.PREDICT)
    if refit.record_ids != holdout_ids:
        raise ExportError("the refit predicted other records than the stored holdout set")
    difference = float(np.max(np.abs(refit.probs - stored.holdout.probs)))
    same_top = bool(np.array_equal(refit.probs.argmax(axis=1), stored.holdout.probs.argmax(axis=1)))
    progress(
        f"holdout check: {len(holdout_ids)} records, largest difference {difference:.3g}, "
        f"top cause {'identical' if same_top else 'DIFFERENT'} for every record"
    )
    if difference > TOLERANCE or not same_top:
        raise ExportError(
            f"the refit does not reproduce the stored holdout predictions (largest difference "
            f"{difference:.3g}, allowed {TOLERANCE}); nothing was written"
        )

    spec = main_input(data, codebook, train, narrative_read=False)
    upload, derivation = None, None
    if questionnaire is not None:
        if raw_codebook is None:
            raise ExportError("the one-file layout needs the raw codebook for its questions")
        upload, derivation = upload_for(
            questionnaire=questionnaire,
            data=data,
            raw_data=None,
            raw_codebook=raw_codebook,
            inputs=(spec,),
            read_inputs={"main"},
            train=train,
            progress=progress,
        )
    out.mkdir(parents=True, mode=0o700)
    try:
        component = classifier.write_p3(arm, dataset.questions, out, "p3")
        package = write_package(
            out,
            name=name,
            pipeline=reference.id,
            label_space=space,
            inputs=(spec,),
            upload=upload,
            components=(component,),
            final="p3",
            abstention={"rule": "anchor-0.4", "threshold": 0.4},
            card={
                "title": "Questionnaire only, offline",
                "subtitle": (
                    "XGBoost on the coded questionnaire answers; does not read the narrative. "
                    "Runs on this computer, so no records leave it and there is no cost."
                ),
                "method": "XGBoost on the coded questionnaire",
                "metrics": outer_metrics(stored, dataset.truth, space),
                "part_names": {"p3": "Questionnaire XGBoost"},
                "parts": [
                    {
                        "reads": "The coded questionnaire answers, sex and age",
                        "model": "XGBoost",
                        "setting": candidate.name,
                    }
                ],
                "combination": {"text": "None: one model."},
                "description": "P3: XGBoost on the coded questionnaire, the structured baseline.",
                "candidate": candidate.name,
                "intended_use": (
                    "Mortality surveillance and research on adult PHMRC-format verbal autopsies; "
                    "not the certification of an individual death."
                ),
            },
            requirements={"internet": False, "gpu": False, "memory_gb": 2},
            provenance={
                "run": f"{reference.id}/{reference.config_hash}/{assignment.hash}",
                "config_hash": reference.config_hash,
                "fold_scheme_hash": assignment.hash,
                "label_space_hash": space.hash,
                "data_sha256": file_sha256(data),
                "codebook_sha256": file_sha256(codebook),
                "folds_sha256": file_sha256(folds),
                **(
                    {
                        "questionnaire_sha256": file_sha256(questionnaire),
                        "raw_codebook_sha256": file_sha256(raw_codebook),
                        "derivation_check": derivation,
                    }
                    if questionnaire is not None
                    else {}
                ),
                "training_records": len(train),
                "holdout_check": {
                    "records": len(holdout_ids),
                    "largest_difference": difference,
                    "tolerance": TOLERANCE,
                    "top_cause_identical": same_top,
                },
                "code": _code_commit(),
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
        )
    except Exception:
        # Leave no half-written package behind: a folder without package.yaml is never loaded,
        # but it would block the next export into the same folder.
        for path in sorted(out.rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        out.rmdir()
        raise
    return package


def main(argv: Sequence[str]) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="va model export",
        description="refit a stored run's final model, check it against the run's stored "
        "holdout predictions, and write it as a model package",
    )
    parser.add_argument(
        "pipeline", choices=["P3", "P6.1.2", "P6.1.3", "P6.1.6"], help="the pipeline to export"
    )
    parser.add_argument("--results", type=Path, required=True, help="the stored runs' root")
    parser.add_argument("--data", type=Path, required=True, help="the training data file")
    parser.add_argument("--codebook", type=Path, required=True, help="the data file's codebook")
    parser.add_argument("--folds", type=Path, required=True, help="the run's fold file")
    parser.add_argument("--label-space", required=True)
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the package")
    parser.add_argument("--name", help="the package's name (default: <pipeline>-<label space>)")
    parser.add_argument(
        "--questionnaire",
        type=Path,
        help="the PHMRC adult questionnaire file (GHDx): the package then takes one file, in its "
        "layout (D18). Without it (format-twin tests), the user supplies the training layout",
    )
    parser.add_argument("--raw-codebook", type=Path, help="the raw-answers file's codebook")
    fusion = parser.add_argument_group("P6.1.2 and P6.1.3 (the options that ask Claude)")
    fusion.add_argument("--raw-data", type=Path, help="the raw-answers training file")
    fusion.add_argument("--prompt", type=Path, help="P6.2.2's prompt file")
    args = parser.parse_args(list(argv))
    common = {
        "results": args.results,
        "data": args.data,
        "codebook": args.codebook,
        "folds": args.folds,
        "label_space": args.label_space,
        "out": args.out,
        "name": args.name or f"{args.pipeline}-{args.label_space}",
        "questionnaire": args.questionnaire,
        "raw_codebook": args.raw_codebook,
    }
    if args.questionnaire and not args.raw_codebook:
        parser.error("--questionnaire needs --raw-codebook (the answers' questions and types)")
    try:
        if args.pipeline == "P3":
            package = export_p3(**common)
        else:
            from va.export_fusion import CLAUDE_ID, VARIANTS, export_p6_1

            claude = CLAUDE_ID in VARIANTS[args.pipeline]
            if not (args.questionnaire and args.raw_codebook) or (
                claude and not (args.raw_data and args.prompt)
            ):
                parser.error(
                    f"{args.pipeline} needs --questionnaire and --raw-codebook"
                    + (", --raw-data and --prompt" if claude else "")
                )
            package = export_p6_1(
                args.pipeline,
                **common,
                raw_data=args.raw_data,
                prompt=args.prompt,
            )
    except (ExportError, PackageError, OSError, ValueError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 2
    from va.package import describe

    print(f"Package written to {package.folder}")
    print(describe(package))
    return 0
