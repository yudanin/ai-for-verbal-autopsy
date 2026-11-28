"""``va model export P6.1.3``: learned fusion of P3, P4.1 and P6.2.2 (Claude) as a checked package.

Every part is the stored run's final model (``holdout-model``), refitted exactly as the harness
fitted it, or, for P6.2.2, pinned exactly as it was run. The release test has two parts:

**1. Refits, exact.** P3, P4.1 and the combiner are each refitted (restricted to the candidate the
stored run chose, with the same records, selection folds and seeds) and each must reproduce its
own run's stored holdout predictions to :data:`va.export.TOLERANCE`, every top cause the same.
P4.1 reads the stored e5 vectors here, and the combiner its inputs' stored predictions, so these
are exact. P6.2.2 has nothing to refit: its prompt, schema and rule hashes, rebuilt from the
package's own files, must equal the run's.

**0. Derivation, exact.** Every record of both training files is derived from its row in the
user's one-file layout and compared cell by cell (``va/export.py``, ``upload_for``).

**2. End to end, within a tolerance.** The holdout records go through the package as a user's
records would: written as the one file the user fills in, checked and derived, then P3 from its
saved estimator, the narratives through the live e5 embedder (the weights checked by hash) and
P4.1's saved classifier, P6.2.2's stored holdout answers (no call is made), and the saved
combiner. e5 gives vectors that differ in the last bits from the stored ones (about 2e-7;
batches pad differently), so this part reports the largest probability difference and how many
top causes differ, and requires both within :data:`END_TO_END_TOLERANCE` and
:data:`END_TO_END_TOP_CHANGES`.

Nothing is written unless every part passes. Nothing is scored or chosen on the holdout records:
they are only compared with predictions already stored. No Claude call is made.

Process order: XGBoost (P3) is refitted and used before anything imports torch, which skops and
the embedder do (``va/classifiers.py``).
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from va.contract import Stage
from va.cv import HOLDOUT_MODEL_FIT, check_fold_file
from va.export import (
    TOLERANCE,
    ExportError,
    _code_commit,
    _read_csv,
    _stored_choice,
    main_input,
    training_upload,
    upload_for,
)
from va.folds import read_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.package import Column, InputFile, Package, file_sha256, write_package
from va.paths import refuse_inside_repository
from va.pipelines.base import SELECTION_FOLDS, FitContext
from va.store import arm_run, find_arm_runs, load_arm_run
from va.worker import load_output, run_pipeline

#: The largest probability difference part 2 allows, and how many top causes may differ.
#: Proposed defaults, pending Michael's decision.
END_TO_END_TOLERANCE = 1e-4
END_TO_END_TOP_CHANGES = 0
FUSION = "P6.1.3"


def _check(name: str, refit: np.ndarray, stored: np.ndarray, say) -> dict[str, Any]:
    difference = float(np.max(np.abs(refit - stored)))
    changed = int(np.sum(refit.argmax(axis=1) != stored.argmax(axis=1)))
    say(f"{name}: largest difference {difference:.3g}, top cause changed for {changed} records")
    if difference > TOLERANCE or changed:
        raise ExportError(
            f"{name}'s refit does not reproduce its stored holdout predictions (largest "
            f"difference {difference:.3g}, {changed} top causes changed); nothing was written"
        )
    return {"records": len(refit), "largest_difference": difference, "top_cause_changed": changed}


def _candidate(reference: Any, run_dir: Path) -> Any:
    chosen = _stored_choice(run_dir)
    matches = [c for c in reference.candidates if c.as_dict() == chosen]
    if len(matches) != 1:
        raise ExportError(
            f"{run_dir}: the chosen candidate {chosen.get('name')} is not in the list"
        )
    return matches[0]


def raw_input(data: Path, codebook: Path, training_ids: Sequence[str]) -> InputFile:
    """The raw-answers file's specification, from the training file and its codebook (D11)."""
    header, rows = _read_csv(data)
    _, book = _read_csv(codebook)
    if header != ["sid", *[row["variable"] for row in book]]:
        raise ExportError(f"{data} does not have sid and then {codebook}'s questions in order")
    wanted = set(training_ids)
    training = [row for row in rows if row["sid"] in wanted]
    if len(training) != len(wanted):
        raise ExportError(f"{data} does not hold every training record exactly once")
    specs = [Column("sid", "id", read=False, question="PHMRC newid (the same as the main file)")]
    for entry in book:
        name, question, unit = entry["variable"], entry["question"], entry.get("unit", "")
        seen = {row[name].strip() for row in training}
        values = sorted(v for v in seen if v)
        blank = "" in seen
        if entry["type"] in ("yes/no", "category"):
            spec = Column(name, "category", allowed=tuple(values), blank=blank, question=question)
        elif entry["type"] == "number":
            numbers = [float(v) for v in values]
            span = (min(numbers), max(numbers)) if numbers else None
            spec = Column(name, "number", range=span, blank=blank, question=question, unit=unit)
        elif entry["type"] == "text":
            spec = Column(name, "text", question=question)
        else:
            raise ExportError(f"{name}: raw codebook type {entry['type']!r} has no column rule")
        specs.append(spec)
    return InputFile(
        id="raw",
        template="raw_template.csv",
        description=(
            "The same deaths, with the questionnaire's answers as the family gave them, in the "
            f"exact layout of the training file ({data.name})."
        ),
        columns=tuple(specs),
    )


def export_p6_1_3(
    *,
    results: Path,
    data: Path,
    codebook: Path,
    raw_data: Path,
    raw_codebook: Path,
    prompt: Path,
    folds: Path,
    label_space: str,
    out: Path,
    name: str,
    questionnaire: Path,
    progress=print,
) -> Package:
    from va.adapters import classifier, combiner, embedder, hosted
    from va.embeddings import E5Embedder, EmbeddingCache
    from va.pipelines.p3_structured import StructuredSupervised
    from va.pipelines.p4_1_embedding import FrozenEmbeddingClassifier
    from va.pipelines.p6_1_fusion import FusionInput, LearnedFusion
    from va.select_a6 import comparator_constraints

    say = progress
    out = refuse_inside_repository(out, "A model package")
    if out.exists():
        raise ExportError(f"{out} exists; export into a new folder")
    # Built here, renamed to ``out`` only after both parts of the check pass.
    staging = out.with_name(out.name + ".partial")
    if staging.exists():
        raise ExportError(f"{staging} is left from an earlier export; remove it first")
    # The pinned e5 files, where the harness downloaded them (``va embed download``).
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    space = get_label_space(label_space)
    dataset = load_dataset(data, space, codebook=codebook)
    assignment = read_folds(folds)
    check_fold_file(assignment, dataset)
    stored = find_arm_runs(results, assignment.hash)
    train = tuple(row.record_id for row in assignment.rows if not row.holdout)
    selection = tuple(
        (assignment.outer_train(k), assignment.outer_test(k))
        for k in range(assignment.config.n_outer)
    )
    context = FitContext(fold_id=HOLDOUT_MODEL_FIT, seed=0, extras={SELECTION_FOLDS: selection})
    labels = [dataset.truth[r] for r in train]

    fusion_dir = arm_run(stored, FUSION)
    if fusion_dir is None:
        raise ExportError(f"no stored {FUSION} run under {results}")
    log = json.loads((fusion_dir / "selection.json").read_text(encoding="utf-8"))
    input_runs = {i["model_id"]: i["config_hash"] for i in log["config"]["inputs"]}
    expected = ["P3", "P4.1", "P6.2.2-claude-opus-5-5"]
    if list(input_runs) != expected:
        raise ExportError(f"{FUSION} combines {list(input_runs)}; this export expects {expected}")
    runs = {
        model_id: arm_run(stored, model_id, config_hash)
        for model_id, config_hash in input_runs.items()
    }
    missing = [m for m, d in runs.items() if d is None]
    if missing:
        raise ExportError(f"the stored runs of {missing} are not under {results}")
    loaded = {m: load_arm_run(d, space) for m, d in runs.items()}
    holdout_ids = loaded["P3"].holdout.record_ids
    holdout = dataset.subset(holdout_ids).blind()
    checks: dict[str, Any] = {}

    # 1a. P3: XGBoost, refitted and used before anything imports torch.
    p3_ref = StructuredSupervised(space)
    if p3_ref.config_hash != input_runs["P3"]:
        raise ExportError("P3's configuration differs from the one P6.1.3 was trained on")
    p3_candidate = _candidate(p3_ref, runs["P3"])
    say(f"refitting P3 ({p3_candidate.name}) on {len(train)} records")
    p3 = StructuredSupervised(space, candidates=(p3_candidate,))
    p3.fit(dataset.subset(train), labels, context=context)
    p3.config_hash = p3_ref.config_hash
    p3_holdout = p3.predict(holdout, stage=Stage.PREDICT).probs
    checks["P3"] = _check("P3", p3_holdout, loaded["P3"].holdout.probs, say)
    staging.mkdir(parents=True, mode=0o700)
    try:
        p3_component = classifier.write_p3(p3, dataset.questions, staging, "p3")

        # 1b. P4.1 on the stored e5 vectors.
        cache = EmbeddingCache()
        e5 = E5Embedder()
        p41_ref = FrozenEmbeddingClassifier(space, embedder=e5, cache=cache)
        if p41_ref.config_hash != input_runs["P4.1"]:
            raise ExportError("P4.1's configuration differs from the one P6.1.3 was trained on")
        p41_candidate = _candidate(p41_ref, runs["P4.1"])
        say(f"refitting P4.1 ({p41_candidate.name}) on the stored e5 vectors")
        p41 = FrozenEmbeddingClassifier(
            space, embedder=e5, cache=cache, candidates=(p41_candidate,)
        )
        p41.fit(dataset.subset(train), labels, context=context)
        p41.config_hash = p41_ref.config_hash
        p41_holdout = p41.predict(holdout, stage=Stage.PREDICT).probs
        checks["P4.1"] = _check("P4.1", p41_holdout, loaded["P4.1"].holdout.probs, say)
        e5_component = embedder.write_e5(
            "p4_1_embedder",
            embedder.snapshot_folder(
                embedder.Component("e5", "embedder", settings={"spec": asdict(e5.spec)}), hub
            ),
        )
        p41_component = classifier.write_p4_1(p41, staging, "p4_1", "p4_1_embedder")

        # 1c. P6.2.2: pinned, not refitted.
        p622_id = "P6.2.2-claude-opus-5-5"
        p622_log = json.loads((runs[p622_id] / "selection.json").read_text(encoding="utf-8"))
        rule = next(f for f in p622_log["fits"] if f.get("fold_id") == HOLDOUT_MODEL_FIT)
        p622_component = hosted.write_p6_2_2(
            p622_log["config"],
            rule["chosen"]["name"],
            config_hash=input_runs[p622_id],
            prompt=prompt,
            codebook=raw_codebook,
            folder=staging,
            component_id="p6_2_2",
        )

        # 1d. The combiner, on the inputs' stored predictions.
        inputs = [FusionInput(m, input_runs[m], loaded[m]) for m in expected]
        constraints = comparator_constraints(results, dataset, assignment)
        fusion_ref = LearnedFusion(space, name=FUSION, inputs=inputs)
        if fusion_ref.config_hash != fusion_dir.parent.name:
            raise ExportError(f"{FUSION}'s configuration differs from the stored run's")
        fusion_candidate = _candidate(fusion_ref, fusion_dir)
        say(f"refitting the {FUSION} combiner ({fusion_candidate.name})")
        fusion = LearnedFusion(
            space,
            name=FUSION,
            inputs=inputs,
            constraints=constraints,
            candidates=(fusion_candidate,),
            soft_vote=False,
        )
        fusion.fit(dataset.subset(train), labels, context=context)
        fusion.config_hash = fusion_ref.config_hash
        fused = fusion.predict(holdout, stage=Stage.HOLDOUT).probs
        fusion_run = load_arm_run(fusion_dir, space)
        checks[FUSION] = _check(f"{FUSION} combiner", fused, fusion_run.holdout.probs, say)
        combiner_component = combiner.write_fusion(
            fusion, staging, "p6_1_3", ("p3", "p4_1", "p6_2_2")
        )

        main_spec = main_input(
            data, codebook, train, narrative_read=True, site_read=True, min_content_words=0
        )
        raw_spec = raw_input(raw_data, raw_codebook, train)
        upload, derivation = upload_for(
            questionnaire=questionnaire,
            data=data,
            raw_data=raw_data,
            raw_codebook=raw_codebook,
            inputs=(main_spec, raw_spec),
            read_inputs={"main", "raw"},
            train=train,
            progress=say,
        )
        arguments = dict(
            name=name,
            pipeline=FUSION,
            label_space=space,
            inputs=(main_spec, raw_spec),
            upload=upload,
            components=(
                p3_component,
                e5_component,
                p41_component,
                p622_component,
                combiner_component,
            ),
            final="p6_1_3",
            abstention={"rule": "anchor-0.4", "threshold": 0.4},
            card={
                "title": "Enhanced",
                "part_names": {
                    "p3": "Questionnaire XGBoost",
                    "p4_1": "Narrative e5 + logistic regression",
                    "p6_2_2": "Claude Opus 5.5 prompt",
                },
                "subtitle": (
                    "Reads the questionnaire and the narrative, and asks Claude. Needs the "
                    "internet and your Anthropic key; about 2-4 cents a death."
                ),
                "description": (
                    "P6.1.3: learned fusion of P3 (XGBoost on the coded questionnaire), P4.1 "
                    "(e5-large-v2 narrative embeddings with a classifier) and P6.2.2 (Claude Opus "
                    "5.5 reading the raw questionnaire and the narrative)."
                ),
                "candidates": {
                    "P3": p3_candidate.name,
                    "P4.1": p41_candidate.name,
                    "P6.2.2 rule": rule["chosen"]["name"],
                    "combiner": fusion_candidate.name,
                },
                "intended_use": (
                    "Mortality surveillance and research on adult PHMRC-format verbal autopsies; "
                    "not the certification of an individual death. Sends each record to "
                    "Anthropic: only for data whose owner allows it."
                ),
            },
            requirements={
                "internet": True,
                "hosted_service": "Anthropic (Claude Opus 5.5), with the user's own key",
                "gpu": False,
                "memory_gb": 6,
            },
            provenance={
                "run": f"{FUSION}/{fusion_dir.parent.name}/{assignment.hash}",
                "inputs": input_runs,
                "fold_scheme_hash": assignment.hash,
                "label_space_hash": space.hash,
                "data_sha256": file_sha256(data),
                "codebook_sha256": file_sha256(codebook),
                "raw_data_sha256": file_sha256(raw_data),
                "raw_codebook_sha256": file_sha256(raw_codebook),
                "questionnaire_sha256": file_sha256(questionnaire),
                "derivation_check": derivation,
                "folds_sha256": file_sha256(folds),
                "training_records": len(train),
                "holdout_check": checks,
                "code": _code_commit(),
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
        )
        package = write_package(staging, **arguments)

        # 2. End to end, through the package's own components, each in its own process.
        say("end-to-end check: the holdout records through the package, one process each")
        check_dir = out.with_name(out.name + ".check")
        if check_dir.exists():
            raise ExportError(f"{check_dir} is left from an earlier export; remove it first")
        check_dir.mkdir(mode=0o700)
        try:
            from va.checks import check_inputs, write_accepted

            # The holdout deaths as a user's one file, then checked and derived as a run would.
            wanted = set(holdout_ids)
            user_file = check_dir / "main.csv"
            with user_file.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=list(package.upload.header), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(
                    r for r in training_upload(questionnaire, data) if r["sid"] in wanted
                )
            report = check_inputs(package, {"main": user_file})
            if report.refused or not report.accepted:
                raise ExportError(
                    f"the holdout records as a user's file are refused: "
                    f"{[r for f in report.files for r in f.refused]}"
                )
            # A holdout death with a value no training death had is excluded, as a user's would
            # be (D11); the others are compared.
            excluded = {"records": len(report.excluded), **dict(report.reason_counts())}
            say(f"input checks: {len(report.accepted)} pass, {len(report.excluded)} excluded")
            files = write_accepted(package, {"main": user_file}, report, check_dir / "checked")
            # Claude's stored answers for the deaths that passed the checks, in their order.
            stored_ids = list(loaded[p622_id].holdout.record_ids)
            keep = [stored_ids.index(r) for r in report.accepted]
            stored_answers = check_dir / "p6_2_2.stored.npz"
            with stored_answers.open("xb") as handle:
                np.savez(
                    handle,
                    record_ids=np.asarray(report.accepted),
                    probs=loaded[p622_id].holdout.probs[keep],
                )
            final = run_pipeline(
                package,
                files,
                check_dir / "run",
                cache=hub,
                substitutes={"p6_2_2": stored_answers},
                progress=say,
            )
            p41_out = load_output(check_dir / "run" / "p4_1.npz")
        finally:
            for path in sorted(check_dir.rglob("*"), reverse=True):
                path.unlink() if path.is_file() else path.rmdir()
            check_dir.rmdir()
        compared = [r for r in holdout_ids if r in set(report.accepted)]
        if sorted(final["record_ids"]) != sorted(compared):
            raise ExportError("the end-to-end run predicted other records than the checked ones")
        # The check files follow the data file's order; compare record by record.
        position = {r: i for i, r in enumerate(final["record_ids"])}
        end_to_end = final["probs"][[position[r] for r in compared]]
        p41_position = {r: i for i, r in enumerate(p41_out["record_ids"])}
        p41_live = p41_out["probs"][[p41_position[r] for r in compared]]
        stored_position = {r: i for i, r in enumerate(holdout_ids)}
        rows = [stored_position[r] for r in compared]
        stored_fusion = fusion_run.holdout.probs[rows]
        difference = float(np.max(np.abs(end_to_end - stored_fusion)))
        changed = int(np.sum(end_to_end.argmax(axis=1) != stored_fusion.argmax(axis=1)))
        vector_difference = float(np.max(np.abs(p41_live - loaded["P4.1"].holdout.probs[rows])))
        say(
            f"end to end: largest difference {difference:.3g} (P4.1 alone {vector_difference:.3g}),"
            f" top cause changed for {changed} of {len(compared)} records"
        )
        if difference > END_TO_END_TOLERANCE or changed > END_TO_END_TOP_CHANGES:
            raise ExportError(
                f"end to end, the package differs from the stored run by up to {difference:.3g} "
                f"({changed} top causes changed), beyond the limits {END_TO_END_TOLERANCE} and "
                f"{END_TO_END_TOP_CHANGES}; nothing was kept"
            )
        record = {
            "records": len(compared),
            "excluded_by_input_checks": excluded,
            "largest_difference": difference,
            "p4_1_largest_difference": vector_difference,
            "top_cause_changed": changed,
            "tolerance": END_TO_END_TOLERANCE,
            "top_changes_allowed": END_TO_END_TOP_CHANGES,
        }
        # The manifest is written again with the end-to-end result in its provenance.
        (staging / "package.yaml").unlink()
        arguments["provenance"] = {**arguments["provenance"], "end_to_end_check": record}
        write_package(staging, **arguments)
    except Exception:
        for path in sorted(staging.rglob("*"), reverse=True):
            path.unlink() if path.is_file() or path.is_symlink() else path.rmdir()
        staging.rmdir()
        raise
    staging.rename(out)
    from va.package import load_package

    return load_package(out)
