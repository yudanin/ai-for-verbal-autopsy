"""``va model export P6.1.2 | P6.1.3 | P6.1.6``: a P6.1 option as a checked package.

A P6.1 option combines stored arms with one combiner (``va/pipelines/p6_1_fusion.py``). The
export handles the options whose parts the tool can run (:data:`VARIANTS`): P3 (XGBoost on the
coded questionnaire), P4.1 (e5 narrative embeddings with a classifier) and P6.2.2 (Claude Opus
5.5 on the raw questionnaire and the narrative). Which parts an option has is read from its stored
run and must equal the list here.

Every part is the stored run's final model (``holdout-model``), refitted exactly as the harness
fitted it, or, for P6.2.2, pinned exactly as it was run. The combiner is the one the stored run
chose: a trained model, or soft voting (the mean of the inputs, nothing fitted). The release test:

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
combiner, for the parts the option has. e5 gives vectors that differ in the last bits from the
stored ones (about 2e-7; batches pad differently), so this part reports the largest probability
difference and how many top causes differ, and requires both within
:data:`END_TO_END_TOLERANCE` and :data:`END_TO_END_TOP_CHANGES`.

Nothing is written unless every part passes. Nothing is scored or chosen on the holdout records:
they are only compared with predictions already stored. No Claude call is made. The card's
correctness and CSMF accuracy are the stored run's pooled outer folds (``outer_metrics``).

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
    outer_metrics,
    training_upload,
    upload_for,
)
from va.folds import read_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.narrative_words import MIN_CONTENT_WORDS, RULE, content_word_count, nltk_version
from va.package import Column, InputFile, Package, file_sha256, write_package
from va.paths import refuse_inside_repository
from va.pipelines.base import SELECTION_FOLDS, FitContext
from va.store import arm_run, find_arm_runs, load_arm_run
from va.worker import load_output, run_pipeline

#: The largest probability difference part 2 allows, and how many top causes may differ (D19).
END_TO_END_TOLERANCE = 1e-4
END_TO_END_TOP_CHANGES = 0

P3_ID, P41_ID, CLAUDE_ID = "P3", "P4.1", "P6.2.2-claude-opus-5-5"
#: The P6.1 options this export handles, each with its stored inputs in the run's order.
VARIANTS: dict[str, tuple[str, ...]] = {
    "P6.1.2": (P3_ID, CLAUDE_ID),
    "P6.1.3": (P3_ID, P41_ID, CLAUDE_ID),
    "P6.1.6": (P3_ID, P41_ID),
}
#: Each input's component id in the package, its name in the model's title, and its plain name
#: in the explanation of a death.
COMPONENT = {P3_ID: "p3", P41_ID: "p4_1", CLAUDE_ID: "p6_2_2"}
TITLE_NAME = {P3_ID: "questionnaire XGBoost", P41_ID: "narrative e5", CLAUDE_ID: "Claude Opus 5.5"}
PART_NAME = {
    P3_ID: "Questionnaire XGBoost",
    P41_ID: "Narrative e5 + logistic regression",
    CLAUDE_ID: "Claude Opus 5.5 prompt",
}
#: How the model's title names its combiner, by family.
COMBINER_TITLE = {
    "soft_vote": "Average of",
    "logistic": "Logistic regression combining",
    "random_forest": "Random forest combining",
    "xgboost": "XGBoost combining",
    "mlp": "Neural network combining",
}


def model_title(family: str, inputs: Sequence[str]) -> str:
    """The model's name on the cards: its combiner and its parts ("Average of questionnaire
    XGBoost and narrative e5")."""
    names = [TITLE_NAME[i] for i in inputs]
    parts = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"{COMBINER_TITLE[family]} {parts}"


#: Each input's method, as the card's description names it.
METHOD = {
    P3_ID: "XGBoost on the coded questionnaire answers",
    P41_ID: "logistic regression on e5-large-v2 embeddings of the narrative",
    CLAUDE_ID: (
        "Claude Opus 5.5, which gets the questionnaire answers and the narrative in one prompt"
    ),
}
#: What each input reads and which model it is, for the model card's table of parts.
PART_DETAIL = {
    P3_ID: {"reads": "The coded questionnaire answers, sex and age", "model": "XGBoost"},
    P41_ID: {"reads": "The narrative", "model": "e5-large-v2 embeddings + logistic regression"},
    CLAUDE_ID: {
        "reads": "The questionnaire answers and the narrative, in one prompt",
        "model": "Claude Opus 5.5",
    },
}
COUNT_WORD = {2: "two", 3: "three"}
#: The description's last sentences: where the model runs, and the e5 download.
ONLINE = (
    "Sends each record to Anthropic: needs the internet and your Anthropic key; "
    "about 2–4 cents a death."
)
OFFLINE = "Runs on this computer, so no records leave it and there is no cost."
E5_DOWNLOAD = "The first run downloads the e5 model (1.3 GB) once."


def model_short_title(inputs: Sequence[str]) -> str:
    """The card's title: how many models it fuses, and whether it needs the internet
    ("Two-model fusion, offline")."""
    where = "online" if CLAUDE_ID in inputs else "offline"
    return f"{COUNT_WORD[len(inputs)].capitalize()}-model fusion, {where}"


def model_subtitle(family: str, inputs: Sequence[str]) -> str:
    """The card's description: each part's method, how they are combined, and what the model
    needs."""
    methods = [METHOD[i] for i in inputs]
    joined = ", ".join(methods[:-1]) + ", and " + methods[-1]
    n = COUNT_WORD[len(inputs)]
    if family == "soft_vote":
        averaged = f"The tool averages the {n} models' cause probabilities."
        text = f"{joined[0].upper()}{joined[1:]}. {averaged}"
    else:
        combiner = COMBINER_TITLE[family].removesuffix(" combining")
        text = f"{combiner} combines {n} models: {joined}."
    text += " " + (ONLINE if CLAUDE_ID in inputs else OFFLINE)
    if P41_ID in inputs:
        text += " " + E5_DOWNLOAD
    return text


def combination_text(family: str, n_inputs: int) -> str:
    """How the parts are combined, for the model card."""
    n = COUNT_WORD[n_inputs]
    if family == "soft_vote":
        return f"The average of the {n} models' cause probabilities (soft vote)."
    combiner = COMBINER_TITLE[family].removesuffix(" combining")
    return f"{combiner} on the {n} models' cause probabilities."


def fold_choices(selection_log: dict[str, Any]) -> dict[str, Any]:
    """Which combiner family the selection rule chose in each outer fold, against the final
    model's: the card's figures pool the outer folds, so they describe these choices."""
    fits = {fit["fold_id"]: fit["chosen"]["family"] for fit in selection_log["fits"]}
    final = fits.pop(HOLDOUT_MODEL_FIT)
    outer = [fits[k] for k in sorted(fits)]
    return {
        "final": final,
        "outer_folds": len(outer),
        "same_as_final": sum(f == final for f in outer),
        "others": {f: outer.count(f) for f in sorted(set(outer)) if f != final},
    }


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


def content_words_check(data: Path, train: Sequence[str]) -> dict[str, Any]:
    """R3's counter on every training narrative: the rule admitted them all, so none may fall
    below the minimum here. One that does means the counter is not the training rule."""
    wanted = set(train)
    with data.open(encoding="utf-8", newline="") as handle:
        counts = [
            content_word_count(row["narrative"])
            for row in csv.DictReader(handle)
            if row["sid"] in wanted
        ]
    below = sum(1 for n in counts if n < MIN_CONTENT_WORDS)
    if len(counts) != len(wanted):
        raise ExportError(f"{data} does not hold every training narrative")
    if below:
        raise ExportError(
            f"{below} training narratives have fewer than {MIN_CONTENT_WORDS} content words: "
            "the counter is not the rule that admitted them"
        )
    return {
        "rule": RULE,
        "minimum": MIN_CONTENT_WORDS,
        "nltk": nltk_version(),
        "records": len(counts),
        "below_minimum": below,
    }


def export_p6_1(
    pipeline: str,
    *,
    results: Path,
    data: Path,
    codebook: Path,
    raw_data: Path | None,
    raw_codebook: Path,
    prompt: Path | None,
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
    from va.pipelines.p6_1_fusion import SOFT_VOTE, FusionInput, LearnedFusion
    from va.select_a6 import comparator_constraints

    if pipeline not in VARIANTS:
        raise ExportError(f"{pipeline} is not one of the P6.1 options this export handles")
    expected = list(VARIANTS[pipeline])
    claude, narrative_model = CLAUDE_ID in expected, P41_ID in expected
    if claude and (raw_data is None or prompt is None):
        raise ExportError(f"{pipeline} asks Claude, so it needs the raw answers and the prompt")
    FUSION = pipeline
    final_id = pipeline.lower().replace(".", "_")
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
        raise ExportError(f"P3's configuration differs from the one {FUSION} was trained on")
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
        parts: dict[str, Any] = {P3_ID: p3_component}
        p41_candidate = None
        if narrative_model:
            cache = EmbeddingCache()
            e5 = E5Embedder()
            p41_ref = FrozenEmbeddingClassifier(space, embedder=e5, cache=cache)
            if p41_ref.config_hash != input_runs["P4.1"]:
                raise ExportError(
                    f"P4.1's configuration differs from the one {FUSION} was trained on"
                )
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
            parts[P41_ID] = p41_component

        # 1c. P6.2.2: pinned, not refitted.
        rule = None
        if claude:
            p622_log = json.loads((runs[CLAUDE_ID] / "selection.json").read_text(encoding="utf-8"))
            rule = next(f for f in p622_log["fits"] if f.get("fold_id") == HOLDOUT_MODEL_FIT)
            p622_component = hosted.write_p6_2_2(
                p622_log["config"],
                rule["chosen"]["name"],
                config_hash=input_runs[CLAUDE_ID],
                prompt=prompt,
                codebook=raw_codebook,
                folder=staging,
                component_id="p6_2_2",
            )
            parts[CLAUDE_ID] = p622_component

        # 1d. The combiner, on the inputs' stored predictions.
        inputs = [FusionInput(m, input_runs[m], loaded[m]) for m in expected]
        constraints = comparator_constraints(results, dataset, assignment)
        fusion_ref = LearnedFusion(space, name=FUSION, inputs=inputs)
        if fusion_ref.config_hash != fusion_dir.parent.name:
            raise ExportError(f"{FUSION}'s configuration differs from the stored run's")
        # Soft voting is not in the trained candidates' list; it fits nothing.
        soft = _stored_choice(fusion_dir) == SOFT_VOTE.as_dict()
        fusion_candidate = SOFT_VOTE if soft else _candidate(fusion_ref, fusion_dir)
        say(f"refitting the {FUSION} combiner ({fusion_candidate.name})")
        fusion = LearnedFusion(
            space,
            name=FUSION,
            inputs=inputs,
            constraints=constraints,
            candidates=() if soft else (fusion_candidate,),
            soft_vote=soft,
        )
        fusion.fit(dataset.subset(train), labels, context=context)
        fusion.config_hash = fusion_ref.config_hash
        if fusion.chosen is None or fusion.chosen.name != fusion_candidate.name:
            raise ExportError(f"{FUSION}: the refit chose another combiner than the stored run")
        fused = fusion.predict(holdout, stage=Stage.HOLDOUT).probs
        stored_fusion_run = load_arm_run(fusion_dir, space)
        checks[FUSION] = _check(f"{FUSION} combiner", fused, stored_fusion_run.holdout.probs, say)
        combiner_component = combiner.write_fusion(
            fusion, staging, final_id, tuple(COMPONENT[m] for m in expected)
        )

        main_spec = main_input(
            data,
            codebook,
            train,
            narrative_read=True,
            # P6.2.2's prompt names the site; no other part reads it.
            site_read=claude,
            min_content_words=MIN_CONTENT_WORDS,
        )
        content_words = content_words_check(data, train)
        say(
            f"content words (R3): {content_words['records']} training narratives, "
            f"{content_words['below_minimum']} below {MIN_CONTENT_WORDS}"
        )
        specs = (main_spec, raw_input(raw_data, raw_codebook, train)) if claude else (main_spec,)
        upload, derivation = upload_for(
            questionnaire=questionnaire,
            data=data,
            raw_data=raw_data if claude else None,
            raw_codebook=raw_codebook,
            inputs=specs,
            read_inputs={spec.id for spec in specs},
            train=train,
            progress=say,
        )
        components = [parts[P3_ID]]
        if narrative_model:
            components += [e5_component, parts[P41_ID]]
        if claude:
            components.append(parts[CLAUDE_ID])
        components.append(combiner_component)
        candidates_used = {"P3": p3_candidate.name, "combiner": fusion_candidate.name}
        if p41_candidate is not None:
            candidates_used["P4.1"] = p41_candidate.name
        if rule is not None:
            candidates_used["P6.2.2 rule"] = rule["chosen"]["name"]
        settings = {P3_ID: p3_candidate.name}
        if p41_candidate is not None:
            settings[P41_ID] = p41_candidate.name
        if rule is not None:
            settings[CLAUDE_ID] = f"rule {rule['chosen']['name']}"
        arguments = dict(
            name=name,
            pipeline=FUSION,
            label_space=space,
            inputs=specs,
            upload=upload,
            components=tuple(components),
            final=final_id,
            abstention={"rule": "anchor-0.4", "threshold": 0.4},
            card={
                "title": model_short_title(expected),
                "subtitle": model_subtitle(fusion_candidate.family, expected),
                "method": model_title(fusion_candidate.family, expected),
                "metrics": outer_metrics(stored_fusion_run, dataset.truth, space),
                "part_names": {COMPONENT[m]: PART_NAME[m] for m in expected},
                "parts": [{**PART_DETAIL[m], "setting": settings[m]} for m in expected],
                "combination": {
                    "text": combination_text(fusion_candidate.family, len(expected)),
                    "setting": fusion_candidate.name,
                    "folds": fold_choices(log),
                },
                "description": f"{FUSION}: " + model_title(fusion_candidate.family, expected) + ".",
                "candidates": candidates_used,
                "intended_use": (
                    "Mortality surveillance and research on adult PHMRC-format verbal autopsies; "
                    "not the certification of an individual death."
                    + (
                        " Sends each record to Anthropic: only for data whose owner allows it."
                        if claude
                        else ""
                    )
                ),
            },
            requirements=(
                {
                    "internet": True,
                    "hosted_service": "Anthropic (Claude Opus 5.5), with the user's own key",
                    "gpu": False,
                    "memory_gb": 6 if narrative_model else 2,
                }
                if claude
                else {"internet": False, "gpu": False, "memory_gb": 6 if narrative_model else 2}
            ),
            provenance={
                "run": f"{FUSION}/{fusion_dir.parent.name}/{assignment.hash}",
                "inputs": input_runs,
                "fold_scheme_hash": assignment.hash,
                "label_space_hash": space.hash,
                "data_sha256": file_sha256(data),
                "codebook_sha256": file_sha256(codebook),
                **(
                    {"raw_data_sha256": file_sha256(raw_data)}
                    if claude and raw_data is not None
                    else {}
                ),
                "raw_codebook_sha256": file_sha256(raw_codebook),
                "questionnaire_sha256": file_sha256(questionnaire),
                "derivation_check": derivation,
                "content_words_check": content_words,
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
            substitutes = {}
            if claude:
                stored_ids = list(loaded[CLAUDE_ID].holdout.record_ids)
                keep = [stored_ids.index(r) for r in report.accepted]
                stored_answers = check_dir / "p6_2_2.stored.npz"
                with stored_answers.open("xb") as handle:
                    np.savez(
                        handle,
                        record_ids=np.asarray(report.accepted),
                        probs=loaded[CLAUDE_ID].holdout.probs[keep],
                    )
                substitutes["p6_2_2"] = stored_answers
            final = run_pipeline(
                package,
                files,
                check_dir / "run",
                cache=hub,
                substitutes=substitutes,
                progress=say,
            )
            p41_out = load_output(check_dir / "run" / "p4_1.npz") if narrative_model else None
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
        stored_position = {r: i for i, r in enumerate(holdout_ids)}
        rows = [stored_position[r] for r in compared]
        stored_fusion = stored_fusion_run.holdout.probs[rows]
        difference = float(np.max(np.abs(end_to_end - stored_fusion)))
        changed = int(np.sum(end_to_end.argmax(axis=1) != stored_fusion.argmax(axis=1)))
        vector_difference = None
        if p41_out is not None:
            p41_position = {r: i for i, r in enumerate(p41_out["record_ids"])}
            p41_live = p41_out["probs"][[p41_position[r] for r in compared]]
            vector_difference = float(np.max(np.abs(p41_live - loaded[P41_ID].holdout.probs[rows])))
        alone = "" if vector_difference is None else f" (P4.1 alone {vector_difference:.3g})"
        say(
            f"end to end: largest difference {difference:.3g}{alone},"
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
            **({} if vector_difference is None else {"p4_1_largest_difference": vector_difference}),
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
