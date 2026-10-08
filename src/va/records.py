"""The per-record table of a prompted arm's answers, for the run viewer.

This is record-level data: the narrative, the physician's cause, and what the model answered
about each record, with its reasoning. DATA_POLICY.md lets it onto the site for one reason and
under two conditions (docs/decisions.md, ``viewer-phmrc-records``): the data is public, so the
label space must be in :data:`va.folds.PUBLIC_LABEL_SPACES`, and the site build must ask for
the table (``va site build --records``). The table goes into its own encrypted file beside the
summaries, so ``data.enc`` stays aggregates only.

What each row holds, for every labelled record the run scored (each outer fold's test records
and the holdout): the record id, the narrative and its word count, site, sex and age, the fold
that scored it, the physician's cause, the model's top cause and the causes it listed with
probabilities (from the stored prediction set — the vector that was scored), whether the top or
any listed cause matches the physician, how the answer went (answered, cut off at the token
budget, an abstention with every probability zero, no narrative to ask about), whether it was
retried at the larger budget, and the model's rationale and reasoning from the answer cache.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np

from va.folds import PUBLIC_LABEL_SPACES, FoldAssignment
from va.ingest import Dataset
from va.llm import AnswerCache, CacheKey, Decoding, answer_mode, parse_answer
from va.report import prompted_record_path
from va.store import find_arm_runs, load_arm_run

#: The format of a records file, which the viewer page checks.
RECORDS_FORMAT = "va-records-1"

#: The arms whose answers the table can show: the prompted arms, on any model (``P5-<model>``,
#: ``P6.2.1-<model>``, ``P6.2.2-<model>``, ``P3.2-<model>``, and the untagged ids of earlier runs).
PROMPTED_PREFIXES = ("P5", "P6.2.1", "P6.2.2", "P3.2")


def is_prompted_arm(model_id: str) -> bool:
    return any(model_id == p or model_id.startswith(p + "-") for p in PROMPTED_PREFIXES)


#: How an answer went. The page filters on these words.
ANSWERED = "answered"
CUT_OFF = "cut off"
ABSTAINED = "abstained"
NO_NARRATIVE = "no narrative"
NOT_CACHED = "not in cache"

#: How the answer compares with the physician's cause.
TOP_MATCH = "top"
LISTED_MATCH = "listed"
MISS = "miss"


class RecordsError(ValueError):
    """The table cannot be built as asked."""


def check_records_allowed(dataset: Dataset) -> None:
    """Refuse the table for anything but a public label space."""
    if dataset.label_space.id not in PUBLIC_LABEL_SPACES:
        raise RecordsError(
            f"a per-record table leaves the machine only for a public label space "
            f"{sorted(PUBLIC_LABEL_SPACES)}; {dataset.label_space.id!r} is not one "
            "(DATA_POLICY.md)"
        )


def record_tables(
    results: str | Path,
    dataset: Dataset,
    assignment: FoldAssignment,
    *,
    cache: AnswerCache,
) -> dict[str, Any]:
    """The tables of every prompted-arm run stored under ``results`` for the fold file's scheme.

    Keyed by the run's config hash, which is how the page finds the table for the run it shows.
    """
    check_records_allowed(dataset)
    tables = {}
    for model_id, directory in sorted(find_arm_runs(results, assignment.hash).items()):
        if not is_prompted_arm(model_id) or prompted_record_path(directory) is None:
            continue
        table = record_table(directory, dataset, assignment, cache=cache)
        tables[table["config_hash"]] = table
    generated = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
    return {"format": RECORDS_FORMAT, "generated_at": generated, "runs": tables}


def record_table(
    directory: str | Path,
    dataset: Dataset,
    assignment: FoldAssignment,
    *,
    cache: AnswerCache,
) -> dict[str, Any]:
    """One stored prompted-arm run as rows, one per labelled record it scored."""
    check_records_allowed(dataset)
    directory = Path(directory)
    label_space = dataset.label_space
    run = load_arm_run(directory, label_space)
    record_path = prompted_record_path(directory)
    if record_path is None:
        raise RecordsError(f"{directory} holds no prompted arm's run record")
    log = json.loads(record_path.read_text(encoding="utf-8"))
    config = log.get("config") or {}
    # A fusion run's answers are keyed by the verbalisation rule each fit chose.
    rule_hashes = {
        rule["rule"]: rule["hash"] for rule in (config.get("verbalisation") or {}).get("rules", [])
    }
    chosen_by_fit = {fit.get("fold_id"): fit.get("chosen") for fit in log.get("fits") or []}
    decoding = Decoding(**(config.get("decoding") or {}))
    prompt_hash = (config.get("prompt") or {}).get("hash", "")
    by_id = {record.record_id: record for record in dataset.records}
    causes = label_space.causes
    # P3.2 never reads the narrative, so a record without one was still asked.
    reads_narrative = "narrative" in str(config.get("inputs") or "narrative")

    scored = [(f"outer-{k}", f"outer-{k}", predictions) for k, predictions in enumerate(run.outer)]
    if run.holdout is not None:
        scored.append(("holdout", "holdout-model", run.holdout))
    rows = []
    for fold_id, fit_id, predictions in scored:
        inputs_hash = rule_hashes.get(chosen_by_fit.get(fit_id) or "", "")
        for i, record_id in enumerate(predictions.record_ids):
            record = by_id.get(record_id)
            if record is None or record.physician_cause is None:
                continue
            key = CacheKey(
                model=str(config.get("model", "")),
                revision=config.get("revision"),
                prompt_hash=prompt_hash,
                schema_hash=str(config.get("schema_hash", "")),
                decoding=decoding,
                record_id=record_id,
                inputs_hash=inputs_hash,
                # A thinking run's answers are cached under their own key (CacheKey.mode),
                # and a hosted run's under its effort level too.
                mode=answer_mode(config.get("request_extra")),
            )
            row = _row(
                record,
                fold_id,
                predictions.probs[i],
                causes,
                cache.get(key),
                label_space,
                reads_narrative=reads_narrative,
            )
            if rule_hashes:
                row["rule"] = chosen_by_fit.get(fit_id)
            rows.append(row)
    rows.sort(key=lambda row: row["record_id"])
    return {
        "model_id": run.model_id,
        "config_hash": run.outer[0].provenance.config_hash,
        "fold_scheme_hash": run.fold_scheme_hash,
        "label_space": label_space.id,
        "rows": rows,
    }


def _row(
    record, fold_id, probs, causes, cached, label_space, *, reads_narrative: bool = True
) -> dict[str, Any]:
    narrative = (record.narrative or "").strip()
    listed = [
        {"cause": causes[j], "probability": round(float(probs[j]), 4)}
        for j in np.argsort(-probs, kind="stable")
        if probs[j] > 0
    ]
    uniform = bool(np.allclose(probs, 1.0 / len(label_space)))
    status, retried, rationale, reasoning = _answer_text(
        narrative if reads_narrative else "asked", cached, causes, uniform
    )
    if uniform:
        # A uniform vector is the fallback, not an answer: nothing is listed and nothing is
        # the model's cause, whatever argmax would say.
        listed, top, top_probability = [], None, None
    else:
        top, top_probability = listed[0]["cause"], listed[0]["probability"]
    truth = record.physician_cause
    if top == truth:
        match = TOP_MATCH
    elif any(item["cause"] == truth for item in listed):
        match = LISTED_MATCH
    else:
        match = MISS
    return {
        "record_id": record.record_id,
        "fold": fold_id,
        "site": record.site,
        "sex": record.sex,
        "age_years": record.age_years,
        "narrative": narrative,
        "narrative_words": len(narrative.split()),
        "physician_cause": truth,
        "model_cause": top,
        "top_probability": top_probability,
        "listed": listed,
        "match": match,
        "status": status,
        "retried": retried,
        "rationale": rationale,
        "reasoning": reasoning,
    }


def _answer_text(
    narrative: str, cached, causes, uniform: bool
) -> tuple[str, bool, str | None, str | None]:
    """How the answer went, and the model's words, from the cached replies."""
    if not narrative:
        return NO_NARRATIVE, False, None, None
    if cached is None or cached.final is None:
        return (ANSWERED if not uniform else NOT_CACHED), False, None, None
    final = cached.final
    retried = len(cached.replies) > 1
    content = final.get("content") or ""
    if final.get("finish_reason") == "length":
        return CUT_OFF, retried, None, None
    try:
        data = json.loads(content)
    except ValueError:
        data = {}
    rationale = data.get("rationale") if isinstance(data, dict) else None
    reasoning = data.get("reasoning") if isinstance(data, dict) else None
    if parse_answer(content, causes) is None:
        return ABSTAINED, retried, _text(rationale), _text(reasoning)
    return ANSWERED, retried, _text(rationale), _text(reasoning)


def _text(value: Any) -> str | None:
    return str(value) if isinstance(value, str) and value.strip() else None
