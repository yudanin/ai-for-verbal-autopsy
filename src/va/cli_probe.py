"""``va probe completion | recall``: the memorization probes (:mod:`va.probes`).

Each command asks one model and writes one JSON file outside the repository: the settings, the
counts, the paired difference with its 95% bootstrap interval, and the per-record rows. The rows
are record-level data (a continuation reproduces a narrative), so the output folder is refused
inside a repository, like the answer cache. The terminal gets aggregates only.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable
from pathlib import Path

from va.cli_llm import BATCH_CONCURRENCY, BATCH_JOURNAL, DEFAULT_CONCURRENCY, HOSTED_CONCURRENCY
from va.cv import RunError, check_fold_file
from va.folds import read_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.llm import (
    DEFAULT_CACHE_DIR,
    EFFORT_LEVELS,
    HOSTED_MODELS,
    MODELS,
    AnswerCache,
    Decoding,
    LLMError,
    answer_mode,
    anthropic_backend_from_env,
    backend_from_env,
)
from va.paths import InsideRepositoryError, refuse_inside_repository
from va.probes import (
    COMPLETION_RECORDS,
    RECALL_RECORDS,
    RECALL_VARIANTS,
    ProbeError,
    ProbeModel,
    run_completion,
    run_recall,
)

#: A served model's token budget per probe: a continuation is scored on its first 1.5 × the
#: narrative's second half (va.probes.SCORED_SHARE), and the longest second halves run to a few
#: hundred words; a recall answer is a short list of causes. Hosted models use their own budget.
COMPLETION_MAX_TOKENS = 1024
RECALL_MAX_TOKENS = 512
#: The effort level the Claude runs used (p5-claude-opus).
HOSTED_EFFORT = "high"
#: Columns a narrative source file may name its id and its text by.
SOURCE_ID_COLUMNS = ("newid", "sid", "record_id")
SOURCE_TEXT_COLUMNS = ("open_response", "narrative")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    probe = sub.add_parser("probe", help="memorization probes: has a model seen our data?")
    probe_sub = probe.add_subparsers(dest="probe_command", required=True)
    completion = probe_sub.add_parser(
        "completion", help="probe 1: continue a narrative's first half word for word"
    )
    _common(completion)
    completion.add_argument(
        "--source",
        required=True,
        help="the narratives as published: a CSV with newid (or sid) and open_response (or "
        "narrative)",
    )
    completion.add_argument(
        "--n", type=int, default=COMPLETION_RECORDS, help=f"records (default {COMPLETION_RECORDS})"
    )
    recall = probe_sub.add_parser(
        "recall", help="probe 2: name a record's cause from its ID, without the narrative"
    )
    _common(recall)
    recall.add_argument("--variant", required=True, choices=RECALL_VARIANTS)
    recall.add_argument(
        "--n", type=int, default=RECALL_RECORDS, help=f"records (default {RECALL_RECORDS})"
    )


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", required=True, help="the data file")
    parser.add_argument("--label-space", required=True, help="label space id")
    parser.add_argument("--folds", required=True, help="the fold file")
    parser.add_argument(
        "--llm", required=True, choices=sorted([*MODELS, *HOSTED_MODELS]), help="the model"
    )
    parser.add_argument(
        "--out", required=True, help="output folder, outside the repository (record-level data)"
    )
    parser.add_argument(
        "--effort",
        choices=EFFORT_LEVELS,
        default=None,
        help=f"a hosted model's effort level (default {HOSTED_EFFORT}, as the Claude runs)",
    )
    parser.add_argument(
        "--batch", action="store_true", help="hosted models only: the Message Batches API"
    )
    parser.add_argument("--concurrency", type=int, default=None, help="requests in flight")
    parser.add_argument("--cache", help=f"answer cache folder (default {DEFAULT_CACHE_DIR})")


def dispatch(args: argparse.Namespace, progress: Callable[[str], None]) -> int | None:
    if args.command != "probe":
        return None
    return run_probe(args, progress)


def probe_model(tag: str, *, max_tokens: int, effort: str | None) -> ProbeModel:
    """The model as the probe asks it: greedy for a served model, the only sampling a hosted one
    accepts (temperature 1, thinking on) at the Claude runs' effort level."""
    hosted = HOSTED_MODELS.get(tag)
    if hosted is not None:
        extra = hosted.request_extra(effort or HOSTED_EFFORT)
        budget = hosted.max_tokens
        return ProbeModel(
            tag=tag,
            model=hosted.model,
            revision=None,
            request_extra=extra,
            decoding=Decoding(temperature=1.0, max_tokens=budget, retry_max_tokens=budget),
            mode=answer_mode(extra),
        )
    if effort is not None:
        raise ProbeError(f"{tag} takes no effort level (hosted models do)")
    served = MODELS[tag]
    extra = dict(served.request_extra)
    return ProbeModel(
        tag=tag,
        model=served.model,
        revision=served.revision,
        request_extra=extra,
        decoding=Decoding(max_tokens=max_tokens, retry_max_tokens=max_tokens),
        mode=answer_mode(extra),
    )


def read_source(path: str | Path) -> dict[str, str]:
    """Record id to published narrative, from a CSV naming them by any of the known columns."""
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = reader.fieldnames or []
        id_col = next((c for c in SOURCE_ID_COLUMNS if c in columns), None)
        text_col = next((c for c in SOURCE_TEXT_COLUMNS if c in columns), None)
        if id_col is None or text_col is None:
            raise ProbeError(
                f"{path}: needs an id column ({', '.join(SOURCE_ID_COLUMNS)}) and a text column "
                f"({', '.join(SOURCE_TEXT_COLUMNS)}); found {columns}"
            )
        return {
            str(row[id_col]).strip(): row[text_col]
            for row in reader
            if row[text_col] and row[text_col].strip()
        }


def run_probe(args: argparse.Namespace, progress: Callable[[str], None]) -> int:
    hosted = args.llm in HOSTED_MODELS
    if args.batch and not hosted:
        print("--batch applies to the hosted models", file=sys.stderr)
        return 2
    try:
        space = get_label_space(args.label_space)
        out_dir = refuse_inside_repository(args.out, "The probe output")
        completion = args.probe_command == "completion"
        model = probe_model(
            args.llm,
            max_tokens=COMPLETION_MAX_TOKENS if completion else RECALL_MAX_TOKENS,
            effort=args.effort,
        )
        cache = AnswerCache(args.cache)
        if hosted:
            backend = anthropic_backend_from_env(
                label_space=args.label_space,
                batch=args.batch,
                notify=lambda line: print(line, file=sys.stderr, flush=True),
                journal=Path(args.cache or DEFAULT_CACHE_DIR) / BATCH_JOURNAL,
            )
        else:
            backend = backend_from_env()
            served = backend.models()
            if model.model not in served:
                raise ProbeError(f"{args.llm} is {model.model!r}; the server offers {served}")
        concurrency = args.concurrency or (
            (BATCH_CONCURRENCY if args.batch else HOSTED_CONCURRENCY)
            if hosted
            else DEFAULT_CONCURRENCY
        )
        dataset = load_dataset(args.data, space)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        if completion:
            result = run_completion(
                backend=backend,
                model=model,
                cache=cache,
                source=read_source(args.source),
                causes=dataset.truth,
                assignment=assignment,
                n=args.n,
                concurrency=concurrency,
                progress=progress,
            )
        else:
            result = run_recall(
                backend=backend,
                model=model,
                cache=cache,
                dataset=dataset,
                assignment=assignment,
                label_space=space,
                variant=args.variant,
                n=args.n,
                concurrency=concurrency,
                progress=progress,
            )
        usage = getattr(backend, "usage", None)
        if callable(usage):
            result["usage"] = usage()
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{result['probe']}-{args.llm}-n{args.n}.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (
        ProbeError,
        LLMError,
        RunError,
        ValueError,
        KeyError,
        OSError,
        InsideRepositoryError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    _report(result, path)
    return 0


def _report(result: dict, path: Path) -> None:
    """Aggregates only: no record, no continuation."""
    counts = ", ".join(f"{k} {v}" for k, v in result["counts"].items())
    print(f"{result['probe']} on {result['model']['tag']}: {counts}")
    measure = "match" if result["probe"] == "completion" else "agreement"
    d = result[measure]
    first, second = ("own record", "control") if measure == "match" else ("model", "baseline")
    print(
        f"{measure}: {first} {d['first']:.3f}, {second} {d['second']:.3f}, difference "
        f"{d['difference']:+.3f} (95% interval {d['low']:+.3f} to {d['high']:+.3f}, n {d['n']}): "
        + ("EVIDENCE" if d["evidence"] else "no evidence at this test")
    )
    if result["probe"] == "completion":
        run = result["longest_run"]
        print(
            f"longest shared run, mean words: own {run['first']:.1f}, control {run['second']:.1f}"
            f"; longest anywhere {result['longest_run_max']}"
        )
    usage = result.get("usage")
    if usage and usage.get("estimated_usd") is not None:
        print(f"hosted usage: about ${usage['estimated_usd']:,.2f}")
    print(f"written {path}")
