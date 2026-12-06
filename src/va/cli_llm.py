"""The prompted arms' commands: ``va run p5``, ``va run p6.2.1``, ``va llm check | smoke | repeat``.

Kept apart from :mod:`va.cli` so that module does not grow another screen per arm. Every
command reads the backend from the environment (:func:`va.llm.backend_from_env`); nothing here
prints the key. Record-level output — a narrative, a model's reasoning — never leaves the cache
and the store; ``smoke`` prints record ids and top causes to the terminal only, for a person
checking that the model answers at all.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from va.contract import Stage
from va.cv import RunError, check_fold_file
from va.folds import read_folds
from va.ingest import load_dataset
from va.labels import LabelSpace, get_label_space
from va.llm import (
    DEFAULT_CACHE_DIR,
    DEFAULT_LLM,
    EFFORT_LEVELS,
    HOSTED_MODELS,
    MODELS,
    AnswerCache,
    AnthropicBackend,
    CacheOnlyBackend,
    ChatBackend,
    Decoding,
    LLMError,
    Prompt,
    anthropic_backend_from_env,
    backend_from_env,
    load_prompt,
)
from va.paths import REPO_ROOT, InsideRepositoryError
from va.pipelines.base import FitContext, PipelineError
from va.pipelines.p5_prompted import PromptedLLM
from va.pipelines.p6_2_fusion import DataLevelFusion, RawDataLevelFusion, StructuredPrompted
from va.select_a6 import comparator_constraints
from va.store import arm_run, find_arm_runs, save_arm_run
from va.verbalize import (
    RAW_RULES,
    RULES,
    RawVerbaliser,
    VerbaliseError,
    Verbaliser,
    read_question_texts,
    read_raw_answers,
    read_raw_codebook,
)

#: The prompt a run uses unless told otherwise. Its hash is what a run records.
DEFAULT_PROMPT = REPO_ROOT / "prompts" / "p5_v1.txt"
DEFAULT_FUSION_PROMPT = REPO_ROOT / "prompts" / "p6_2_v1.txt"
#: P3.2's prompt: prompt v2 without the narrative (docs/decisions.md, p3-2-p3-3-arms).
DEFAULT_STRUCTURED_PROMPT = REPO_ROOT / "prompts" / "p3_2_v1.txt"

#: The repeatability check (P5 card §5): this many development records, this many repeat passes.
REPEAT_RECORDS = 200
REPEAT_PASSES = 3

#: The run record written beside a stored P5 run, and beside a stored fusion run.
RUN_RECORD = "p5.json"

#: Requests in flight: the served models, a hosted model (rate limits), and a hosted model in
#: batch mode (one batch gathers what is in flight).
DEFAULT_CONCURRENCY = 16

#: The smoke test fails when more than this share of its answers failed: a budget too small
#: for a thinking model shows here, before a full run pays for uniform vectors.
SMOKE_FAILURE_SHARE = 0.05

#: The batch journal's file name, in the answer cache's folder (va.llm._Batcher).
BATCH_JOURNAL = "anthropic-batches.jsonl"
HOSTED_CONCURRENCY = 4
BATCH_CONCURRENCY = 1000

#: Every model ``--llm`` may name: the open-weight models served by vLLM, and the hosted ones,
#: which stay off until hosted processing is allowed (va.llm.ALLOW_HOSTED_VAR).
LLM_CHOICES = sorted([*MODELS, *HOSTED_MODELS])
FUSION_RECORD = "prompted.json"
REPEAT_RECORD = "repeatability.json"


def add_parsers(run_sub: argparse._SubParsersAction, sub: argparse._SubParsersAction) -> None:
    """Register ``run p5`` under the run sub-parsers, and ``llm …`` at the top level."""
    p5 = run_sub.add_parser("p5", help="P5: a prompted language model on the narrative only")
    _common(p5, folds=True)
    p5.add_argument("--results", required=True, help="the result store's root folder")
    p5.add_argument(
        "--overwrite", action="store_true", help="replace a stored run of the same configuration"
    )

    p62 = run_sub.add_parser(
        "p6.2.1",
        help="P6.2.1: the coded questionnaire verbalised, with the narrative, in one prompt",
    )
    _common(p62, folds=True, fusion=True)
    p62.add_argument("--results", required=True, help="the result store's root folder")
    p62.add_argument(
        "--rules",
        nargs="+",
        default=list(RULES),
        choices=list(RULES),
        help=f"the verbalisation rules to choose between (default {' '.join(RULES)})",
    )
    p62.add_argument(
        "--overwrite", action="store_true", help="replace a stored run of the same configuration"
    )

    p32 = run_sub.add_parser(
        "p3.2",
        help="P3.2: the coded questionnaire verbalised, without the narrative, in one prompt",
    )
    _common(p32, folds=True, fusion=True, structured=True)
    p32.add_argument("--results", required=True, help="the result store's root folder")
    p32.add_argument(
        "--rules",
        nargs="+",
        default=list(RULES),
        choices=list(RULES),
        help=f"the verbalisation rules to choose between (default {' '.join(RULES)})",
    )
    p32.add_argument(
        "--overwrite", action="store_true", help="replace a stored run of the same configuration"
    )

    p622 = run_sub.add_parser(
        "p6.2.2",
        help="P6.2.2: the raw questionnaire verbalised, with the narrative, in one prompt",
    )
    _common(p622, folds=True, fusion=True, raw=True)
    p622.add_argument("--results", required=True, help="the result store's root folder")
    p622.add_argument(
        "--rules",
        nargs="+",
        default=list(RAW_RULES),
        choices=list(RAW_RULES),
        help=f"the raw verbalisation rules to choose between (default {' '.join(RAW_RULES)})",
    )
    p622.add_argument(
        "--overwrite", action="store_true", help="replace a stored run of the same configuration"
    )

    llm = sub.add_parser("llm", help="the prompted model behind P5: check, smoke-test, repeat")
    llm_sub = llm.add_subparsers(dest="llm_command", required=True)
    check = llm_sub.add_parser(
        "check", help="does the backend answer, and does it serve the pinned model?"
    )
    check.add_argument("--llm", default=DEFAULT_LLM, choices=LLM_CHOICES, help="which pinned model")
    check.add_argument("--model", default=None, help="override the model id")

    smoke = llm_sub.add_parser(
        "smoke", help="ask the model about a few records and show the answers"
    )
    # The fold file is required so the smoke test never reads a confirmation-set (holdout)
    # record (docs/decisions.md, holdout-confirmation-set).
    _common(smoke, folds=True)
    smoke.add_argument(
        "--n",
        type=int,
        default=5,
        help="how many labelled records outside the confirmation set (default 5)",
    )
    smoke.add_argument(
        "--arm",
        default="p5",
        choices=["p5", "p6.2.1", "p6.2.2", "p3.2"],
        help="which prompted arm (default p5)",
    )
    smoke.add_argument(
        "--rule",
        default=None,
        choices=[*RULES, *RAW_RULES],
        help="p6.2.1 and p3.2: V1 or V3 (default V1); p6.2.2: R1 or R3 (default R1)",
    )
    smoke.add_argument("--raw-answers", help="p6.2.2: the raw questionnaire export")
    smoke.add_argument("--raw-codebook", help="p6.2.2: the raw export's codebook")

    repeat = llm_sub.add_parser(
        "repeat",
        help=(
            f"the repeatability check: {REPEAT_PASSES} repeat passes on "
            f"{REPEAT_RECORDS} development records"
        ),
    )
    _common(repeat, folds=True)
    repeat.add_argument(
        "--results", help="a result store holding the P5 run; the record is written beside it"
    )
    repeat.add_argument(
        "--n", type=int, default=REPEAT_RECORDS, help=f"records (default {REPEAT_RECORDS})"
    )
    repeat.add_argument(
        "--passes", type=int, default=REPEAT_PASSES, help=f"repeat passes (default {REPEAT_PASSES})"
    )


def _common(
    parser: argparse.ArgumentParser,
    *,
    folds: bool,
    fusion: bool = False,
    raw: bool = False,
    structured: bool = False,
) -> None:
    parser.add_argument("--data", required=True, help="the data file")
    parser.add_argument("--label-space", required=True, help="label space id")
    if folds:
        parser.add_argument("--folds", required=True, help="the fold file")
    parser.add_argument(
        "--codebook",
        required=fusion and not raw,
        help="the data file's codebook; P6.2.1 reads the question texts from it",
    )
    if raw:
        parser.add_argument(
            "--raw-answers", required=True, help="the raw questionnaire export (sid + columns)"
        )
        parser.add_argument(
            "--raw-codebook", required=True, help="the raw export's codebook (texts, types, units)"
        )
    default_prompt = (
        DEFAULT_STRUCTURED_PROMPT
        if structured
        else DEFAULT_FUSION_PROMPT
        if fusion
        else DEFAULT_PROMPT
    )
    parser.add_argument(
        "--prompt", default=str(default_prompt), help=f"prompt file (default {default_prompt.name})"
    )
    parser.add_argument(
        "--llm",
        default=DEFAULT_LLM,
        choices=LLM_CHOICES,
        help=f"which pinned model (default {DEFAULT_LLM}); sets the model id and revision. "
        "The hosted ones (claude-*) read public label spaces only (hosted-llm-phmrc), need "
        "ANTHROPIC_API_KEY and --temperature 1, and always think",
    )
    parser.add_argument("--model", default=None, help="override the model id (expert use)")
    parser.add_argument(
        "--revision", default=None, help="override the checkpoint's Hugging Face revision"
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="answer from the cache alone, without a server; a record not cached is an error",
    )
    parser.add_argument(
        "--thinking",
        choices=["on", "off"],
        default=None,
        help="switch the model's private reasoning on or off (Gemma 4 only; default off). "
        "Thinking tokens count against the budgets, so raise --max-tokens with it",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=Decoding().temperature,
        help="sampling temperature (default 0, greedy). Google's Gemma 4 setting: 1.0 with "
        "--top-p 0.95 --top-k 64",
    )
    parser.add_argument("--top-p", type=float, default=None, help="nucleus truncation")
    parser.add_argument("--top-k", type=int, default=None, help="top-k truncation")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=f"first-attempt budget (default {Decoding().max_tokens}; a hosted model's own "
        "budget, thinking included)",
    )
    parser.add_argument(
        "--retry-max-tokens",
        type=int,
        default=None,
        help=f"budget of the one retry (default {Decoding().retry_max_tokens}; for a hosted "
        "model the same as --max-tokens, so it is asked once)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help=f"requests in flight (default {DEFAULT_CONCURRENCY}; {HOSTED_CONCURRENCY} on a "
        f"hosted model, {BATCH_CONCURRENCY} with --batch)",
    )
    parser.add_argument(
        "--effort",
        choices=EFFORT_LEVELS,
        default=None,
        help="a hosted model's effort level (default: the API's own, written into the "
        "configuration: medium on Opus 5.5, high on Fable 5.1)",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="hosted models only: send the requests through the Message Batches API (half "
        "price; most batches end within an hour)",
    )
    parser.add_argument("--cache", help=f"answer cache folder (default {DEFAULT_CACHE_DIR})")


def dispatch(args: argparse.Namespace, progress: Callable[[str], None]) -> int | None:
    """Run the command the arguments name, or ``None`` when they name another command."""
    if args.command in ("run", "llm"):
        error = _hosted_flags_error(args)
        if error:
            print(error, file=sys.stderr)
            return 2
    if args.command == "run" and args.arm == "p5":
        return run_p5(args, progress)
    if args.command == "run" and args.arm in ("p6.2.1", "p6.2.2", "p3.2"):
        return run_p6_2(args, progress)
    if args.command == "llm" and args.llm_command == "check":
        return llm_check(args)
    if args.command == "llm" and args.llm_command == "smoke":
        return llm_smoke(args)
    if args.command == "llm" and args.llm_command == "repeat":
        return llm_repeat(args, progress)
    return None


# -- the pieces every command shares ----------------------------------------------------------


def _resolve_model(args: argparse.Namespace) -> None:
    """Fill ``args.model`` and ``args.revision`` from ``--llm`` unless overridden."""
    tag = getattr(args, "llm", DEFAULT_LLM)
    served = MODELS.get(tag) or HOSTED_MODELS[tag]
    if getattr(args, "model", None) is None:
        args.model = served.model
    if getattr(args, "revision", None) is None:
        args.revision = served.revision
    hosted = tag in HOSTED_MODELS
    # Budgets: a hosted model thinks before every answer, so it gets its own budget, asked
    # once; the served models keep the pre-registered ones.
    if hasattr(args, "max_tokens") and args.max_tokens is None:
        args.max_tokens = HOSTED_MODELS[tag].max_tokens if hosted else Decoding().max_tokens
    if hasattr(args, "retry_max_tokens") and args.retry_max_tokens is None:
        args.retry_max_tokens = args.max_tokens if hosted else Decoding().retry_max_tokens
    if hasattr(args, "concurrency") and args.concurrency is None:
        args.concurrency = (
            (BATCH_CONCURRENCY if getattr(args, "batch", False) else HOSTED_CONCURRENCY)
            if hosted
            else DEFAULT_CONCURRENCY
        )


def _hosted_flags_error(args: argparse.Namespace) -> str | None:
    """``--effort`` and ``--batch`` are for the hosted models; say so rather than ignore them."""
    if getattr(args, "llm", None) in HOSTED_MODELS:
        return None
    for flag, given in (
        ("--effort", getattr(args, "effort", None) is not None),
        ("--batch", getattr(args, "batch", False)),
    ):
        if given:
            return f"{flag} applies to the hosted models ({', '.join(sorted(HOSTED_MODELS))})"
    return None


def _backend(
    args: argparse.Namespace | None = None,
) -> ChatBackend | AnthropicBackend | CacheOnlyBackend:
    """The backend for ``--llm``: the cache alone with ``--cache-only``; Anthropic's API for a
    hosted model (off unless allowed: it refuses every call then); otherwise the vLLM server
    the environment names."""
    if args is not None and getattr(args, "cache_only", False):
        return CacheOnlyBackend([args.model])
    if args is not None and getattr(args, "llm", None) in HOSTED_MODELS:
        return anthropic_backend_from_env(
            label_space=getattr(args, "label_space", None),
            batch=bool(getattr(args, "batch", False)),
            notify=lambda line: print(line, file=sys.stderr, flush=True),
            # Beside the answer cache: a restarted batched run collects what it already sent.
            journal=Path(getattr(args, "cache", None) or DEFAULT_CACHE_DIR) / BATCH_JOURNAL,
        )
    return backend_from_env()


def _prompt(args: argparse.Namespace, space: LabelSpace) -> Prompt:
    return load_prompt(args.prompt, space.causes)


def _decoding(args: argparse.Namespace) -> Decoding:
    return Decoding(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        retry_max_tokens=args.retry_max_tokens,
        top_p=args.top_p,
        top_k=args.top_k,
    )


def _arm(
    args: argparse.Namespace,
    space: LabelSpace,
    backend: ChatBackend,
    prompt: Prompt,
    cache: AnswerCache,
    *,
    repeat: int = 0,
    progress: Callable[[str], None] | None = None,
) -> PromptedLLM:
    return PromptedLLM(
        space,
        backend=backend,
        prompt=prompt,
        cache=cache,
        model=args.model,
        revision=args.revision,
        decoding=_decoding(args),
        concurrency=args.concurrency,
        repeat=repeat,
        progress=progress,
        thinking=None if args.thinking is None else args.thinking == "on",
        effort=getattr(args, "effort", None),
    )


def _backend_record(backend: Any, served: Any, total: Any) -> dict[str, Any]:
    """What the run record keeps of the backend: the models it served, the fingerprints, and
    for a hosted backend the tokens and the estimated price."""
    record: dict[str, Any] = {"served_models": served, "fingerprints": sorted(total.fingerprints)}
    usage = getattr(backend, "usage", None)
    if callable(usage):
        record["usage"] = usage()
    return record


def _print_cost(backend: Any) -> None:
    usage = getattr(backend, "usage", None)
    if not callable(usage):
        return
    spent = usage()
    price = spent["estimated_usd"]
    tokens = sum(
        m["input"] + m["cache_write"] + m["cache_read"] + m["output"]
        for m in spent["models"].values()
    )
    print(
        f"hosted usage: {tokens:,} tokens"
        + (f", about ${price:,.2f}" if price is not None else "")
        + (" (batch prices)" if spent["batch"] else "")
        + f"; prices as of {spent['prices_as_of']}, answers from the cache cost nothing"
    )


def _load_space(name: str) -> LabelSpace | None:
    try:
        return get_label_space(name)
    except (KeyError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return None


# -- commands -----------------------------------------------------------------------------------


def llm_check(args: argparse.Namespace) -> int:
    """Reach the backend and say what it serves."""
    _resolve_model(args)
    try:
        backend = _backend(args)
        served = backend.models()
    except LLMError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"backend: {backend.base_url}")
    print(f"serves: {served}")
    if args.model in served:
        print(f"pinned model {args.model} is served")
        return 0
    print(f"pinned model {args.model} is NOT served", file=sys.stderr)
    return 1


def llm_smoke(args: argparse.Namespace) -> int:
    """Ask about the first few labelled records and show the answers' shape."""
    space = _load_space(args.label_space)
    if space is None:
        return 2
    _resolve_model(args)
    fusion = args.arm in ("p6.2.1", "p6.2.2", "p3.2")
    if fusion and args.prompt == str(DEFAULT_PROMPT):
        args.prompt = str(
            DEFAULT_STRUCTURED_PROMPT if args.arm == "p3.2" else DEFAULT_FUSION_PROMPT
        )
    if args.rule is None:
        args.rule = {"p6.2.1": RULES[0], "p6.2.2": RAW_RULES[0], "p3.2": RULES[0]}.get(args.arm)
    try:
        backend = _backend(args)
        prompt = _prompt(args, space)
        cache = AnswerCache(args.cache)
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        if fusion:
            if args.arm in ("p6.2.1", "p3.2") and not args.codebook:
                raise RunError(f"{args.arm} needs --codebook for the question texts")
            if args.arm == "p6.2.2" and not (args.raw_answers and args.raw_codebook):
                raise RunError("p6.2.2 needs --raw-answers and --raw-codebook")
            arm = _fusion_arm(args, space, backend, prompt, cache, dataset, [args.rule])
            arm.chosen = args.rule
            arm._fitted = True
        else:
            arm = _arm(args, space, backend, prompt, cache)
        arm.check_backend()
        # Development records only: the confirmation set is read once, after a run is chosen.
        held_out = set(assignment.holdout_ids)
        ids = sorted(r for r in dataset.labelled_ids if r not in held_out)[: max(1, args.n)]
        subset = dataset.subset(ids).blind()
        started = time.perf_counter()
        if not fusion:
            arm.fit(subset, context=FitContext(fold_id="smoke"))
        predictions = arm.predict(subset, stage=Stage.DEV, fold_id="smoke")
        seconds = time.perf_counter() - started
    except (
        LLMError,
        PipelineError,
        VerbaliseError,
        ValueError,
        RunError,
        OSError,
        InsideRepositoryError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"prompt {prompt.version} ({prompt.hash}); model {args.model} @ {args.revision}")
    if fusion:
        print(f"rule {args.rule} ({arm.verbalisers[args.rule].hash})")
    for i, record_id in enumerate(ids):
        row = predictions.probs[i]
        top = int(np.argmax(row))
        truth = dataset.truth.get(record_id, "?")
        print(
            f"{record_id}: top {space.causes[top]} ({row[top]:.2f}), "
            f"{int((row > 0).sum())} causes listed; physician: {truth}"
        )
    stats = arm.stats
    print(
        f"{stats.asked} asked ({stats.cached} from cache, {stats.retried} retried, "
        f"{stats.failed} failed, {stats.no_narrative} without narrative); "
        f"{stats.prompt_tokens} prompt + {stats.completion_tokens} completion tokens; "
        f"{seconds:.1f} s wall, {stats.backend_seconds:.1f} s in the backend; "
        f"fingerprint {', '.join(stats.fingerprints) or 'n/a'}"
    )
    _print_cost(backend)
    if stats.asked and stats.failed > SMOKE_FAILURE_SHARE * stats.asked:
        print(
            f"SMOKE TEST FAILED: {stats.failed} of {stats.asked} answers failed (cut off or "
            f"unreadable), more than {SMOKE_FAILURE_SHARE:.0%}. Do not start the full run: "
            "raise --max-tokens or lower --effort, and run the smoke test again.",
            file=sys.stderr,
        )
        return 1
    return 0


def run_p5(args: argparse.Namespace, progress: Callable[[str], None]) -> int:
    """Run P5 through every fold, store the run, and write its record beside it."""
    from va.cv import run_arm

    space = _load_space(args.label_space)
    if space is None:
        return 2
    _resolve_model(args)
    made: list[PromptedLLM] = []
    try:
        backend = _backend(args)
        prompt = _prompt(args, space)
        cache = AnswerCache(args.cache)
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        served = _arm(args, space, backend, prompt, cache).check_backend()

        def make() -> PromptedLLM:
            arm = _arm(args, space, backend, prompt, cache, progress=progress)
            made.append(arm)
            return arm

        started = time.perf_counter()
        arm_run = run_arm(make, dataset, assignment, progress=progress)
        seconds = time.perf_counter() - started
        directory = save_arm_run(arm_run, args.results, overwrite=args.overwrite)
        total = sum((arm.stats for arm in made[1:]), made[0].stats)
        record = {
            "config": made[0].config(),
            "prompt_text": {"system": prompt.system, "user": prompt.user_template},
            "backend": _backend_record(backend, served, total),
            "fits": [arm.run_summary() for arm in made],
            "totals": total.as_dict(),
            "seconds": round(seconds, 1),
        }
        (directory / RUN_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except (
        LLMError,
        PipelineError,
        ValueError,
        RunError,
        RuntimeError,
        OSError,
        InsideRepositoryError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"stored {made[0].id} in {directory}: {len(made)} fits, {total.asked} answers "
        f"({total.asked - total.cached} asked of the model, {total.cached} from the cache, "
        f"{total.retried} retried, {total.failed} failed, {total.no_narrative} without narrative), "
        f"{total.prompt_tokens + total.completion_tokens} tokens, {seconds / 60:.1f} min"
    )
    print(f"prompt {prompt.version} ({prompt.hash}); model {args.model} @ {args.revision}")
    _print_cost(backend)
    if total.failed:
        print(f"FAILED ANSWERS: {total.failed} records got a uniform vector (p5-prompt-v1).")
    return 0


def _fusion_arm(
    args: argparse.Namespace,
    space: LabelSpace,
    backend: ChatBackend,
    prompt: Prompt,
    cache: AnswerCache,
    dataset: Any,
    rules: Sequence[str],
    *,
    constraints: Mapping[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> DataLevelFusion:
    if args.arm == "p6.2.2":
        questions = read_raw_codebook(args.raw_codebook)
        answers = read_raw_answers(args.raw_answers, questions)
        raw = [RawVerbaliser(rule, questions, answers) for rule in rules]
        for v in raw:
            v.check_covers(dataset.labelled_ids)
        verbalisers: list[Any] = raw
        cls: type[DataLevelFusion] = RawDataLevelFusion
    else:
        texts = read_question_texts(args.codebook)
        verbalisers = [Verbaliser(rule, tuple(dataset.questions), texts) for rule in rules]
        cls = StructuredPrompted if args.arm == "p3.2" else DataLevelFusion
    return cls(
        space,
        backend=backend,
        prompt=prompt,
        cache=cache,
        verbalisers=verbalisers,
        constraints=constraints,
        model=args.model,
        revision=args.revision,
        decoding=_decoding(args),
        concurrency=args.concurrency,
        progress=progress,
        thinking=None if args.thinking is None else args.thinking == "on",
        effort=getattr(args, "effort", None),
    )


def run_p6_2(args: argparse.Namespace, progress: Callable[[str], None]) -> int:
    """Run P6.2.1 or P6.2.2 through every fold, choosing the verbalisation rule inside each fit
    by the A6 rule, store the run, and write its records beside it."""
    from va.cv import run_arm

    space = _load_space(args.label_space)
    if space is None:
        return 2
    _resolve_model(args)
    made: list[DataLevelFusion] = []
    try:
        backend = _backend(args)
        prompt = _prompt(args, space)
        cache = AnswerCache(args.cache)
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        constraints = comparator_constraints(args.results, dataset, assignment)
        if constraints:
            names = sorted({c.comparator for c in constraints.values()})
            progress(f"A6 constraint: comparator CSMF accuracy from stored {', '.join(names)}")
        else:
            progress("A6 constraint: no comparator run (P1, P2, P3) is stored; no constraint")
        first = _fusion_arm(args, space, backend, prompt, cache, dataset, args.rules)
        served = first.check_backend()

        def make() -> DataLevelFusion:
            arm = _fusion_arm(
                args,
                space,
                backend,
                prompt,
                cache,
                dataset,
                args.rules,
                constraints=constraints,
                progress=progress,
            )
            made.append(arm)
            return arm

        started = time.perf_counter()
        arm_run = run_arm(make, dataset, assignment, progress=progress)
        seconds = time.perf_counter() - started
        directory = save_arm_run(arm_run, args.results, overwrite=args.overwrite)
        total = sum((arm.stats for arm in made[1:]), made[0].stats)
        record = {
            "config": made[0].config(),
            "prompt_text": {"system": prompt.system, "user": prompt.user_template},
            "sample_prompts": first.sample_prompts(),
            "backend": _backend_record(backend, served, total),
            "constraints": {k: c.as_dict() for k, c in constraints.items()},
            "fits": [arm.run_summary() for arm in made],
            "totals": total.as_dict(),
            "seconds": round(seconds, 1),
        }
        (directory / FUSION_RECORD).write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        log = {
            "config": {
                **made[0].config(),
                "families": ["verbalisation"],
                "candidates": [
                    {"name": v.rule, "family": "verbalisation", "hash": v.hash}
                    for v in first.verbalisers.values()
                ],
            },
            "fits": [arm.selection_summary() for arm in made],
        }
        (directory / "selection.json").write_text(
            json.dumps(log, indent=2) + "\n", encoding="utf-8"
        )
    except (
        LLMError,
        PipelineError,
        VerbaliseError,
        ValueError,
        RunError,
        RuntimeError,
        OSError,
        InsideRepositoryError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    chosen = ", ".join(f"{arm.fold_id}: {arm.chosen}" for arm in made)
    print(
        f"stored {made[0].id} in {directory}: {len(made)} fits, {total.asked} answers "
        f"({total.asked - total.cached} asked of the model, {total.cached} from the cache, "
        f"{total.retried} retried, {total.failed} failed), "
        f"{total.prompt_tokens + total.completion_tokens} tokens, {seconds / 60:.1f} min"
    )
    print(f"prompt {prompt.version} ({prompt.hash}); model {args.model} @ {args.revision}")
    print(f"rules chosen — {chosen}")
    _print_cost(backend)
    if total.failed:
        print(f"FAILED ANSWERS: {total.failed} answers got a uniform vector (p5-prompt-v1 rule).")
    return 0


def llm_repeat(args: argparse.Namespace, progress: Callable[[str], None]) -> int:
    """The repeatability check: the same development records asked again, pass after pass.

    The records are the first ``--n`` sorted ids of outer fold 0's training partition that have a
    narrative — development records, never a test fold. Each pass is asked afresh (its own cache
    key), and the report says how many top causes and how much probability mass moved between
    passes, and against the run's own answers when those are cached.
    """
    space = _load_space(args.label_space)
    if space is None:
        return 2
    _resolve_model(args)
    try:
        backend = _backend(args)
        prompt = _prompt(args, space)
        cache = AnswerCache(args.cache)
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        candidates = sorted(assignment.outer_train(0))
        narrated = [r for r in candidates if (dataset.subset([r]).narratives()[0] or "").strip()][
            : args.n
        ]
        if not narrated:
            raise RunError("no development record has a narrative")
        subset = dataset.subset(narrated).blind()
        passes: dict[int, np.ndarray] = {}
        for k in range(0, args.passes + 1):
            arm = _arm(args, space, backend, prompt, cache, repeat=k, progress=progress)
            if k == 0:
                # The run's own answers, if the run has been made; otherwise pass 0 is one more.
                pass
            predictions = arm.fit(subset, context=FitContext(fold_id=f"repeat-{k}")).predict(
                subset, stage=Stage.DEV, fold_id=f"repeat-{k}"
            )
            passes[k] = predictions.probs
            progress(
                f"repeat pass {k}: {arm.stats.asked} answers, {arm.stats.cached} from the cache"
            )
        report = _repeat_report(passes, space)
        report["records"] = len(narrated)
        report["config"] = arm.config()
        print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=1))
        if args.results:
            stored = find_arm_runs(args.results, assignment.hash)
            directory = arm_run(stored, arm.id, arm.config_hash)
            if directory is not None:
                path = Path(directory) / REPEAT_RECORD
                path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(f"written {path}")
    except (LLMError, PipelineError, ValueError, RunError, OSError, InsideRepositoryError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _repeat_report(passes: dict[int, np.ndarray], space: LabelSpace) -> dict[str, Any]:
    """How much the answers moved between passes: pairwise, over every pair of passes."""
    keys = sorted(passes)
    pairs = []
    for a in keys:
        for b in keys:
            if b <= a:
                continue
            pa, pb = passes[a], passes[b]
            top_same = float(np.mean(np.argmax(pa, axis=1) == np.argmax(pb, axis=1)))
            mass_moved = float(np.mean(np.abs(pa - pb).sum(axis=1) / 2))
            pairs.append(
                {
                    "passes": [a, b],
                    "top_cause_same": round(top_same, 4),
                    "mean_mass_moved": round(mass_moved, 4),
                }
            )
    return {
        "passes": keys,
        "pairs": pairs,
        "top_cause_same_min": min(p["top_cause_same"] for p in pairs) if pairs else None,
        "mean_mass_moved_max": max(p["mean_mass_moved"] for p in pairs) if pairs else None,
    }
