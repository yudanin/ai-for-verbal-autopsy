"""``va run p4.2``, ``va run p6.3`` and ``va finetune …``: the fine-tuned arms (docs/running.md).

The commands talk to the training pod's worker (:mod:`va.finetune`) at ``VA_TRAIN_URL`` with the
token in ``VA_TRAIN_TOKEN``; both live in ``~/.config/va/llm.env``. None of them starts, stops or
changes a pod: ``va finetune pod-settings`` prints what to enter in the RunPod console.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from va.cv import HOLDOUT_MODEL_FIT, RunError, check_fold_file, run_arm
from va.finetune import (
    SEARCH_GRID,
    Candidate,
    FinetuneError,
    FitCache,
    FitRunner,
    HttpTrainer,
    TrainSettings,
    build_spec,
    pod_settings,
    trainer_from_env,
)
from va.folds import read_folds
from va.ingest import load_dataset
from va.labels import LabelSpace, get_label_space
from va.paths import InsideRepositoryError
from va.pipelines.base import SELECTION_FOLDS, FitContext, PipelineError
from va.pipelines.p4_2_lora import (
    LoraClassifier,
    LoraFusion,
    LoraNarrative,
    LoraStructured,
    fusion_texts,
    narrative_texts,
    structured_texts,
)
from va.report import FINETUNE_RECORD
from va.store import save_arm_run
from va.verbalize import FULL, VerbaliseError, Verbaliser, read_question_texts

#: Default maximum sequence lengths, from the measured Gemma 4 token counts: narratives run to
#: about 600 tokens; demographics, V3 questionnaire and narrative to about 2,800.
DEFAULT_MAX_SEQ_LEN = {"p4.2": 1024, "p6.3": 3584, "p3.3": 3584}

#: The timing gates proposed for docs/pipelines.md §5 (open: ``finetune-timing-gates``): drop to
#: two candidates if one fit takes longer than this many H100-hours.
PROPOSED_GATE_HOURS = {"p4.2": 1.0, "p6.3": 6.0, "p3.3": 6.0}


def add_parsers(run_sub: argparse._SubParsersAction, sub: argparse._SubParsersAction) -> None:
    """``va run p4.2``, ``va run p6.3`` and the ``va finetune`` group."""
    p42 = run_sub.add_parser(
        "p4.2", help="P4.2: Gemma 4, LoRA-tuned on the narrative, on the training pod"
    )
    _common(p42, arm="p4.2")
    p63 = run_sub.add_parser(
        "p6.3",
        help="P6.3: Gemma 4, LoRA-tuned on the V3 questionnaire and the narrative (no OOF set)",
    )
    _common(p63, arm="p6.3")
    p33 = run_sub.add_parser(
        "p3.3",
        help="P3.3: Gemma 4, LoRA-tuned on the V3 questionnaire alone (no narrative, no OOF set)",
    )
    _common(p33, arm="p3.3")

    finetune = sub.add_parser("finetune", help="the training pod behind P4.2 and P6.3")
    finetune_sub = finetune.add_subparsers(dest="finetune_command", required=True)
    settings = finetune_sub.add_parser(
        "pod-settings", help="print what to enter in the RunPod console (starts nothing)"
    )
    settings.add_argument("--gpus", type=int, default=4, help="GPUs on the pod (default 4)")
    finetune_sub.add_parser(
        "health", help="upload the worker to the pod if needed, and print the pod's state"
    )
    cancel = finetune_sub.add_parser(
        "cancel", help="stop queued or running jobs on the pod (the pod itself keeps running)"
    )
    cancel.add_argument("keys", nargs="*", help="job keys, as the pod's health lists them")
    cancel.add_argument(
        "--all", action="store_true", help="every queued and running job on the pod"
    )
    smoke = finetune_sub.add_parser(
        "smoke",
        help="the timing gate: one real fit (P4.2) or a few hundred steps (P6.3) on one split",
    )
    _common(smoke, arm=None, results=False)
    smoke.add_argument("--arm", choices=["p4.2", "p6.3", "p3.3"], required=True)
    smoke.add_argument(
        "--max-steps",
        type=int,
        default=150,
        help="P6.3: optimiser steps to time (default 150); P4.2 runs a whole search fit",
    )


def _common(parser: argparse.ArgumentParser, *, arm: str | None, results: bool = True) -> None:
    parser.add_argument("--data", required=True, help="the data file")
    parser.add_argument("--label-space", required=True, help="label space id")
    parser.add_argument("--folds", required=True, help="the fold file")
    if results:
        parser.add_argument("--results", required=True, help="the result store's root folder")
        parser.add_argument(
            "--overwrite", action="store_true", help="replace a stored run of the same config"
        )
    parser.add_argument(
        "--codebook",
        required=arm in ("p6.3", "p3.3"),
        help="the data file's codebook; P6.3 and P3.3 read the question texts from it",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=None,
        help="tokens per text, longer ones cut in the middle (default 1024 for P4.2, "
        "3584 for P6.3)",
    )
    parser.add_argument(
        "--cache", help="fit cache folder (default ~/.cache/va/finetune)", default=None
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="read every fit from the cache, without a pod; a missing fit is an error",
    )
    parser.add_argument(
        "--trainer",
        choices=["unsloth", "fake"],
        default="unsloth",
        help="unsloth (the real fit) or fake (a CPU stand-in for testing the plumbing)",
    )
    parser.add_argument(
        "--poll", type=float, default=20.0, help="seconds between checks on running fits"
    )


def dispatch(args: argparse.Namespace, progress: Callable[[str], None]) -> int | None:
    """Run the command the arguments name, or ``None`` when they name another command."""
    if args.command == "run" and args.arm in ("p4.2", "p6.3", "p3.3"):
        return run_finetuned(args, progress)
    if args.command == "finetune" and args.finetune_command == "pod-settings":
        print("\n".join(pod_settings(args.gpus)))
        return 0
    if args.command == "finetune" and args.finetune_command == "health":
        return finetune_health()
    if args.command == "finetune" and args.finetune_command == "cancel":
        return finetune_cancel(args.keys, every=args.all)
    if args.command == "finetune" and args.finetune_command == "smoke":
        return finetune_smoke(args, progress)
    return None


# -- shared pieces ------------------------------------------------------------------------------


def _space(name: str) -> LabelSpace | None:
    try:
        return get_label_space(name)
    except (KeyError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return None


def _trainer() -> tuple[HttpTrainer, dict[str, Any]]:
    trainer = trainer_from_env()
    health = trainer.ensure_worker()
    return trainer, health


def _describe_health(health: dict[str, Any]) -> str:
    gpus = health.get("gpus") or []
    names = ", ".join(gpus) if gpus else f"{health.get('slots')} slot(s)"
    return f"worker {str(health.get('worker_sha256'))[:12]} on {names}; jobs {health.get('jobs')}"


def _texts(arm: str, dataset: Any, codebook: str | None):
    ids = dataset.labelled_ids
    if arm == "p4.2":
        return narrative_texts(dataset, ids)
    verbaliser = Verbaliser(FULL, tuple(dataset.questions), read_question_texts(codebook))
    if arm == "p3.3":
        return structured_texts(dataset, ids, verbaliser)
    return fusion_texts(dataset, ids, verbaliser)


def _settings(args: argparse.Namespace, arm: str) -> TrainSettings:
    return TrainSettings(max_seq_len=args.max_seq_len or DEFAULT_MAX_SEQ_LEN[arm])


ERRORS = (
    FinetuneError,
    PipelineError,
    VerbaliseError,
    RunError,
    ValueError,
    RuntimeError,
    OSError,
    InsideRepositoryError,
)


# -- va run p4.2 / p6.3 -------------------------------------------------------------------------


def run_finetuned(args: argparse.Namespace, progress: Callable[[str], None]) -> int:
    """Run P4.2 or P6.3 through every fold on the training pod, store the run, and write its
    run record and selection log beside it."""
    space = _space(args.label_space)
    if space is None:
        return 2
    arm_name = args.arm
    classes: dict[str, type[LoraClassifier]] = {
        "p4.2": LoraNarrative,
        "p6.3": LoraFusion,
        "p3.3": LoraStructured,
    }
    cls = classes[arm_name]
    made: list[LoraClassifier] = []
    health: dict[str, Any] | None = None
    try:
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        texts = _texts(arm_name, dataset, args.codebook)
        progress(
            f"{cls.id}: {len(texts.texts)} of {len(dataset.labelled_ids)} labelled records have "
            f"something to read (template {texts.template})"
        )
        trainer = None
        if not args.cache_only:
            trainer, health = _trainer()
            progress(_describe_health(health))
        runner = FitRunner(
            trainer,
            FitCache(args.cache),
            cache_only=args.cache_only,
            poll_seconds=args.poll,
            progress=progress,
        )
        settings = _settings(args, arm_name)

        def make() -> LoraClassifier:
            arm = cls(space, runner=runner, texts=texts, settings=settings, trainer=args.trainer)
            made.append(arm)
            return arm

        started = time.perf_counter()
        if not args.cache_only:
            queued = queue_searches(
                cls(
                    space,
                    runner=FitRunner(trainer, runner.cache, progress=progress),
                    texts=texts,
                    settings=settings,
                    trainer=args.trainer,
                ),
                dataset,
                assignment,
            )
            progress(f"queued the search jobs of every fit up front: {queued}")
            queue_finals(
                lambda: cls(
                    space,
                    runner=FitRunner(trainer, runner.cache, poll_seconds=args.poll),
                    texts=texts,
                    settings=settings,
                    trainer=args.trainer,
                ),
                dataset,
                assignment,
                progress,
            )
        arm_run = run_arm(make, dataset, assignment, progress=progress)
        seconds = time.perf_counter() - started
        directory = save_arm_run(arm_run, args.results, overwrite=args.overwrite)
        record = {
            "config": made[0].config(),
            "texts": {"template": texts.template, "records": len(texts.texts)},
            "pod": None
            if health is None
            else {k: health.get(k) for k in ("worker_sha256", "gpus", "slots")},
            "fits": [arm.run_summary() for arm in made],
            "totals": {**runner.stats.as_dict(), "gpu_hours_all_jobs": _job_hours(made)},
            "seconds": round(seconds, 1),
        }
        (directory / FINETUNE_RECORD).write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        log = {
            "config": {**made[0].config(), "families": ["lora"]},
            "fits": [arm.selection_summary() for arm in made],
        }
        (directory / "selection.json").write_text(
            json.dumps(log, indent=2) + "\n", encoding="utf-8"
        )
    except ERRORS as exc:
        print(str(exc), file=sys.stderr)
        return 1
    stats = runner.stats.as_dict()
    print(
        f"stored {made[0].id} in {directory}: {len(made)} fits, {stats['jobs']} jobs "
        f"({stats['cached']} from the cache), {stats['gpu_hours']:.2f} GPU-hours, "
        f"{seconds / 60:.1f} min"
    )
    print(
        "chosen — "
        + ", ".join(f"{arm.fold_id}: {arm.chosen.name} × {arm.epochs} epoch(s)" for arm in made)
    )
    return 0


def _job_hours(arms: list[LoraClassifier]) -> float:
    """GPU-hours of every job behind the run, from each job's own report: the runner's own count
    misses jobs another process (the early final-fit queue) fetched first."""
    seconds = 0.0
    for arm in arms:
        summary = arm.run_summary()
        jobs = [s.get("fit") or {} for s in summary.get("search") or []]
        jobs += [(summary.get("final") or {}).get("fit") or {}]
        jobs += list(summary.get("out_of_fold") or [])
        seconds += sum(float(job.get("wall_seconds") or 0) for job in jobs)
    return round(seconds / 3600, 2)


def _fits(assignment: Any) -> list[tuple[str, tuple, tuple, tuple]]:
    """Every fit the runner makes, in its order: ``(fit id, training ids, selection folds, ids it
    predicts)``. The selection folds are the runner's: an outer fold's inner folds, or the outer
    folds for the holdout model (HARNESS.md §2)."""
    config = assignment.config
    fits = [
        (
            f"outer-{k}",
            tuple(assignment.outer_train(k)),
            tuple(
                (assignment.inner_train(k, j), assignment.inner_test(k, j))
                for j in range(config.n_inner)
            ),
            tuple(assignment.outer_test(k)),
        )
        for k in range(config.n_outer)
    ]
    if assignment.holdout_ids:
        fits.append(
            (
                HOLDOUT_MODEL_FIT,
                tuple(row.record_id for row in assignment.rows if not row.holdout),
                tuple(
                    (assignment.outer_train(k), assignment.outer_test(k))
                    for k in range(config.n_outer)
                ),
                tuple(assignment.holdout_ids),
            )
        )
    return fits


def queue_searches(planner: LoraClassifier, dataset: Any, assignment: Any) -> str:
    """Start every fit's search jobs before the first fit, so the pod's GPUs stay busy while a
    fit's final job (or a P6.3 fit's only job after its search) runs. The specs are the fits' own
    (:meth:`LoraClassifier.search_specs`), so each fit later finds its jobs queued or done under
    the same keys."""
    specs, labels = [], []
    for fold_id, _, folds, _ in _fits(assignment):
        for candidate, spec in zip(
            planner.candidates, planner.search_specs(dataset.truth, folds), strict=True
        ):
            specs.append(spec)
            labels.append(f"{fold_id} {candidate.name}")
    jobs = planner.runner.start(specs, labels)
    cached = sum(job.result is not None for job in jobs)
    return f"{len(jobs)} jobs, {cached} already in the cache"


def queue_finals(
    make_planner: Callable[[], LoraClassifier],
    dataset: Any,
    assignment: Any,
    progress: Callable[[str], None],
) -> threading.Thread:
    """In the background, queue each fit's final job as soon as its search has finished.

    The runner asks for a fit's final job only when it reaches that fit, after the previous fold's
    final job has returned, which leaves GPUs idle. Here every fit makes its own choice from its
    finished search, with the arm's own code (``_fit`` on the fit's training records and labels,
    as the runner gives them), and its final job (``_fixed_spec`` with the records the runner will
    ask it to predict) is submitted at once. The runner later finds each job running or done under
    the same key; nothing is computed twice."""

    def work() -> None:
        try:
            for fold_id, train_ids, folds, score_ids in _fits(assignment):
                planner = make_planner()
                data = dataset.subset(train_ids).blind()
                labels = [dataset.truth[r] for r in data.record_ids]
                context = FitContext(fold_id=fold_id, extras={SELECTION_FOLDS: folds})
                planner._fit(data, labels, context)
                readable = [r for r in dataset.subset(score_ids).record_ids if r in planner.texts]
                if readable:
                    planner.runner.start(
                        [planner._fixed_spec(planner._train, readable)], [f"{fold_id} final fit"]
                    )
                    progress(
                        f"{fold_id}: final fit queued as soon as its search ended "
                        f"({planner.chosen.name} × {planner.epochs} epoch(s))"
                    )
        except Exception as exc:  # noqa: BLE001 — the run itself still makes every job
            progress(f"queueing the final fits early stopped: {exc}; the run goes on as before")

    thread = threading.Thread(target=work, name="queue-finals", daemon=True)
    thread.start()
    return thread


# -- va finetune ----------------------------------------------------------------------------------


def finetune_health() -> int:
    try:
        _, health = _trainer()
    except FinetuneError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(_describe_health(health))
    print(json.dumps(health, indent=2))
    return 0


def finetune_cancel(keys: list[str], *, every: bool) -> int:
    """Stop jobs on the pod without touching the pod: each is marked cancelled, then its
    training process ends. The worker keeps running and frees the GPUs."""
    try:
        trainer = trainer_from_env()
        if every:
            health = trainer.health()
            keys = sorted(set(keys) | set((health.get("running") or {}).values()))
            keys += [k for k in health.get("queued_keys") or [] if k not in keys]
        if not keys:
            print("no job to cancel", file=sys.stderr)
            return 1
        for key in keys:
            reply = trainer.cancel(key)
            print(f"{key}: {reply.get('state')}{' (cancelled)' if reply.get('cancelled') else ''}")
    except FinetuneError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def finetune_smoke(args: argparse.Namespace, progress: Callable[[str], None]) -> int:
    """The timing gate (docs/pipelines.md §5): one fit on outer fold 0's first inner split.

    P4.2 runs the search fit of the first candidate in full — the very job the full run's search
    starts with, so the full run reads it from the cache. P6.3 times ``--max-steps`` steps and
    projects a whole fit. Both report the speed, the memory, where the adapters went, and how
    many texts were cut.
    """
    space = _space(args.label_space)
    if space is None:
        return 2
    try:
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        texts = _texts(args.arm, dataset, args.codebook)
        trainer = None
        if not args.cache_only:
            trainer, health = _trainer()
            progress(_describe_health(health))
        runner = FitRunner(
            trainer,
            FitCache(args.cache),
            cache_only=args.cache_only,
            poll_seconds=args.poll,
            report_seconds=60,
            progress=progress,
        )
        runner.register(texts)
        settings = _settings(args, args.arm)
        truth = dataset.truth
        fit_ids, score_ids = assignment.inner_train(0, 0), assignment.inner_test(0, 0)
        train = {r: truth[r] for r in fit_ids if r in texts}
        val = {r: truth[r] for r in score_ids if r in texts}
        candidate: Candidate = SEARCH_GRID[0]
        if args.arm == "p4.2":
            spec = build_spec(
                texts=texts,
                causes=space.causes,
                train=train,
                val=val,
                score=val,
                config=settings.job_config(candidate),
                mode="search",
                trainer=args.trainer,
            )
        else:
            sample = sorted(val)[:64]
            spec = build_spec(
                texts=texts,
                causes=space.causes,
                train=train,
                score=sample,
                config=settings.job_config(candidate, epochs=1),
                mode="fixed",
                trainer=args.trainer,
                max_steps=args.max_steps,
            )
        [result] = runner.run([spec], [f"smoke {args.arm} {candidate.name}"])
    except ERRORS as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for line in smoke_report(args.arm, result, settings, n_train=len(train)):
        print(line)
    return 0


def smoke_report(
    arm: str, result: dict[str, Any], settings: TrainSettings, *, n_train: int
) -> list[str]:
    """The smoke test's findings, in words, with the projected time per fit."""
    tps = float(result.get("tokens_per_second") or 0.0)
    steps = int(result.get("steps") or 0)
    tokens = int(result.get("train_tokens") or 0)
    per_record = tokens / max(steps * settings.batch_size, 1) if steps else 0.0
    if not per_record and n_train:
        epochs = int(result.get("epochs_trained") or 1)
        per_record = tokens / max(n_train * epochs, 1)
    lora = result.get("lora") or {}
    modules = lora.get("modules") or {}
    lines = [
        f"GPU: {result.get('gpu')}; peak memory {float(result.get('peak_memory_gb') or 0):.1f} GB",
        f"speed: {tps:,.0f} training tokens per second; about {per_record:,.0f} tokens per record",
        f"texts cut to fit: {result.get('truncated', 0)}",
        f"trainable parameters: {int(lora.get('trainable_parameters') or 0):,}; by part: "
        + (", ".join(f"{k} {v:,}" for k, v in sorted(modules.items())) or "none reported"),
        "adapters on the expert layers: "
        + ("yes" if modules.get("experts") else "NO — only attention and dense MLP carry them"),
        f"versions: {result.get('versions')}",
    ]
    if result.get("phases"):
        lines.append(
            "before training, seconds: "
            + ", ".join(f"{k} {v:g}" for k, v in result["phases"].items())
        )
    if result.get("epochs"):
        for entry in result["epochs"]:
            if "val_loss" in entry:
                lines.append(
                    f"epoch {entry['epoch']}: validation loss {entry['val_loss']:.3f}, "
                    f"agreement {entry['val_agreement']:.3f}"
                )
    if tps and per_record:
        per_fit = n_train * per_record * 3 / tps / 3600 * 1.1
        gate = PROPOSED_GATE_HOURS[arm]
        lines.append(
            f"projected: {per_fit:.2f} GPU-hours for a 3-epoch fit on {n_train} records "
            f"(10% added for validation and prediction)"
        )
        verdict = "within" if per_fit <= gate else "ABOVE"
        lines.append(
            f"timing gate (proposed, finetune-timing-gates): {gate:g} H100-hour(s) per fit — "
            f"{verdict}"
        )
    return lines


__all__ = ["FINETUNE_RECORD", "add_parsers", "dispatch", "smoke_report"]
