"""``va interpret``: the interpretability analysis on stored predictions.

The plan is docs/interpretability-plan.md.

    va interpret --data <file> --label-space phmrc_adult_gs34 --folds <fold file> \\
        --results <store> --set outer --method M2

Results go to ``<store>/../interp/<set>/`` unless ``--out`` says otherwise. ``--set holdout``
refuses to run until the decision ``interpretability-plan-frozen`` is recorded (plan §7.1).
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable
from pathlib import Path

from va.cv import RunError, check_fold_file
from va.folds import read_folds
from va.ingest import load_dataset
from va.interpret import (
    m1,
    m2,
    m5,
    m7,
    m8,
    m9,
    output,
    replication,
    subgroups,
)
from va.interpret.data import SETS, InterpretError, load_bundle
from va.interpret.scope import SCOPE
from va.labels import get_label_space
from va.paths import InsideRepositoryError

#: Method -> its module in va.interpret. Each module has ``analyse`` (or ``decompose`` for M2)
#: and ``summary``. Modules load when a method runs (:func:`_module`), not when the CLI starts:
#: M10 needs scikit-learn, and ``va`` commands that do not use it (``va openva``,
#: ``va convert who2016``) must run without it.
MODULES = {
    "M1": "m1",
    "M2": "m2",
    "M3": "m3",
    "M4": "m4",
    "M5": "m5",
    "M6": "m6",
    "M7": "m7",
    "M8": "m8",
    "M10": "m10",
    "M11": "m11",
    "M12": "m12",
    "M13": "m13",
}
METHODS = (*MODULES, "all", "replication", "subgroups")


def _module(method: str):
    """The module of one method, imported on first use."""
    return importlib.import_module(f"va.interpret.{MODULES[method]}")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "interpret",
        help="the interpretability analysis on stored predictions (docs/interpretability-plan.md)",
    )
    p.add_argument("--data", required=True, help="the data file")
    p.add_argument("--label-space", required=True, help="label space id")
    p.add_argument("--folds", required=True, help="the fold file the runs were produced under")
    p.add_argument("--results", required=True, help="the result store's root folder")
    p.add_argument(
        "--codebook", help="the data file's codebook: checks its columns; M7 takes question texts"
    )
    p.add_argument(
        "--words",
        help="M8: the IHME adult release with the word_* columns (IHME_PHMRC_VA_DATA_ADULT_...csv)",
    )
    p.add_argument(
        "--set",
        required=True,
        choices=SETS,
        dest="record_set",
        help="outer: the pooled outer folds; holdout: only after the freeze",
    )
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--out", help="where results go (default: <results>/../interp)")
    p.add_argument(
        "--bootstrap",
        type=int,
        default=10_000,
        help="bootstrap replicates (default 10,000; fewer only for a quick look)",
    )


def dispatch(args: argparse.Namespace, progress: Callable[[str], None]) -> int | None:
    if args.command != "interpret":
        return None
    return run(args, progress)


def run(args: argparse.Namespace, progress: Callable[[str], None]) -> int:
    out = Path(args.out) if args.out else Path(args.results).resolve().parent / "interp"
    try:
        space = get_label_space(args.label_space)
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        bundle = load_bundle(
            args.results,
            assignment.hash,
            dataset,
            args.record_set,
            SCOPE,
            assignment=assignment,
        )
        if args.method == "subgroups":
            extra = load_bundle(
                args.results,
                assignment.hash,
                dataset,
                args.record_set,
                subgroups.RUNS,
                runs=subgroups.RUNS,
            )
            result = subgroups.analyse(extra, dataset, n_bootstrap=args.bootstrap)["result"]
            for line in subgroups.summary(result):
                print(line)
            print(f"wrote {output.write(out, 'SUBGROUPS', extra, result)}")
            return 0
        if args.method == "replication":
            if args.record_set != "holdout":
                raise InterpretError("the replication table compares the holdout with the folds")
            rows = replication.table(out)
            for line in replication.summary(rows):
                print(line)
            print(f"wrote {output.write(out, 'REPLICATION', bundle, {'rows': rows})}")
            return 0
        methods = list(MODULES) if args.method == "all" else [args.method]
        paths = []
        for method in methods:
            progress(
                f"{method} on the {args.record_set} set, {args.bootstrap} bootstrap replicates"
            )
            if method == "M8" and not args.words:
                progress("M8 skipped: it needs --words")
                continue
            results, records = _run_method(method, bundle, dataset, args, assignment)
            for line in _module(method).summary(results):
                print(line)
            paths.append(output.write(out, method, bundle, results, records))
    except (InterpretError, RunError, InsideRepositoryError, ValueError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for path in paths:
        print(f"wrote {path}")
    return 0


def _run_method(
    method: str, bundle, dataset, args: argparse.Namespace, assignment=None
) -> tuple[dict, dict]:
    """Run one method; returns (results, record lists). On the holdout, M1, M5 and M7 read the
    final models refitted from the store (va.interpret.final), and M10 scores the surrogate
    fitted on the outer folds."""
    from va.interpret import final

    n = args.bootstrap
    holdout = bundle.set_name == "holdout"
    scheme = bundle.fold_scheme_hash
    if method == "M2":
        results, records = {}, {}
        for pipeline in ("P6.1.4", "P6.2.1"):
            done = m2.decompose(bundle, pipeline, n_bootstrap=n)
            results[pipeline], records[pipeline] = done["result"], done["records"]
        return results, records
    if method == "M1":
        refits = None
        if holdout:
            refits = {
                role: final.importance(
                    final.refit_combiner(
                        args.results, scheme, dataset, assignment, role, "holdout-model"
                    ),
                    dataset,
                )
                for role in ("P6.1.4", "P6.1.0-trained")
            }
        done = m1.analyse(bundle, args.results, refits)
    elif method == "M5":
        if holdout:
            refit = final.refit_combiner(
                args.results, scheme, dataset, assignment, "P6.1.4", "holdout-model"
            )
            reading = m5.read_model(refit.model, bundle.label_space) if refit.reproduced else None
            return {
                "fusion": "P6.1.4",
                "final_model": {
                    "chosen": refit.chosen,
                    "max_difference_from_stored": refit.max_difference,
                    "reproduced": refit.reproduced,
                    "reading": reading,
                },
            }, {}
        done = m5.analyse(args.results, scheme, dataset.truth, bundle.label_space)
    elif method == "M7":
        imp = None
        if holdout:
            imp = final.importance(
                final.refit_p3(args.results, scheme, dataset, assignment, "holdout-model"),
                dataset,
            )
        done = m7.analyse(bundle, args.results, args.codebook, imp)
    elif method == "M8":
        done = m8.analyse(bundle, args.words, n_bootstrap=n)
    elif method == "M10":
        m10 = _module("M10")
        if holdout:
            outer = load_bundle(args.results, scheme, dataset, "outer", ["P3.2-claude"])
            done = m10.holdout_fidelity(outer, bundle, dataset, n_bootstrap=n)
        else:
            done = m10.analyse(bundle, dataset, n_bootstrap=n)
    else:
        done = _module(method).analyse(bundle, n_bootstrap=n)
    return done["result"], done.get("records") or {}


# -- va deletion --------------------------------------------------------------------------------


def add_deletion_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "deletion", help="M9, the deletion test: draw the samples, then run (plan appendix)"
    )
    steps = p.add_subparsers(dest="deletion_command", required=True)
    for name, text in (
        ("draw", "draw the outer-fold samples once (appendix A.4)"),
        ("run", "ask the model under each condition; --dry-run checks and builds, asks nothing"),
    ):
        step = steps.add_parser(name, help=text)
        step.add_argument("--data", required=True)
        step.add_argument("--label-space", required=True)
        step.add_argument("--folds", required=True)
        step.add_argument("--results", required=True)
        step.add_argument("--codebook", required=True, help="the codebook (question texts)")
        step.add_argument("--out", help="default: <results>/../interp")
        step.add_argument(
            "--set",
            choices=SETS,
            default="outer",
            dest="record_set",
            help="outer (default), or holdout: M9a's holdout sample, only after the freeze",
        )
        if name == "run":
            step.add_argument("--test", required=True, choices=sorted(m9.TESTS))
            step.add_argument("--pilot", action="store_true", help="the pilot cases only")
            step.add_argument("--dry-run", action="store_true", help="check and build; no call")
            step.add_argument("--cache", default=str(m9.DEFAULT_CACHE), help="deletion answers")
            step.add_argument("--concurrency", type=int, default=16)


def dispatch_deletion(args: argparse.Namespace, progress: Callable[[str], None]) -> int | None:
    if args.command != "deletion":
        return None
    out = Path(args.out) if args.out else Path(args.results).resolve().parent / "interp"
    try:
        space = get_label_space(args.label_space)
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        bundle = load_bundle(
            args.results,
            assignment.hash,
            dataset,
            args.record_set,
            ["P3", "P6.1.4", "P6.2.1", "P3.2-claude"],
            assignment=assignment,
        )
        if args.deletion_command == "draw" and args.record_set == "holdout":
            samples = m9.draw_holdout_sample(assignment.holdout_ids)
            path = m9.write_samples(out, samples, "holdout")
            print(f"drew {m9.HOLDOUT_SAMPLE} 100 holdout cases; wrote {path}")
            return 0
        if args.deletion_command == "draw":
            samples = m9.draw_samples(bundle)
            path = m9.write_samples(out, samples)
            print(
                f"{samples['eligible_rescued']} rescued cases qualify; drew "
                + ", ".join(f"{k} {len(v)}" for k, v in samples.items() if isinstance(v, list))
                + f"; wrote {path}"
            )
            return 0
        return _deletion_run(args, out, dataset, bundle, assignment.hash, progress)
    except (InterpretError, RunError, InsideRepositoryError, ValueError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _deletion_run(args, out, dataset, bundle, scheme, progress) -> int:
    import json

    from va.llm import (
        AnswerCache,
        CacheOnlyBackend,
        anthropic_backend_from_env,
        backend_from_env,
    )

    role, conditions, sample_names = m9.TESTS[args.test]
    holdout = args.record_set == "holdout"
    if holdout:
        if args.test != "m9a":
            raise InterpretError("only M9a runs on the holdout (plan §7.2)")
        sample_names = (m9.HOLDOUT_SAMPLE,)
    record = m9.read_samples(out, args.record_set)
    groups = {}
    for name in sample_names:
        ids = record["samples"][name]
        groups.update(dict.fromkeys(ids[: m9.PILOT[name]] if args.pilot else ids, name))
    config = m9.stored_config(args.results, role, scheme)
    cache = AnswerCache(args.cache)
    if args.dry_run:
        backend = CacheOnlyBackend([config["model"]])
    elif role.startswith("P3.2-claude"):
        backend = anthropic_backend_from_env(
            label_space=dataset.label_space.id,
            batch=True,
            notify=lambda line: print(line, file=sys.stderr, flush=True),
            journal=Path(args.cache) / "anthropic-batches.jsonl",
        )
    else:
        backend = backend_from_env()
    arm = m9.make_arm(
        role, config, dataset, args.codebook, backend, cache, concurrency=args.concurrency
    )
    asks, cases = m9.prepare(arm, dataset, list(groups), conditions, AnswerCache())
    built = {
        c: sum(case["conditions"].get(c, False) for case in cases.values()) for c in conditions
    }
    label = f"{args.test}{'-pilot' if args.pilot else ''}"
    print(
        f"{label}: {len(groups)} cases, {len(asks)} calls; built per condition: {built}; "
        f"samples {record['hash']}; {role} config {arm.config_hash} matches the stored run"
    )
    if args.dry_run:
        print("dry run: nothing sent")
        return 0
    arm.check_backend()
    answers = m9.ask_all(arm, asks, progress)
    payload = {
        "test": args.test,
        "pilot": args.pilot,
        "role": role,
        "samples_hash": record["hash"],
        "conditions": list(conditions),
        "stats": arm.stats.as_dict(),
        "cases": {
            rid: {
                "group": groups[rid],
                "counts": cases[rid]["counts"],
                "built": cases[rid]["conditions"],
                "answers": {c: answers.get(f"{rid}#{c}") for c in conditions},
            }
            for rid in groups
        },
    }
    base = Path(out).resolve() / args.record_set / "records"
    base.mkdir(parents=True, exist_ok=True)
    (base / f"{label}-answers.json").write_text(json.dumps(payload, indent=2) + "\n")
    result = m9.analyse(payload, bundle, role)
    for line in m9.summary(result):
        print(line)
    print(f"wrote {output.write(out, label.upper(), bundle, result)}")
    return 0
