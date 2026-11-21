"""``va interpret``: the interpretability analysis on stored predictions.

The plan is docs/interpretability-plan.md.

    va interpret --data <file> --label-space phmrc_adult_gs34 --folds <fold file> \\
        --results <store> --set outer --method M2

Results go to ``<store>/../interp/<set>/`` unless ``--out`` says otherwise. ``--set holdout``
refuses to run until the decision ``interpretability-plan-frozen`` is recorded (plan §7.1).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from va.cv import RunError, check_fold_file
from va.folds import read_folds
from va.ingest import load_dataset
from va.interpret import m2, output
from va.interpret.data import SETS, InterpretError, load_bundle
from va.labels import get_label_space
from va.paths import InsideRepositoryError

METHODS = ("M2",)


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "interpret",
        help="the interpretability analysis on stored predictions (docs/interpretability-plan.md)",
    )
    p.add_argument("--data", required=True, help="the data file")
    p.add_argument("--label-space", required=True, help="label space id")
    p.add_argument("--folds", required=True, help="the fold file the runs were produced under")
    p.add_argument("--results", required=True, help="the result store's root folder")
    p.add_argument("--codebook", help="the data file's codebook, to check its columns")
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
        if args.method == "M2":
            results, records = {}, {}
            bundle = load_bundle(
                args.results,
                assignment.hash,
                dataset,
                args.record_set,
                ["P3", "P6.1.4", "P4.2", "P6.2.1"],
            )
            for pipeline in ("P6.1.4", "P6.2.1"):
                progress(f"M2: {pipeline} against P3, {args.bootstrap} bootstrap replicates")
                done = m2.decompose(bundle, pipeline, n_bootstrap=args.bootstrap)
                results[pipeline] = done["result"]
                records[pipeline] = done["records"]
                for line in m2.summary(done["result"]):
                    print(line)
            path = output.write(out, "M2", bundle, results, records)
    except (InterpretError, RunError, InsideRepositoryError, ValueError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"{args.method} on the {args.record_set} set ({bundle.n} cases): wrote {path}")
    return 0
