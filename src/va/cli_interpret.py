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
from va.interpret import m1, m2, m3, m4, m5, m6, m7, m8, m10, m11, m12, m13, output
from va.interpret.data import SETS, InterpretError, load_bundle
from va.interpret.scope import SCOPE
from va.labels import get_label_space
from va.paths import InsideRepositoryError

#: Method -> its module. Each module has ``analyse`` (or ``decompose`` for M2) and ``summary``.
MODULES = {
    "M1": m1,
    "M2": m2,
    "M3": m3,
    "M4": m4,
    "M5": m5,
    "M6": m6,
    "M7": m7,
    "M8": m8,
    "M10": m10,
    "M11": m11,
    "M12": m12,
    "M13": m13,
}
METHODS = (*MODULES, "all")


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
        methods = list(MODULES) if args.method == "all" else [args.method]
        paths = []
        for method in methods:
            progress(
                f"{method} on the {args.record_set} set, {args.bootstrap} bootstrap replicates"
            )
            if method == "M8" and not args.words:
                progress("M8 skipped: it needs --words")
                continue
            results, records = _run_method(method, bundle, dataset, args)
            for line in MODULES[method].summary(results):
                print(line)
            paths.append(output.write(out, method, bundle, results, records))
    except (InterpretError, RunError, InsideRepositoryError, ValueError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for path in paths:
        print(f"wrote {path}")
    return 0


def _run_method(method: str, bundle, dataset, args: argparse.Namespace) -> tuple[dict, dict]:
    """Run one method; returns (results, record lists)."""
    n = args.bootstrap
    if method == "M2":
        results, records = {}, {}
        for pipeline in ("P6.1.4", "P6.2.1"):
            done = m2.decompose(bundle, pipeline, n_bootstrap=n)
            results[pipeline], records[pipeline] = done["result"], done["records"]
        return results, records
    if method == "M1":
        done = m1.analyse(bundle, args.results)
    elif method == "M5":
        if bundle.set_name != "outer":
            return {"status": "the holdout model's refit comes in Phase F (plan §7.2)"}, {}
        done = m5.analyse(args.results, bundle.fold_scheme_hash, dataset.truth, bundle.label_space)
    elif method == "M7":
        done = m7.analyse(bundle, args.results, args.codebook)
    elif method == "M8":
        done = m8.analyse(bundle, args.words, n_bootstrap=n)
    elif method == "M10":
        done = m10.analyse(bundle, dataset, n_bootstrap=n)
    else:
        done = MODULES[method].analyse(bundle, n_bootstrap=n)
    return done["result"], done.get("records") or {}
