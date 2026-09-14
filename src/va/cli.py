"""Command-line entry point.

Inspection and self-check commands. Nothing here runs an arm; the runner arrives in M3.

    va --version
    va labels list
    va labels show phmrc_adult_gs34
    va labels verify phmrc_adult_gs34 --data <csv> --column gs_reporting
    va folds show <path>/folds_v1.csv
    va synth format-twin --out <folder outside the repository>
    va selfcheck
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence

from va import __version__
from va.contract import Stage, validate
from va.folds import FoldError, coverage_report, read_folds
from va.labels import available_label_spaces, get_label_space
from va.pipelines.null import NullRandom, NullUniform


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:2] == ["synth", "format-twin"]:
        # Its own argument parser; imported lazily so the rest of the CLI does not need rdata.
        from va.synth.build import main as build_format_twin

        return build_format_twin(arguments[2:])

    parser = argparse.ArgumentParser(prog="va", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"va {__version__}")
    sub = parser.add_subparsers(dest="command")

    labels = sub.add_parser("labels", help="inspect label spaces")
    labels_sub = labels.add_subparsers(dest="labels_command", required=True)
    labels_sub.add_parser("list", help="list label spaces shipped with the repo")
    show = labels_sub.add_parser("show", help="print a label space and its hash")
    show.add_argument("name")
    verify = labels_sub.add_parser(
        "verify", help="check a label space against the distinct values in a data file"
    )
    verify.add_argument("name")
    verify.add_argument("--data", required=True, help="path to a CSV")
    verify.add_argument("--column", required=True, help="column holding the gold-standard cause")
    verify.add_argument(
        "--encoding",
        default="latin-1",
        help="file encoding (default latin-1, which the IMMCMC codebook needs)",
    )

    folds = sub.add_parser("folds", help="inspect a fold file")
    folds_sub = folds.add_subparsers(dest="folds_command", required=True)
    folds_show = folds_sub.add_parser(
        "show", help="print a fold file's hash, configuration and per-stratum coverage"
    )
    folds_show.add_argument("path", help="path to folds_vN.csv")

    sub.add_parser("synth", help="build a stand-in dataset: va synth format-twin --out <folder>")

    sub.add_parser("selfcheck", help="run the null pipelines through the contract")

    args = parser.parse_args(arguments)

    if args.command == "labels":
        if args.labels_command == "list":
            code = 0
            for name in available_label_spaces():
                try:
                    space = get_label_space(name)
                except (FileNotFoundError, ValueError) as exc:
                    print(f"{name}  UNREADABLE: {exc}")
                    code = 1
                    continue
                mark = "verified" if space.verified else "UNVERIFIED"
                print(f"{name}  n={len(space):<3} hash={space.hash}  [{mark}]")
            return code
        if args.labels_command == "show":
            return _show_labels(args.name)
        if args.labels_command == "verify":
            return _verify_labels(args.name, args.data, args.column, args.encoding)

    if args.command == "folds" and args.folds_command == "show":
        return _show_folds(args.path)

    if args.command == "synth":
        print("usage: va synth format-twin --out <folder outside the repository> [--help]")
        return 2

    if args.command == "selfcheck":
        return _selfcheck()

    parser.print_help()
    return 1


def _strip_bom(field: str) -> str:
    """Drop a byte-order mark from a header field.

    A CSV exported from Excel often starts with a UTF-8 BOM, and read as latin-1 that turns
    the first header into 'ï»¿gs_reporting'. Without this, verifying a label space against
    such a file reports the column as missing when it is present — a confusing failure in
    the one command that gates every confirmatory run.
    """
    return field.lstrip("\ufeff\u00ef\u00bb\u00bf")


def _load_label_space(name: str):
    """The named label space, or ``None`` after printing why it cannot be loaded."""
    try:
        return get_label_space(name)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return None


def _show_labels(name: str) -> int:
    space = _load_label_space(name)
    if space is None:
        return 2
    print(f"{space.id} v{space.version}  n={len(space)}  hash={space.hash}")
    print(f"verified: {space.verified}")
    if space.source:
        print(f"source: {space.source.strip()}")
    for i, cause in enumerate(space.causes):
        print(f"{i:>3}  {cause}")
    return 0


def _verify_labels(name: str, data_path: str, column: str, encoding: str = "latin-1") -> int:
    space = _load_label_space(name)
    if space is None:
        return 2
    try:
        handle = open(data_path, encoding=encoding, newline="")
    except LookupError:
        print(f"unknown encoding {encoding!r}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"cannot read {data_path}: {exc}", file=sys.stderr)
        return 2
    try:
        with handle as fh:
            reader = csv.DictReader(fh)
            fieldnames = [_strip_bom(f) for f in (reader.fieldnames or [])]
            if column not in fieldnames:
                print(f"column {column!r} not in {data_path}", file=sys.stderr)
                print(f"columns found ({len(fieldnames)}): {fieldnames[:12]}", file=sys.stderr)
                if any(f.strip() == column for f in fieldnames):
                    print("  (a column matches after trimming whitespace)", file=sys.stderr)
                return 2
            key = (reader.fieldnames or [])[fieldnames.index(column)]
            observed = {row[key].strip() for row in reader if row.get(key) and row[key].strip()}
    except (UnicodeDecodeError, csv.Error) as exc:
        print(
            f"cannot read {data_path} as {encoding}: {exc}. Pass --encoding to match the file.",
            file=sys.stderr,
        )
        return 2

    declared = set(space.causes)
    missing = sorted(declared - observed)  # in the file, absent from the data
    extra = sorted(observed - declared)  # in the data, absent from the file

    print(f"label space {space.id} (n={len(space)}, hash={space.hash})")
    print(f"distinct values in {column}: {len(observed)}")
    if not missing and not extra:
        print("MATCH — set the label space's `verified: true` and record the data file's hash.")
        return 0
    if missing:
        print(f"\ndeclared but not observed ({len(missing)}):")
        for cause in missing:
            print(f"  - {cause}")
    if extra:
        print(f"\nobserved but not declared ({len(extra)}):")
        for cause in extra:
            print(f"  + {cause}")
    print(
        "\nMISMATCH — investigate before any confirmatory run. Do not silently edit the "
        "list to match: a difference here may be a real difference in the data release."
    )
    return 1


def _show_folds(path: str) -> int:
    """Print a fold file. Reading it also re-checks its hash against the meta file."""
    try:
        assignment = read_folds(path)
    except FoldError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(coverage_report(assignment))
    config = ", ".join(f"{key}={value}" for key, value in assignment.config.as_dict().items())
    print(f"\nconfig: {config}")
    if not assignment.stratum_names:
        print("\nStrata are shown as codes: this file was written with public_strata=false.")
    return 0


def _selfcheck() -> int:
    space = get_label_space("phmrc_adult_gs34")
    records = [f"selfcheck-{i:04d}" for i in range(100)]
    for pipeline in (NullUniform(space), NullRandom(space, seed=17)):
        pipeline.fit(records)
        predictions = pipeline.predict(records, stage=Stage.DEV)
        validate(predictions, space)
        top = predictions.top_cause(space)
        print(
            f"{pipeline.id:<18} n={len(predictions)} causes={predictions.n_causes} "
            f"distinct_top={len(set(top))} contract=ok"
        )
    print(f"label space {space.id} hash={space.hash} verified={space.verified}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
