"""Templates for a model package's input files, written from the package itself.

For each file the user supplies (a package's one upload file, or else each input file), the user
gets:

* ``<template>.csv``: the header only, the exact layout of the training file. No records.
* ``<template stem>_dictionary.csv``: one row per column, in the header's order: its position,
  name, question, what to enter, whether it may be blank, and whether the model reads it.

and, once for the package, ``how_to_fill_in.md``: a page saying which files the pipeline needs
and how to fill them in. Everything comes from ``package.yaml``, so a template always matches the
model it is used with; none of it is ever written into the repository's tracked files.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path

from va.package import Column, InputFile, Package, load_package

DICTIONARY_FIELDS = (
    "position",
    "column",
    "question",
    "what_to_enter",
    "may_be_blank",
    "read_by_the_model",
)
HOW_TO = "how_to_fill_in.md"


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def what_to_enter(column: Column) -> str:
    """What a user puts in a cell of this column, in plain words."""
    if column.type == "id":
        return (
            "The record's id: filled in every row, and each id only once in the file. It "
            "matches the records to their results; the model does not read it."
        )
    if column.type == "constant":
        return f"Always {column.allowed[0]}."
    if column.type == "label":
        return "Leave blank. Kept so the layout equals the training file; the tool never reads it."
    if column.type == "category":
        values = ", ".join(column.allowed)
        return f"One of: {values}." + (" Or leave blank." if column.blank else "")
    if column.type == "number":
        unit = f" {column.unit}" if column.unit else ""
        if column.range is None:
            text = "A number" + (f", in {column.unit}" if column.unit else "")
        else:
            low, high = (_number(v) for v in column.range)
            text = f"A number from {low} to {high}{unit}"
        if column.allowed:
            text += ", or " + " or ".join(column.allowed)
        return text + "." + (" Or leave blank." if column.blank else "")
    if not column.read:
        return "Any value, or blank: the model does not read this column."
    return "Free text." + (" Or leave blank." if column.blank else "")


def header_csv(item: InputFile) -> str:
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerow(item.header)
    return buffer.getvalue()


def dictionary_csv(item: InputFile) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(DICTIONARY_FIELDS)
    for position, column in enumerate(item.columns, start=1):
        writer.writerow(
            [
                position,
                column.name,
                column.question,
                what_to_enter(column),
                "yes" if column.blank else "no",
                "yes" if column.read else "no",
            ]
        )
    return buffer.getvalue()


def dictionary_name(item: InputFile) -> str:
    return f"{Path(item.template).stem}_dictionary.csv"


def how_to_fill_in(package: Package) -> str:
    """The one-page guide to the package's input files, in Markdown."""
    files = package.user_files
    title = package.card.get("title")
    name = title if isinstance(title, str) and title else package.pipeline
    lines = [
        f"# How to fill in the template: {name} analysis",
        "",
        "One file, filled in and uploaded:"
        if len(files) == 1
        else f"{len(files)} files, filled in and uploaded together:",
        "",
    ]
    for item in files:
        lines.append(
            f"- **{item.template}** ({len(item.columns)} columns), described in "
            f"{dictionary_name(item)}. {item.description}"
        )
    lines += [
        "",
        "## Rules",
        "",
        "1. One row per death, below the header."
        + (
            " The tool builds the files the models were trained on from this one file."
            if package.upload is not None
            else ""
        ),
        "2. Keep the header exactly as it is: the same column names, in the same order. Do not "
        "add, remove, rename or move a column. A file whose header differs is refused.",
        "3. Fill each cell as the dictionary's `what_to_enter` says. A record with a value the "
        "model never saw in training is refused, with the reason, and the other records go on.",
        f"4. Only adults: age 15 or over. The id column ({files[0].key}) is filled in every row "
        "and each id appears once.",
    ]
    rule = 5
    if len(files) > 1:
        lines.append(
            f"{rule}. Every file holds the same deaths: the same ids in the id column of each file."
        )
        rule += 1
    lines += [
        f"{rule}. Columns the dictionary marks as not read by the model (`read_by_the_model` = no) "
        "must still be there; their values are ignored.",
        f"{rule + 1}. Save as CSV in UTF-8 with commas between values. In Excel: File, Save As, "
        "'CSV UTF-8 (Comma delimited)'. Some regional settings save with semicolons; such a file "
        "is refused.",
        "",
        "Before anything runs, the tool checks the file and shows what it refused and why."
        if len(files) == 1
        else "Before anything runs, the tool checks the files and shows what it refused and why.",
        "",
    ]
    return "\n".join(lines)


def write_templates(package: Package, out: Path) -> list[Path]:
    """Write every template file for ``package`` into ``out``; never over an existing file."""
    out.mkdir(parents=True, exist_ok=True)
    contents: list[tuple[str, str]] = []
    for item in package.user_files:
        contents.append((item.template, header_csv(item)))
        contents.append((dictionary_name(item), dictionary_csv(item)))
    contents.append((HOW_TO, how_to_fill_in(package)))
    targets = [out / name for name, _ in contents]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise FileExistsError(f"{out} already holds {existing}; choose another folder")
    for path, (_, text) in zip(targets, contents, strict=True):
        # utf-8-sig: Excel on Windows reads a UTF-8 file without a BOM as the local code page.
        encoding = "utf-8-sig" if path.suffix == ".csv" else "utf-8"
        path.write_text(text, encoding=encoding, newline="")
    return targets


def main(argv: Sequence[str]) -> int:
    import argparse
    import sys

    from va.package import PackageError

    parser = argparse.ArgumentParser(
        prog="va package template", description="write a package's input templates"
    )
    parser.add_argument("package", type=Path, help="the package folder")
    parser.add_argument("--out", type=Path, required=True, help="the folder to write them into")
    args = parser.parse_args(list(argv))
    try:
        written = write_templates(load_package(args.package), args.out)
    except (PackageError, FileExistsError, OSError) as exc:
        print(f"Templates not written: {exc}", file=sys.stderr)
        return 2
    for path in written:
        print(path)
    return 0
