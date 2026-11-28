"""Input checks: the user's files against the package's exact training layout, before any run.

File-level failures refuse the whole run before any model or Claude call. Record-level failures
exclude that record, with the reason, and the other records go on (design, section 3):

==== ================================================================================ =========
Rule What is checked                                                                  Failure
==== ================================================================================ =========
F1   the file reads as UTF-8 CSV (a byte-order mark is fine), has a header and at     file
     least one row, every row has as many cells as the header, no column name twice
F2   the header equals the template's exactly: same names, same order                 file
F3   the id is filled and unique in each file; every file holds the same ids          file
F4   every constant column holds its one value in every row                           file
F5   a column where no record has an allowed value (a sign the file is mapped wrong)  file
R1   each cell fits its column: categories only the values seen in training (D11),    record
     numbers within range, blank only where the column allows it
R2   adult: age known and 15 or over, as in training                                  record
R3   the narrative has at least the content words the column requires                record
==== ================================================================================ =========

For a package with an upload (D18), the rules run twice: on the user's one file, each column
against the values seen in training; then, for the records that pass, on the files derived from
it (``va/derive.py``), so the age rule, the narrative rule and the training values of every
derived column apply as before. A reason found in a derived file names the user's columns it
comes from.

The report names columns and rules and counts records; it never repeats a cell's value. It is
record-level data (it lists the excluded records' ids), so it is written outside the repository.
C1, the check that the accepted records encode to exactly the model's feature columns, runs when
the adapter predicts (``va/adapters/classifier.py``).
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from va.ingest import Columns
from va.narrative_words import content_word_count
from va.package import Column, InputFile, Package
from va.paths import refuse_inside_repository

#: The adult cut-off the harness applies (``va/population.py``).
ADULT_AGE = 15.0
#: F5 applies from this many records up. In a smaller file, every record failing one column says
#: nothing about the file's mapping, so each record gets its own R1 reason instead.
F5_MIN_RECORDS = 5
#: How many names a message lists before it says "and N more".
LIST_LIMIT = 8

#: Counts a narrative's content words for R3: the rule that admitted the PHMRC training narratives
#: (``va/narrative_words.py``, a port of ``build_joined.content_word_count``). Tests may swap it.
ContentWords = Callable[[str], int]
CONTENT_WORDS: ContentWords | None = content_word_count


@dataclass
class FileReport:
    """What the checks found in one input file."""

    input_id: str
    path: str
    rows: int = 0
    refused: list[str] = field(default_factory=list)
    #: Records failing each column (R1), by column name.
    column_failures: dict[str, int] = field(default_factory=dict)


@dataclass
class CheckReport:
    """The whole check: which records go on, which are excluded and why, and file refusals."""

    package: str
    files: list[FileReport]
    accepted: list[str] = field(default_factory=list)
    #: Record id → the reasons it is excluded (rule and column, never the value).
    excluded: dict[str, list[str]] = field(default_factory=dict)

    @property
    def refused(self) -> bool:
        return any(f.refused for f in self.files)

    def reason_counts(self) -> Counter[str]:
        return Counter(reason for reasons in self.excluded.values() for reason in reasons)

    def as_dict(self) -> dict[str, Any]:
        return {
            "package": self.package,
            "refused": self.refused,
            "files": [vars(f) for f in self.files],
            "accepted": len(self.accepted),
            "excluded": len(self.excluded),
            "reasons": dict(self.reason_counts().most_common()),
            "excluded_records": self.excluded,
        }

    def summary(self, *, records: int = 10) -> str:
        lines = []
        for f in self.files:
            state = "REFUSED" if f.refused else "read"
            lines.append(f"{f.input_id}: {f.path}: {f.rows} records, {state}")
            lines += [f"  {reason}" for reason in f.refused]
        if self.refused:
            lines.append("Nothing will run: fix the file(s) above and check again.")
            return "\n".join(lines)
        lines.append(
            f"{len(self.accepted)} records will be predicted, {len(self.excluded)} excluded"
        )
        for reason, n in self.reason_counts().most_common():
            lines.append(f"  {n:>6}  {reason}")
        shown = list(self.excluded.items())[:records]
        if shown:
            lines.append("Excluded records (first ones):")
            lines += [f"  {rid}: {'; '.join(reasons)}" for rid, reasons in shown]
        return "\n".join(lines)


def _names(names: Sequence[str]) -> str:
    names = list(names)
    head = ", ".join(names[:LIST_LIMIT])
    return head + (f" and {len(names) - LIST_LIMIT} more" if len(names) > LIST_LIMIT else "")


def _read(path: Path, report: FileReport) -> tuple[list[str], list[list[str]]] | None:
    """F1: the file as a header and rows, or None (with the reason in the report)."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        report.refused.append(
            "F1: the file is not UTF-8. Save it as 'CSV UTF-8 (Comma delimited)'."
        )
        return None
    except OSError as exc:
        report.refused.append(f"F1: the file cannot be read: {exc.strerror or exc}")
        return None
    try:
        table = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error as exc:
        report.refused.append(f"F1: the file is not valid CSV: {exc}")
        return None
    while table and not any(cell.strip() for cell in table[-1]):
        table.pop()  # trailing empty lines
    if not table:
        report.refused.append("F1: the file is empty.")
        return None
    header, rows = [h.strip() for h in table[0]], table[1:]
    if len(header) == 1 and ";" in header[0]:
        report.refused.append(
            "F1: the values are separated by semicolons, not commas. Save it as "
            "'CSV UTF-8 (Comma delimited)'."
        )
        return None
    twice = sorted({h for h in header if header.count(h) > 1})
    if twice:
        report.refused.append(f"F1: column names appear twice: {_names(twice)}")
    if not rows:
        report.refused.append("F1: the file has a header but no records.")
    ragged = [i + 2 for i, row in enumerate(rows) if len(row) != len(header)]
    if ragged:
        lines = _names([str(n) for n in ragged])
        report.refused.append(
            f"F1: {len(ragged)} lines do not have {len(header)} cells (lines {lines})"
        )
    report.rows = len(rows)
    return None if report.refused else (header, rows)


def _check_header(header: list[str], item: InputFile, report: FileReport) -> bool:
    """F2: the header equals the template's, name for name and position for position."""
    expected = list(item.header)
    if header == expected:
        return True
    missing = [n for n in expected if n not in header]
    extra = [n for n in header if n not in expected]
    if missing:
        report.refused.append(f"F2: columns missing: {_names(missing)}")
    if extra:
        report.refused.append(f"F2: columns not in the template: {_names(extra)}")
    if not missing and not extra:
        moved = [n for i, n in enumerate(header) if expected[i] != n]
        report.refused.append(
            f"F2: columns are in another order than the template's: {_names(moved)}"
        )
    return False


def _fits(column: Column, value: str) -> bool:
    """R1: whether one cell fits its column's specification."""
    if value == "":
        return column.blank
    if column.type in ("label", "id", "constant"):
        return True  # labels are never read; ids and constants are checked by F3 and F4
    if column.type == "text":
        return True
    if column.type == "category":
        return value in column.allowed
    if column.type == "number":
        if value in column.allowed:
            return True
        try:
            number = float(value)
        except ValueError:
            return False
        if not math.isfinite(number):
            return False
        return column.range is None or column.range[0] <= number <= column.range[1]
    return False


def _records(
    item: InputFile, path: Path, file_report: FileReport
) -> tuple[list[str], list[dict[str, str]]] | None:
    """F1-F4 on one file: its ids and records (cells trimmed), or None if refused."""
    read = _read(Path(path), file_report)
    if read is None:
        return None
    header, rows = read
    if not _check_header(header, item, file_report):
        return None
    records = [dict(zip(header, (cell.strip() for cell in row), strict=True)) for row in rows]
    ids = [r[item.key] for r in records]
    blank = sum(1 for i in ids if not i)
    repeated = sorted(i for i, n in Counter(ids).items() if i and n > 1)
    if blank:
        file_report.refused.append(f"F3: {blank} records have no id in {item.key}")
    if repeated:
        file_report.refused.append(
            f"F3: {len(repeated)} ids appear more than once in {item.key}: {_names(repeated)}"
        )
    for column in item.columns:
        if column.type == "constant":
            wrong = sum(1 for r in records if r[column.name] != column.allowed[0])
            if wrong:
                file_report.refused.append(
                    f"F4: {wrong} records do not have {column.allowed[0]} in {column.name}"
                )
    return ids, records


def _record_rules(
    items: Sequence[InputFile],
    tables: Mapping[str, tuple[list[str], list[dict[str, str]]]],
    reports: Mapping[str, FileReport],
    reasons: dict[str, list[str]],
    name_of: Callable[[str, str], str] = lambda input_id, name: name,
) -> None:
    """R1-R3 on every record, and F5; reasons are added to ``reasons`` by record id."""
    columns = Columns()
    for item in items:
        ids, records = tables[item.id]
        file_report = reports[item.id]
        for column in item.columns:
            if column.type in ("id", "constant", "label"):
                continue
            shown = name_of(item.id, column.name)
            is_age = column.name == columns.age and column.type == "number"
            failing = 0
            for rid, record in zip(ids, records, strict=True):
                value = record[column.name]
                if is_age:
                    try:
                        age = float(value) if value else None
                    except ValueError:
                        age = None
                    if age is None or not math.isfinite(age):
                        reasons[rid].append(f"R2: age unknown ({shown})")
                        failing += 1
                        continue
                    if age < ADULT_AGE:
                        reasons[rid].append(f"R2: under {ADULT_AGE:g} ({shown})")
                        failing += 1
                        continue
                if not _fits(column, value):
                    reasons[rid].append(f"R1: {shown}: {_rule(column, value)}")
                    failing += 1
                elif column.min_content_words and column.read:
                    if CONTENT_WORDS is None:
                        raise ValueError(
                            f"{column.name} asks for content words, and this tool has no counter"
                        )
                    if CONTENT_WORDS(value) < column.min_content_words:
                        reasons[rid].append(
                            f"R3: fewer than {column.min_content_words} content words in {shown}"
                        )
                        failing += 1
            if failing:
                file_report.column_failures[shown] = (
                    file_report.column_failures.get(shown, 0) + failing
                )
            if len(records) >= F5_MIN_RECORDS and failing == len(records) and not is_age:
                file_report.refused.append(
                    f"F5: no record has an allowed value in {shown}: is the file in the "
                    "template's layout?"
                )


def check_inputs(package: Package, files: Mapping[str, Path]) -> CheckReport:
    """Check the user's files against ``package``; nothing is predicted or sent anywhere."""
    if package.upload is not None:
        return _check_upload(package, files)
    expected = [item.id for item in package.inputs]
    if sorted(files) != sorted(expected):
        raise ValueError(f"{package.name} needs the files {expected}, given {sorted(files)}")
    reports = {item.id: FileReport(item.id, str(files[item.id])) for item in package.inputs}
    report = CheckReport(package.name, [reports[i] for i in expected])
    tables: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
    for item in package.inputs:
        table = _records(item, Path(files[item.id]), reports[item.id])
        if table is not None:
            tables[item.id] = table
    if report.refused:
        return report
    id_sets = {input_id: set(ids) for input_id, (ids, _) in tables.items()}
    first = expected[0]
    for input_id in expected[1:]:
        only_first = id_sets[first] - id_sets[input_id]
        only_other = id_sets[input_id] - id_sets[first]
        if only_first or only_other:
            reports[input_id].refused.append(
                f"F3: the files hold different deaths: {len(only_first)} ids only in {first}, "
                f"{len(only_other)} only in {input_id}"
            )
    if report.refused:
        return report
    reasons: dict[str, list[str]] = {rid: [] for rid in tables[first][0]}
    _record_rules(package.inputs, tables, reports, reasons)
    if report.refused:
        return report
    for rid in tables[first][0]:
        if reasons[rid]:
            report.excluded[rid] = reasons[rid]
        else:
            report.accepted.append(rid)
    return report


def _check_upload(package: Package, files: Mapping[str, Path]) -> CheckReport:
    """The one file, then the files derived from it (D18)."""
    from va.derive import deriver

    upload = package.upload
    if sorted(files) != [upload.id]:
        raise ValueError(f"{package.name} needs the one file {upload.id!r}, given {sorted(files)}")
    file_report = FileReport(upload.id, str(files[upload.id]))
    report = CheckReport(package.name, [file_report])
    table = _records(upload, Path(files[upload.id]), file_report)
    if table is None or report.refused:
        return report
    ids, records = table
    reasons: dict[str, list[str]] = {rid: [] for rid in ids}
    _record_rules([upload], {upload.id: table}, {upload.id: file_report}, reasons)
    if report.refused:
        return report
    method = deriver(upload.derive)
    passing = [(rid, r) for rid, r in zip(ids, records, strict=True) if not reasons[rid]]
    derived = method.derive([r for _, r in passing], package.inputs)
    derived_ids = [rid for rid, _ in passing]
    tables = {item.id: (derived_ids, derived[item.id]) for item in package.inputs}
    # Findings in a derived file are reported on the user's file, under its columns' names.
    shared = {item.id: file_report for item in package.inputs}

    def name_of(input_id: str, name: str) -> str:
        return "/".join(method.sources(input_id, name)) or name

    _record_rules(package.inputs, tables, shared, reasons, name_of)
    if report.refused:
        return report
    for rid in ids:
        if reasons[rid]:
            report.excluded[rid] = list(dict.fromkeys(reasons[rid]))
        else:
            report.accepted.append(rid)
    return report


def _rule(column: Column, value: str) -> str:
    """Why a cell failed, without repeating the value."""
    if value == "":
        return "blank, and the column must be filled"
    if column.type == "category":
        return "a value not seen in training"
    if column.type == "number":
        if column.range is None:
            return "not a number"
        low, high = column.range
        return f"not a number from {low:g} to {high:g}"
    return "not allowed"


def write_accepted(
    package: Package, files: Mapping[str, Path], report: CheckReport, out: Path
) -> dict[str, Path]:
    """The accepted records of each file, in the training layout, for prediction.

    With an upload, the accepted records are derived again from the user's file (D18).

    Written as UTF-8 without a byte-order mark, in the file's original row order, cells as given
    (trimmed). ``out`` is a run folder, outside the repository.
    """
    if report.refused:
        raise ValueError("the input was refused; nothing is written for prediction")
    out = refuse_inside_repository(out, "Checked input records")
    out.mkdir(parents=True, exist_ok=True)
    keep = set(report.accepted)
    written = {}
    if package.upload is not None:
        from va.derive import deriver

        upload = package.upload
        table = _records(upload, Path(files[upload.id]), FileReport(upload.id, ""))
        if table is None:
            raise ValueError("the input cannot be read again; check it again")
        records = [r for rid, r in zip(*table, strict=True) if rid in keep]
        derived = deriver(upload.derive).derive(records, package.inputs)
        for item in package.inputs:
            path = out / f"checked_{item.id}.csv"
            with path.open("x", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=item.header, lineterminator="\n")
                writer.writeheader()
                writer.writerows(derived[item.id])
            written[item.id] = path
        return written
    for item in package.inputs:
        text = Path(files[item.id]).read_bytes().decode("utf-8-sig")
        table = list(csv.reader(io.StringIO(text, newline="")))
        header = [h.strip() for h in table[0]]
        key = header.index(item.key)
        path = out / f"checked_{item.template}"
        with path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            for row in table[1:]:
                if len(row) == len(header) and row[key].strip() in keep:
                    writer.writerow([cell.strip() for cell in row])
        written[item.id] = path
    return written


def main(argv: Sequence[str]) -> int:
    import argparse
    import sys

    from va.package import PackageError, load_package

    parser = argparse.ArgumentParser(
        prog="va package check-input",
        description="check input files against a package's exact training layout",
    )
    parser.add_argument("package", type=Path)
    parser.add_argument(
        "files",
        nargs="+",
        metavar="INPUT=FILE",
        help="each file the user supplies, e.g. main=deaths.csv",
    )
    parser.add_argument("--report", type=Path, help="also write the report as JSON here")
    args = parser.parse_args(list(argv))
    try:
        package = load_package(args.package)
        files = {}
        for pair in args.files:
            name, sep, value = pair.partition("=")
            if not sep or not name or not value:
                parser.error(f"{pair!r} is not INPUT=FILE")
            files[name] = Path(value)
        report = check_inputs(package, files)
    except (PackageError, ValueError) as exc:
        print(f"Check failed: {exc}", file=sys.stderr)
        return 2
    print(report.summary())
    if args.report:
        target = refuse_inside_repository(args.report, "An input check report")
        with target.open("x", encoding="utf-8") as handle:
            json.dump(report.as_dict(), handle, indent=2)
    return 1 if report.refused else 0
