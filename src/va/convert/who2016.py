"""WHO 2012 answers to WHO 2016 indicators: the input InterVA-5 (P1) and InSilicoVA (P2) read.

The data file holds the WHO 2012 questionnaire's answers (:mod:`va.ingest`). ``codeVA`` refuses
WHO 2012 input for InterVA-5, and the anchor study ran InterVA-5 and InSilicoVA on the same
WHO 2016 indicators. This module writes those indicators: one row per record, ``ID`` and InterVA-5's
353 indicators, coded ``y`` (present), ``n`` (absent) or ``.`` (missing).

**The rules are pyCrossVA's** ``2012WHO_to_InterVA5.csv``, pinned to one commit and read from the
cache outside the repository, because pyCrossVA is GPL-licensed (:mod:`va.synth.inputs`). The
conversion follows pyCrossVA's ``CrossVA.process`` at that commit:

* ``dk``, ``ref`` and an empty answer (not asked) are NA.
* A rule ``eq yes`` gives 1 when the answer is ``yes``, 0 for any other answer, NA for NA.
* A prerequisite is the value of an earlier indicator. The rule gives 0 when the answer or the
  prerequisite is 0, NA when either is NA, and 1 otherwise.
* Several rules for one indicator combine as "any": 1 if one gives 1, else 0 if one gives 0,
  else NA.
* An indicator with no WHO 2012 source stays NA. There are 107 of the 353.

**NA is written as missing (``.``), never as absent (``n``).** InSilicoVA treats a missing
indicator differently from an absent one, and removes an indicator that is missing in every
record. Writing the 107 unsourced indicators as ``n`` would tell it 107 symptoms were asked about
and denied. InterVA-5 reads missing and absent alike, so the same file serves both engines. An
empty cell is never written: openVA turns empty cells into ``n`` before InterVA-5 runs.

**Column order is InterVA-5's, read from InterVA-5 itself.** ``InterVA5()`` checks input columns by
position and, on a mismatch, only warns and renames them, so a column in the wrong place would
silently be read as a different symptom. The order comes from the package's own sample input,
``RandomVA5``, pinned the same way. One name differs between pyCrossVA and InterVA-5: ``i183o`` is
written as ``i183a``, the rename InterVA-5 and InSilicoVA apply themselves.

The output is record-level data and is written outside the repository (DATA_POLICY.md), with a
``.meta.yaml`` that records the inputs' hashes and aggregate counts only.
"""

from __future__ import annotations

import csv
import datetime as dt
from collections import Counter
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from va.ingest import ANSWER_VALUES, Dataset
from va.paths import refuse_inside_repository
from va.synth.inputs import PinnedArtifact, ensure_artifact
from va.synth.provenance import sha256_file

#: Bumped whenever the conversion or the output format changes.
CONVERTER_VERSION = "1.0.0"
OUTPUT_FORMAT = "va-who2016-indicators-1"

PRESENT = "y"
ABSENT = "n"
MISSING = "."
#: WHO 2012 answers pyCrossVA reads as NA: don't know, refused, and not asked.
NA_ANSWERS = frozenset({"dk", "ref", ""})
#: The only rule the WHO 2012 mapping uses: the indicator is present when the answer is this.
CONDITION = "yes"

ID_COLUMN = "ID"
N_INDICATORS = 353
#: ``InterVA5()`` refuses input whose last column is not this indicator.
LAST_INDICATOR = "i459o"
#: pyCrossVA's name for an indicator, and InterVA-5's (``R/InterVA5.R`` renames it the same way).
INDICATOR_ALIASES = {"i183o": "i183a"}

#: Written beside the data file unless ``--out`` says otherwise.
DEFAULT_FILENAME = "who2016_indicators.csv"
META_SUFFIX = ".meta.yaml"

_MAPPING_COLUMNS = (
    "New Column Name",
    "Source Column ID",
    "Relationship",
    "Condition",
    "Prerequisite",
)

WHO2012_TO_INTERVA5 = PinnedArtifact(
    name="pyCrossVA WHO 2012 to InterVA-5 indicator mapping",
    repository="verbal-autopsy-software/pyCrossVA",
    commit="63f5afcd918a0ddc7defde88f66bdb2e8a81a150",
    path="pycrossva/resources/mapping_configuration_files/2012WHO_to_InterVA5.csv",
    sha256="24ec93aa6212ec6764bde31c6878a8568c7078e32fb445e11678874ad1f1cdee",
    size=49398,
    license="GPL-3.0",
)

PHMRCSHORT_TO_INTERVA5 = PinnedArtifact(
    name="pyCrossVA PHMRC short-form to InterVA-5 indicator mapping",
    repository="verbal-autopsy-software/pyCrossVA",
    commit="63f5afcd918a0ddc7defde88f66bdb2e8a81a150",
    path="pycrossva/resources/mapping_configuration_files/PHMRCShort_to_InterVA5.csv",
    sha256="e4ab378afb4e9804c9b124874cc35060fd1a16129b3e72c66e86bd0f38fe2f13",
    size=47073,
    license="GPL-3.0",
)

INTERVA5_SAMPLE = PinnedArtifact(
    name="InterVA-5 sample input RandomVA5 (indicator column order)",
    repository="verbal-autopsy-software/InterVA5",
    commit="d984367fc9e4b4737cb66d8ac47d2c9bbc92f9c8",
    path="InterVA5_1.0/data/RandomVA5.rda",
    sha256="62e3ab03eb7be143182d7642acb7d603db5936c767474e97b64f5862f4da6909",
    size=15528,
    license="GPL-3",
)


class ConvertError(ValueError):
    """The mapping, the indicator order or the data cannot be converted as this module requires."""


class UnreadableAnswer(ValueError):
    """A source cell the questionnaire's format cannot turn into one value."""


@dataclass(frozen=True)
class Condition:
    """When a rule's source answer makes its indicator present."""

    relationship: str
    bounds: tuple[float, ...]

    def holds(self, value: float) -> bool:
        low = self.bounds[0]
        if self.relationship == "eq":
            return value == low
        if self.relationship == "ge":
            return value >= low
        if self.relationship == "gt":
            return value > low
        if self.relationship == "le":
            return value <= low
        if self.relationship == "lt":
            return value < low
        if self.relationship == "between":
            return low <= value <= self.bounds[1]
        raise ConvertError(f"unknown relationship {self.relationship!r}")

    def as_text(self) -> str:
        if self.relationship == "between":
            return f"between {self.bounds[0]:g} and {self.bounds[1]:g}"
        return f"{self.relationship} {self.bounds[0]:g}"


@dataclass(frozen=True)
class AnswerFormat:
    """How one source questionnaire writes an answer, and which rules its mapping may use.

    pyCrossVA ships a mapping per questionnaire, and the two we read differ in kind: a WHO 2012
    export answers in words and every rule asks "is this yes?", while the PHMRC short form answers
    in numeric codes and durations, so its rules compare (``ge 21``, ``between 15 to 49``).
    """

    id: str
    #: Relationships the mapping may use. A mapping that uses another one is refused, rather than
    #: quietly treated as something it is not.
    relationships: frozenset[str]
    #: Cells that mean "not known", which make the indicator missing.
    unknown: frozenset[str]
    #: Answers written as words, and the number each stands for.
    names: Mapping[str, float]
    #: Whether a cell may be a number. When false, a cell outside ``names`` and ``unknown`` is an
    #: error in the data rather than an unreadable answer.
    numeric: bool

    def value(self, cell: str) -> float | None:
        """The cell as a number, None when it means "not known"."""
        text = cell.strip()
        if text in self.unknown:
            return None
        if text in self.names:
            return self.names[text]
        if not self.numeric:
            raise ConvertError(
                f"{text!r} is not {self.id} coding ({', '.join(sorted(self.names) + ['empty'])})"
            )
        try:
            return float(text)
        except ValueError as exc:
            # For example several codes in one cell ("4 6"), which a comparison cannot answer.
            raise UnreadableAnswer(text) from exc

    def condition(self, relationship: str, condition: str) -> Condition:
        """Parse one rule's relationship and condition, refusing what this format does not use."""
        if relationship not in self.relationships:
            raise ConvertError(
                f"{self.id} mappings use {sorted(self.relationships)}, not {relationship!r}"
            )
        words = condition.split(" to ") if relationship == "between" else [condition]
        if relationship == "between" and len(words) != 2:
            raise ConvertError(f"a 'between' condition reads '<low> to <high>', got {condition!r}")
        bounds = []
        for word in words:
            try:
                bounds.append(float(self.value(word)))  # type: ignore[arg-type]
            except (TypeError, ValueError) as exc:
                raise ConvertError(f"{condition!r} is not a {self.id} condition") from exc
        if relationship == "between" and bounds[0] > bounds[1]:
            raise ConvertError(f"a 'between' condition runs low to high, got {condition!r}")
        return Condition(relationship=relationship, bounds=tuple(bounds))


#: A WHO 2012 export as pyCrossVA reads it: words, and every rule asks "is this yes?".
WHO2012 = AnswerFormat(
    id="WHO 2012",
    relationships=frozenset({"eq"}),
    unknown=NA_ANSWERS,
    names={CONDITION: 1.0, "no": 0.0},
    numeric=False,
)

#: The PHMRC short form: numeric codes and durations, compared by the mapping's rules.
PHMRC_SHORT = AnswerFormat(
    id="PHMRC short form",
    relationships=frozenset({"eq", "ge", "gt", "le", "lt", "between"}),
    unknown=frozenset({""}),
    names={},
    numeric=True,
)

FORMATS = {"who2012": WHO2012, "phmrc-short": PHMRC_SHORT}


@dataclass(frozen=True)
class Rule:
    """One row of the mapping. ``question`` is ``None`` for an indicator with no source."""

    indicator: str
    question: str | None
    prerequisite: str | None
    #: None exactly when ``question`` is None.
    condition: Condition | None = None


@dataclass(frozen=True)
class Who2016Mapping:
    """The mapping's rules, in mapping order, InterVA-5's indicator order, and the source format."""

    rules: tuple[Rule, ...]
    order: tuple[str, ...]
    answers: AnswerFormat = WHO2012

    @property
    def questions(self) -> tuple[str, ...]:
        """The source questions the rules read, sorted."""
        return tuple(sorted({r.question for r in self.rules if r.question is not None}))

    @property
    def sourced(self) -> frozenset[str]:
        """Indicators with at least one source question."""
        return frozenset(r.indicator for r in self.rules if r.question is not None)

    @property
    def unsourced(self) -> tuple[str, ...]:
        """Indicators with no source question, in InterVA-5 order. Always missing."""
        return tuple(i for i in self.order if i not in self.sourced)


@dataclass(frozen=True)
class Who2016Table:
    """Converted records: one row of codes per record, columns in InterVA-5 order."""

    record_ids: tuple[str, ...]
    indicators: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def value_counts(self) -> dict[str, int]:
        counts = Counter(code for row in self.rows for code in row)
        return {code: counts.get(code, 0) for code in (PRESENT, ABSENT, MISSING)}

    def always_missing(self) -> tuple[str, ...]:
        """Indicators missing in every record, in InterVA-5 order. InSilicoVA drops these."""
        return tuple(
            name
            for j, name in enumerate(self.indicators)
            if all(row[j] == MISSING for row in self.rows)
        )


def read_rules(path: str | Path, answers: AnswerFormat = WHO2012) -> tuple[Rule, ...]:
    """Read one of pyCrossVA's InterVA-5 mappings, refusing a rule this module cannot follow."""
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in _MAPPING_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ConvertError(f"{Path(path).name} lacks column(s) {missing}")
        raw = list(reader)

    rules: list[Rule] = []
    defined: set[str] = set()
    for line, row in enumerate(raw, start=2):
        name = row["New Column Name"].strip()
        indicator = INDICATOR_ALIASES.get(name, name)
        question = row["Source Column ID"].strip() or None
        relationship = row["Relationship"].strip()
        condition = row["Condition"].strip()
        prerequisite = row["Prerequisite"].strip() or None
        if prerequisite is not None:
            prerequisite = INDICATOR_ALIASES.get(prerequisite, prerequisite)
        if not indicator:
            raise ConvertError(f"line {line}: a rule has no indicator name")
        if question is None:
            if relationship or condition or prerequisite:
                raise ConvertError(
                    f"line {line}: {indicator} has no source question but has a relationship, "
                    "condition or prerequisite"
                )
        else:
            try:
                parsed = answers.condition(relationship, condition)
            except ConvertError as exc:
                raise ConvertError(f"line {line}: {indicator}: {exc}") from exc
        if prerequisite is not None and prerequisite not in defined:
            raise ConvertError(
                f"line {line}: {indicator}'s prerequisite {prerequisite!r} is not an earlier "
                "indicator, so its value would not be known when the rule is applied"
            )
        rules.append(
            Rule(
                indicator=indicator,
                question=question,
                prerequisite=prerequisite,
                condition=None if question is None else parsed,
            )
        )
        defined.add(indicator)
    if not rules:
        raise ConvertError(f"{Path(path).name} has no rules")
    return tuple(rules)


def read_interva5_order(rda_path: str | Path) -> tuple[str, ...]:
    """InterVA-5's input columns after ``ID``, in order, from its ``RandomVA5`` sample data."""
    try:
        import rdata
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ConvertError(
            "reading InterVA-5's RandomVA5.rda needs the 'rdata' package: uv sync --extra openva"
        ) from exc

    converted = rdata.conversion.convert(rdata.parser.parse_file(Path(rda_path)))
    if "RandomVA5" not in converted:
        raise ConvertError(f"{Path(rda_path).name} does not hold RandomVA5")
    columns = [str(c) for c in converted["RandomVA5"].columns]
    if not columns or columns[0] != ID_COLUMN:
        raise ConvertError(f"RandomVA5's first column is not {ID_COLUMN!r}")
    return tuple(columns[1:])


def build_mapping(
    rules: Sequence[Rule], order: Sequence[str], answers: AnswerFormat = WHO2012
) -> Who2016Mapping:
    """Join the rules to InterVA-5's order, refusing any difference in the indicators they name."""
    order = tuple(order)
    repeated = sorted(name for name, n in Counter(order).items() if n > 1)
    if repeated:
        raise ConvertError(f"InterVA-5's indicator order repeats {repeated[:5]}")
    in_rules = {r.indicator for r in rules}
    only_rules = sorted(in_rules - set(order))
    only_order = sorted(set(order) - in_rules)
    if only_rules or only_order:
        raise ConvertError(
            "the mapping and InterVA-5 disagree on the indicators: "
            f"{len(only_rules)} only in the mapping {only_rules[:5]}, "
            f"{len(only_order)} only in InterVA-5 {only_order[:5]}"
        )
    return Who2016Mapping(rules=tuple(rules), order=order, answers=answers)


def check_interva5_shape(mapping: Who2016Mapping) -> None:
    """The checks ``InterVA5()`` applies to its input columns, applied before writing a file."""
    if len(mapping.order) != N_INDICATORS:
        raise ConvertError(
            f"InterVA-5 reads {N_INDICATORS} indicators, but the order has {len(mapping.order)}"
        )
    if mapping.order[-1] != LAST_INDICATOR:
        raise ConvertError(f"InterVA-5's last indicator must be {LAST_INDICATOR!r}")


#: Which pinned mapping each source questionnaire uses.
MAPPING_ARTIFACTS = {WHO2012.id: WHO2012_TO_INTERVA5, PHMRC_SHORT.id: PHMRCSHORT_TO_INTERVA5}


def load_mapping(
    cache_dir: str | Path | None = None,
    *,
    download: bool = True,
    answers: AnswerFormat = WHO2012,
) -> Who2016Mapping:
    """The pinned mapping and indicator order, fetched into the cache if allowed and verified."""
    artifact = MAPPING_ARTIFACTS[answers.id]
    rules = read_rules(ensure_artifact(artifact, cache_dir, download=download), answers)
    order = read_interva5_order(ensure_artifact(INTERVA5_SAMPLE, cache_dir, download=download))
    mapping = build_mapping(rules, order, answers)
    check_interva5_shape(mapping)
    return mapping


def convert_answers(
    answers: Mapping[str, str],
    mapping: Who2016Mapping,
    unreadable: Counter[str] | None = None,
) -> tuple[str, ...]:
    """One record's answers as WHO 2016 indicator codes, in InterVA-5 order.

    A cell the format cannot read makes its indicator missing and is counted in ``unreadable``,
    keyed by question, so a run reports how often it happened instead of hiding it.
    """
    value: dict[str, int | None] = {}
    for rule in mapping.rules:
        if rule.question is None:
            continue
        if rule.question not in answers:
            raise ConvertError(f"no answer for {rule.question}, needed by {rule.indicator}")
        answer = answers[rule.question]
        if mapping.answers is WHO2012 and answer not in ANSWER_VALUES:
            raise ConvertError(
                f"{rule.question} = {answer!r} is not WHO 2012 export coding (yes, no, dk, ref or "
                "empty)"
            )
        try:
            number = mapping.answers.value(answer)
        except UnreadableAnswer:
            if unreadable is not None:
                unreadable[rule.question] += 1
            number = None
        assert rule.condition is not None
        condition = None if number is None else int(rule.condition.holds(number))
        prerequisite = 1 if rule.prerequisite is None else value.get(rule.prerequisite)
        if condition == 0 or prerequisite == 0:
            new: int | None = 0
        elif condition is None or prerequisite is None:
            new = None
        else:
            new = 1
        old = value.get(rule.indicator)
        value[rule.indicator] = new if old is None else (old if new is None else max(old, new))
    return tuple(_code(value.get(name)) for name in mapping.order)


def convert_dataset(
    dataset: Dataset, mapping: Who2016Mapping, unreadable: Counter[str] | None = None
) -> Who2016Table:
    """Convert every record of a data file, refusing one without a question the rules read."""
    position = {q: i for i, q in enumerate(dataset.questions)}
    absent = [q for q in mapping.questions if q not in position]
    if absent:
        raise ConvertError(
            f"the data file lacks {len(absent)} {mapping.answers.id} question(s) the mapping "
            f"reads: {absent[:10]}"
        )
    rows = tuple(
        convert_answers(
            {q: record.answers[position[q]] for q in mapping.questions}, mapping, unreadable
        )
        for record in dataset.records
    )
    return Who2016Table(record_ids=dataset.record_ids, indicators=mapping.order, rows=rows)


def read_answers(
    path: str | Path,
    mapping: Who2016Mapping,
    *,
    id_column: str,
    id_prefix: str = "",
    encoding: str = "utf-8-sig",
    allow_missing_questions: bool = False,
) -> tuple[dict[str, dict[str, str]], tuple[str, ...]]:
    """The mapping's questions for every record of a separate answers file, keyed by record id.

    A questionnaire that the harness's data file does not itself carry lives in its own file: the
    PHMRC short form, for example, whose columns the structured releases spell differently. The
    ids there may carry a prefix the data file's do not (IHME's 2020 release writes ``Adult1205``
    for the record the 2013 release calls ``1205``), so ``id_prefix`` is stripped when present.

    Returns the answers and the questions the file does not have. A missing question is refused by
    default, because the usual cause is the wrong file; ``allow_missing_questions`` reads it as
    never asked instead, which makes its indicators missing, and reports it.
    """
    wanted = list(mapping.questions)
    with Path(path).open(encoding=encoding, newline="") as fh:
        reader = csv.DictReader(fh)
        columns = reader.fieldnames or []
        if id_column not in columns:
            raise ConvertError(f"{Path(path).name} has no {id_column!r} column")
        absent = tuple(q for q in wanted if q not in columns)
        if absent and not allow_missing_questions:
            raise ConvertError(
                f"{Path(path).name} lacks {len(absent)} {mapping.answers.id} question(s) the "
                f"mapping reads: {list(absent[:10])}. Pass allow_missing_questions to read them "
                "as never asked."
            )
        present = [q for q in wanted if q in columns]
        out: dict[str, dict[str, str]] = {}
        for line, row in enumerate(reader, start=2):
            record_id = (row[id_column] or "").strip()
            if id_prefix and record_id.startswith(id_prefix):
                record_id = record_id[len(id_prefix) :]
            if not record_id:
                raise ConvertError(f"{Path(path).name} line {line}: a record has no id")
            if record_id in out:
                raise ConvertError(f"{Path(path).name}: record id {record_id!r} appears twice")
            out[record_id] = {q: (row[q] or "") if q in row else "" for q in present}
            out[record_id].update(dict.fromkeys(absent, ""))
    return out, absent


def fill_from_dataset(
    answers: MutableMapping[str, dict[str, str]],
    dataset: Dataset,
    from_data: Mapping[str, str],
) -> None:
    """Supply some of the mapping's questions from the data file instead of the answers file.

    A release may not publish a column the mapping reads. IHME's 2020 PHMRC release, for example,
    publishes no age-in-years column of its own, so the age indicators would all be missing and
    InterVA-5 would return nothing at all. The data file's own age is the one the study population
    filter and every arm already use, so taking it from there keeps one age in the pipeline instead
    of two. Which column answers which question is the caller's decision, and the run records it.
    """
    columns = {
        "sex": lambda r: r.sex,
        "age_years": lambda r: "" if r.age_years is None else f"{r.age_years:g}",
    }
    for question, column in from_data.items():
        if column not in columns:
            raise ConvertError(
                f"the data file's {column!r} cannot answer {question!r}: only {sorted(columns)} can"
            )
        read = columns[column]
        for record in dataset.records:
            if record.record_id in answers:
                answers[record.record_id][question] = read(record)


def convert_records(
    record_ids: Sequence[str],
    answers: Mapping[str, Mapping[str, str]],
    mapping: Who2016Mapping,
    unreadable: Counter[str] | None = None,
    *,
    skip_missing: bool = False,
) -> tuple[Who2016Table, tuple[str, ...]]:
    """Convert the named records from a separate answers file; return the table and what it lacks.

    A record the answers file does not hold cannot be converted. That is refused by default,
    because the usual cause is the wrong file or the wrong id rule; ``skip_missing`` leaves those
    records out instead, and they are returned so a caller can report them.
    """
    absent = tuple(r for r in record_ids if r not in answers)
    if absent and not skip_missing:
        raise ConvertError(
            f"the answers file has no row for {len(absent)} of the {len(record_ids)} records, "
            f"the first being {absent[0]}. Check the id column and prefix, or pass "
            "allow_missing_answers to leave them out."
        )
    kept = tuple(r for r in record_ids if r in answers)
    rows = tuple(convert_answers(answers[r], mapping, unreadable) for r in kept)
    return Who2016Table(record_ids=kept, indicators=mapping.order, rows=rows), absent


def meta_path_for(csv_path: str | Path) -> Path:
    path = Path(csv_path)
    return path.with_name(path.stem + META_SUFFIX)


def write_who2016(
    table: Who2016Table,
    out: str | Path,
    *,
    mapping: Who2016Mapping,
    source: str | Path,
    out_of_scope: int = 0,
    overwrite: bool = False,
    answers_source: Mapping[str, Any] | None = None,
    unreadable: Mapping[str, int] | None = None,
) -> tuple[Path, Path]:
    """Write the indicator file and its ``.meta.yaml`` outside the repository; return both."""
    csv_path = refuse_inside_repository(out, "A WHO 2016 indicator file")
    meta_path = meta_path_for(csv_path)
    if not overwrite and (csv_path.exists() or meta_path.exists()):
        raise ConvertError(f"{csv_path} already exists; pass overwrite to replace it")
    if not table.rows:
        raise ConvertError("there are no records to write")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow((ID_COLUMN, *table.indicators))
        for record_id, row in zip(table.record_ids, table.rows, strict=True):
            writer.writerow((record_id, *row))

    always_missing = table.always_missing()
    unsourced = set(mapping.unsourced)
    meta: dict[str, Any] = {
        "format": OUTPUT_FORMAT,
        "converter_version": CONVERTER_VERSION,
        "created_at": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
        "verified": False,
        "verification_note": (
            "pyCrossVA's mapping has not been confirmed to be the conversion the anchor study "
            "used. Confirm with the data partner before any confirmatory run."
        ),
        "source": {"file": Path(source).name, "sha256": sha256_file(source)},
        **({"answers_file": dict(answers_source)} if answers_source else {}),
        "records": {"converted": len(table.rows), "out_of_scope_dropped": out_of_scope},
        "source_questionnaire": mapping.answers.id,
        "mapping": _artifact(MAPPING_ARTIFACTS[mapping.answers.id]),
        "indicator_order": _artifact(INTERVA5_SAMPLE),
        "coding": {
            "present": PRESENT,
            "absent": ABSENT,
            "missing": MISSING,
            "answers_read_as_missing": sorted(
                a if a else "(empty: not asked)" for a in mapping.answers.unknown
            ),
        },
        "aliases": dict(INDICATOR_ALIASES),
        "indicators": {
            "total": len(mapping.order),
            "with_a_source": len(mapping.sourced),
            "without_source": len(unsourced),
            "questions_read": len(mapping.questions),
        },
        "unsourced_indicators": list(mapping.unsourced),
        "sourced_but_missing_in_every_record": [i for i in always_missing if i not in unsourced],
        # Cells no comparison could answer, for example several codes in one cell. They make their
        # indicator missing, and are reported rather than left to be inferred from the counts.
        "unreadable_cells": dict(sorted(unreadable.items())) if unreadable else {},
        "value_counts": table.value_counts(),
        "output": {
            "file": csv_path.name,
            "sha256": sha256_file(csv_path),
            "columns": 1 + len(table.indicators),
        },
    }
    with meta_path.open("w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(meta, fh, sort_keys=False, allow_unicode=True)
    return csv_path, meta_path


def _code(value: int | None) -> str:
    if value is None:
        return MISSING
    return PRESENT if value == 1 else ABSENT


def _artifact(artifact: PinnedArtifact) -> dict[str, str]:
    return {
        "name": artifact.name,
        "repository": artifact.repository,
        "commit": artifact.commit,
        "path": artifact.path,
        "sha256": artifact.sha256,
        "license": artifact.license,
    }
