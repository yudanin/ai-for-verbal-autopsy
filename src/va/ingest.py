"""Data ingestion: the one loader every pipeline reads the data file through.

The data file is laid out like IHME's gold-standard file, as the format twin writes it
(docs/stand-ins/format-twin.md): one row per death, context and label columns first, one column
per WHO 2012 question, and the narrative last. A partner's file is expected in the same layout. Its
column names go in :class:`Columns`, so swapping the data is a configuration change.

**The reference standard is the physician's cause** (HARNESS.md §8). A record is labelled when a
physician reviewed the death and recorded one of the label space's causes. Deaths the physician
recorded as ``Undetermined``, and deaths no physician reviewed, are not labels: pipelines never
train on them and are never scored against them. Any other value in the cause column is an
error, because it means the data and the label space disagree.

Records outside the study population (adults aged 15 and over, :mod:`va.population`) are dropped
and counted. Columns only the format twin's generator may read are refused outright.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from va.labels import LabelSpace
from va.population import in_scope

#: What a physician records when the review reaches no cause. Not a label (HARNESS.md §8).
UNDETERMINED = "Undetermined"

#: WHO 2012 export coding: an answer, "don't know", a refusal, or empty when not asked.
ANSWER_VALUES = frozenset({"yes", "no", "dk", "ref", ""})

#: Columns of the format twin's generator files. A pipeline never reads generator truth.
GENERATOR_COLUMNS = frozenset({"latent_cause", "interva4_cause", "indicator_redraws"})


class IngestError(ValueError):
    """The data file cannot be read as the harness needs it."""


@dataclass(frozen=True)
class Columns:
    """The data file's column names: the format twin's by default; a partner's once known."""

    record_id: str = "sid"
    site: str = "site"
    reviewed: str = "physician_reviewed"
    cause: str = "physician_cause"
    sex: str = "sex"
    age: str = "age_years"
    narrative: str = "narrative"
    #: Context columns the harness does not read. Every other column is a question.
    other_context: tuple[str, ...] = ("study", "module", "year")

    @property
    def required(self) -> tuple[str, ...]:
        return (
            self.record_id,
            self.site,
            self.reviewed,
            self.cause,
            self.sex,
            self.age,
            self.narrative,
        )

    @property
    def context(self) -> frozenset[str]:
        return frozenset((*self.required, *self.other_context))


@dataclass(frozen=True)
class Record:
    """One death as the harness sees it."""

    record_id: str
    site: str
    sex: str
    age_years: float | None
    reviewed: bool
    #: The physician's cause, ``UNDETERMINED``, or ``None`` when no physician reviewed the death.
    physician_cause: str | None
    answers: tuple[str, ...]
    narrative: str | None


@dataclass(frozen=True)
class Dataset:
    """The records of one data file, read against one label space."""

    label_space: LabelSpace
    questions: tuple[str, ...]
    records: tuple[Record, ...]
    #: Records dropped because the death is outside the study population.
    out_of_scope: int = 0
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_index", {r.record_id: i for i, r in enumerate(self.records)})

    def __len__(self) -> int:
        return len(self.records)

    @property
    def record_ids(self) -> tuple[str, ...]:
        return tuple(r.record_id for r in self.records)

    @property
    def labelled_ids(self) -> tuple[str, ...]:
        """Records whose physician cause is a cause of the label space: the only labels."""
        causes = set(self.label_space.causes)
        return tuple(r.record_id for r in self.records if r.physician_cause in causes)

    @property
    def undetermined_ids(self) -> tuple[str, ...]:
        return tuple(r.record_id for r in self.records if r.physician_cause == UNDETERMINED)

    @property
    def unreviewed_ids(self) -> tuple[str, ...]:
        return tuple(r.record_id for r in self.records if not r.reviewed)

    @property
    def truth(self) -> dict[str, str]:
        """The reference standard: record id to physician cause, for labelled records only."""
        causes = set(self.label_space.causes)
        return {
            r.record_id: r.physician_cause
            for r in self.records
            if r.physician_cause is not None and r.physician_cause in causes
        }

    def subset(self, record_ids: Iterable[str]) -> Dataset:
        """The named records, in the order given."""
        ids = [str(r) for r in record_ids]
        repeated = sorted(r for r, n in Counter(ids).items() if n > 1)
        if repeated:
            raise IngestError(f"record id(s) {repeated[:5]} requested twice")
        unknown = [r for r in ids if r not in self._index]
        if unknown:
            raise IngestError(f"{len(unknown)} record id(s) not in the dataset: {unknown[:5]}")
        return Dataset(
            label_space=self.label_space,
            questions=self.questions,
            records=tuple(self.records[self._index[r]] for r in ids),
        )

    def blind(self) -> Dataset:
        """The same records with the physician's cause removed.

        The runner hands arms a blind copy whenever it asks them to predict or to explain, so an
        arm cannot read the reference cause of a record it is about to be scored on. Labels reach
        a trained arm only as the ``labels`` argument of :meth:`va.pipelines.base.Pipeline.fit`,
        which the runner supplies for the fit's own records and for those alone.
        """
        return Dataset(
            label_space=self.label_space,
            questions=self.questions,
            records=tuple(replace(record, physician_cause=None) for record in self.records),
            out_of_scope=self.out_of_scope,
        )

    def answers(self) -> np.ndarray:
        """The WHO 2012 answers as strings: one row per record, one column per question."""
        table = np.array([r.answers for r in self.records], dtype=str)
        return table.reshape(len(self.records), len(self.questions))

    def narratives(self) -> list[str | None]:
        """Each record's narrative, or ``None`` when it has none."""
        return [r.narrative for r in self.records]


def load_dataset(
    path: str | Path,
    label_space: LabelSpace,
    *,
    codebook: str | Path | None = None,
    columns: Columns | None = None,
    for_inference: bool = False,
) -> Dataset:
    """Read a data file against a label space.

    Args:
        path: the data file, UTF-8 (a byte-order mark is accepted).
        label_space: the causes a physician cause may take, besides ``Undetermined``.
        codebook: the data file's codebook. If given, its ``variable`` column must list the data
            file's columns in order.
        columns: the data file's column names; the format twin's by default.
        for_inference: ignore physician labels and allow their columns to be absent.
            All feature, identity and population checks remain active.
    """
    path = Path(path)
    columns = columns or Columns()
    try:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            table = list(csv.reader(fh))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise IngestError(f"cannot read {path}: {exc}") from exc
    if not table:
        raise IngestError(f"{path} is empty")
    header, body = table[0], table[1:]
    if for_inference:
        # Prediction does not require or inspect physician labels. Preserve the same
        # feature validation as training, supplying absent label metadata internally.
        for name in (columns.reviewed, columns.cause):
            if name not in header:
                header.append(name)
                for row in body:
                    row.append("")
    _check_header(path, header, columns)
    if codebook is not None:
        _check_codebook(Path(codebook), path, header)

    questions = tuple(name for name in header if name not in columns.context)
    causes = set(label_space.causes)
    records: list[Record] = []
    ids: list[str] = []
    unknown_causes: set[str] = set()
    out_of_scope = 0
    for line, row in enumerate(body, start=2):
        if len(row) != len(header):
            raise IngestError(f"{path}: line {line} has {len(row)} cells for {len(header)} columns")
        values = {name: value.strip() for name, value in zip(header, row, strict=True)}
        if for_inference:
            values[columns.reviewed] = "0"
            values[columns.cause] = ""
        record_id = values[columns.record_id]
        if not record_id:
            raise IngestError(f"{path}: line {line} has no record id")
        ids.append(record_id)

        flag = values[columns.reviewed]
        if flag not in ("0", "1"):
            raise IngestError(
                f"{path}: line {line}: {columns.reviewed} must be 0 or 1, got {flag!r}"
            )
        reviewed = flag == "1"
        cause = values[columns.cause] or None
        if not reviewed and cause is not None:
            raise IngestError(
                f"{path}: line {line}: record {record_id!r} was not reviewed but has physician "
                f"cause {cause!r}"
            )
        if reviewed and cause is None:
            raise IngestError(
                f"{path}: line {line}: record {record_id!r} was reviewed but has no physician cause"
            )
        if cause is not None and cause != UNDETERMINED and cause not in causes:
            unknown_causes.add(cause)

        answers = tuple(values[q] for q in questions)
        _check_answers(path, line, questions, answers)

        age = _parse_age(values[columns.age])
        if not in_scope(age):
            out_of_scope += 1
            continue
        records.append(
            Record(
                record_id=record_id,
                site=values[columns.site],
                sex=values[columns.sex],
                age_years=age,
                reviewed=reviewed,
                physician_cause=cause,
                answers=answers,
                narrative=values[columns.narrative] or None,
            )
        )

    repeated = sorted(r for r, n in Counter(ids).items() if n > 1)
    if repeated:
        raise IngestError(f"{path}: duplicate record id(s): {repeated[:5]}")
    if unknown_causes:
        raise IngestError(
            f"{path}: {len(unknown_causes)} physician cause(s) not in label space "
            f"{label_space.id!r} and not {UNDETERMINED!r}: {sorted(unknown_causes)[:5]}"
        )
    return Dataset(
        label_space=label_space,
        questions=questions,
        records=tuple(records),
        out_of_scope=out_of_scope,
    )


def _check_header(path: Path, header: Sequence[str], columns: Columns) -> None:
    repeated = sorted(name for name, n in Counter(header).items() if n > 1)
    if repeated:
        raise IngestError(f"{path} repeats column(s) {repeated[:5]}")
    generator = sorted(GENERATOR_COLUMNS & set(header))
    if generator:
        raise IngestError(
            f"{path} has generator column(s) {generator}: generator truth is never read by a "
            "pipeline"
        )
    missing = [name for name in columns.required if name not in header]
    if missing:
        raise IngestError(f"{path} lacks column(s) {missing}")


def _check_codebook(codebook: Path, data_path: Path, header: Sequence[str]) -> None:
    try:
        with codebook.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "variable" not in reader.fieldnames:
                raise IngestError(f"{codebook}: a codebook needs a 'variable' column")
            variables = [row["variable"].strip() for row in reader]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise IngestError(f"cannot read the codebook {codebook}: {exc}") from exc
    if variables != list(header):
        raise IngestError(
            f"the codebook {codebook.name} does not list {data_path.name}'s columns in order"
        )


def _check_answers(path: Path, line: int, questions: Sequence[str], answers: Sequence[str]) -> None:
    for question, answer in zip(questions, answers, strict=True):
        if answer not in ANSWER_VALUES:
            raise IngestError(
                f"{path}: line {line}: {question} = {answer!r} is not WHO 2012 export coding "
                "(yes, no, dk, ref or empty)"
            )


def _parse_age(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None
