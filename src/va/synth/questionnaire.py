"""Stage 4 of the format twin: the raw WHO 2012 questionnaire answers.

The partner collected its verbal autopsies with the WHO 2012 questionnaire. What it sends will most
likely be the answers to that questionnaire, one column per question, and not InterVA-4's 245
indicators. This stage writes those answers, so every pipeline starts from the layer the real
data will have. Columns and coding follow pyCrossVA's mock WHO 2012 export:

* one column per question, named by its question id (``3B310``);
* ``yes``, ``no``, ``dk`` (don't know) or ``ref`` (refused);
* an empty cell for a question that was not asked.

Two cells of the mock header are not written: ``Not Found``, which is not a question, and the
second of two ``3D460`` columns. pandas, and so pyCrossVA, reads the first of a repeated column.

Per record:

1. **Answer each question that feeds an indicator from the stage-2 indicators.** A present
   indicator gives the answer that sets it: ``yes``, or ``no`` for the one indicator whose
   condition is ``no``. An absent one gives the other answer, or ``dk`` if it was coded missing.
2. **Leave a question empty if it would have been skipped** and its indicator is absent:
   pyCrossVA's prerequisite is absent, or InterVA-4's "don't ask" or "ask if" rule skips it.
   Demographic questions are always answered, because a form computes them from age and sex.
3. **Answer the questions InterVA-4's mapping does not read** (:data:`EXTRA_QUESTIONS`).

:func:`to_indicators` converts answers to indicators the way pyCrossVA does. The round trip is
not exact, because the mapping cannot carry every indicator (:func:`lossy_indicators`):

* ``BL_VOMIT`` and ``AC_SWAB`` are read from their parent's question (``3B310``, ``3B360``), so
  after conversion each equals its parent. Their own questions, ``3B320`` and ``3B370A``, keep
  the generator's values.
* ``PEND_6W`` needs ``DEL_6WKS``, which InterVA-4's rules exclude, so it is never present after
  conversion.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from va.synth.indicators import DEMOGRAPHIC, MISSING, PRESENT, IndicatorRecord
from va.synth.inputs import Probbase

YES = "yes"
NO = "no"
DONT_KNOW = "dk"
REFUSED = "ref"
NOT_ASKED = ""
ANSWER_CODING = '"yes" "no" "dk" "ref"; empty: not asked'

#: Header cells of pyCrossVA's mock export that are not questions.
NOT_QUESTIONS = frozenset({"Not Found"})


class QuestionnaireError(ValueError):
    """The mapping, the export's columns, or a record cannot be turned into answers."""


@dataclass(frozen=True)
class MappingRow:
    """One row of pyCrossVA's WHO 2012 to InterVA-4 mapping."""

    indicator: str
    question_id: str
    question: str
    #: The answer that makes the indicator present.
    condition: str
    prerequisite: str | None


@dataclass(frozen=True)
class ExtraQuestion:
    """A question in the export that InterVA-4's mapping does not read."""

    question: str
    #: The generator indicator whose value answers it; ``None`` answers ``no`` whenever asked.
    source: str | None
    #: The question is asked only when this indicator is present.
    prerequisite: str | None
    note: str


_NOT_READ = "Not read by pyCrossVA's InterVA-4 mapping"

#: The WHO 2012 questions in pyCrossVA's mock export that its InterVA-4 mapping does not read.
#: Wording from pyCrossVA's WHO 2012 to InterVA-5 mapping at the pinned commit.
EXTRA_QUESTIONS: dict[str, ExtraQuestion] = {
    "1A110B": ExtraQuestion(
        "Was the deceased female?",
        "FEMALE",
        None,
        f"{_NOT_READ}, which reads sex from 1A110A and 1A110. Answered the same as 1A110.",
    ),
    "3B320": ExtraQuestion(
        "Did (s)he vomit coffee grounds or bright red blood?",
        "BL_VOMIT",
        "VOMITING",
        f"{_NOT_READ}, which reads BL_VOMIT from 3B310. Answered from the generator's BL_VOMIT.",
    ),
    "3B370A": ExtraQuestion(
        "Did (s)he have a more than usually protruding abdomen for less than 2 weeks?",
        "AC_SWAB",
        "SWE_ABD",
        f"{_NOT_READ}, which reads AC_SWAB from 3B360. Answered from the generator's AC_SWAB.",
    ),
    "3E600": ExtraQuestion(
        "Was (s)he injured by a fire arm?",
        None,
        "INJURY",
        "No InterVA-4 indicator. Carries no information: no when there was an injury, else empty.",
    ),
    "3E610": ExtraQuestion(
        "Was (s)he injured from a stab, cut or pierce?",
        None,
        "INJURY",
        "No InterVA-4 indicator. Carries no information: no when there was an injury, else empty.",
    ),
}


@dataclass(frozen=True, eq=False)
class QuestionMap:
    """pyCrossVA's mapping joined to the export's columns."""

    #: Mapping rows, in InterVA-4 input order.
    rows: tuple[MappingRow, ...]
    #: Question ids, in the export's column order.
    columns: tuple[str, ...]
    #: For each question the mapping reads, the row whose indicator answers it.
    owners: dict[str, MappingRow]
    extras: dict[str, ExtraQuestion]
    #: Header cells not written, in header order: non-questions and repeats of a column.
    dropped: tuple[str, ...] = ()

    def question(self, question_id: str) -> str:
        if question_id in self.owners:
            return self.owners[question_id].question
        return self.extras[question_id].question

    def indicators_read_from(self, question_id: str) -> tuple[str, ...]:
        return tuple(row.indicator for row in self.rows if row.question_id == question_id)


def load_question_map(
    probbase: Probbase,
    mapping_path: str | Path,
    export_path: str | Path,
    extras: Mapping[str, ExtraQuestion] = EXTRA_QUESTIONS,
) -> QuestionMap:
    """Read the mapping and the export's columns, refusing anything this stage cannot follow."""
    with Path(mapping_path).open(encoding="utf-8-sig", newline="") as fh:
        raw = list(csv.DictReader(fh))
    names = [ind.name for ind in probbase.indicators]
    if [r["New Column Name"].strip() for r in raw] != names:
        raise QuestionnaireError("the mapping's indicators are not InterVA-4's, in input order")

    rows: list[MappingRow] = []
    for r in raw:
        indicator = r["New Column Name"].strip()
        relationship, condition = r["Relationship"].strip(), r["Condition"].strip()
        if relationship != "eq" or condition not in (YES, NO):
            raise QuestionnaireError(
                f"{indicator}: only 'eq yes' and 'eq no' can be reversed, got "
                f"{relationship!r} {condition!r}"
            )
        prerequisite = r["Prerequisite"].strip() or None
        if prerequisite is not None and prerequisite not in {row.indicator for row in rows}:
            raise QuestionnaireError(
                f"{indicator}: prerequisite {prerequisite!r} is not an earlier indicator"
            )
        rows.append(
            MappingRow(
                indicator=indicator,
                question_id=r["Source Column ID"].strip(),
                question=r["Source Column Documentation"].strip(),
                condition=condition,
                prerequisite=prerequisite,
            )
        )

    with Path(export_path).open(encoding="utf-8-sig", newline="") as fh:
        header = [cell.strip() for cell in next(csv.reader(fh))]
    # Keep the first of a repeated column: pandas, and so pyCrossVA, reads the first.
    columns = tuple(dict.fromkeys(cell for cell in header if cell not in NOT_QUESTIONS))
    dropped = tuple(
        cell for i, cell in enumerate(header) if cell in NOT_QUESTIONS or cell in header[:i]
    )
    read = {row.question_id for row in rows}
    no_column = sorted(read - set(columns))
    if no_column:
        raise QuestionnaireError(f"the export has no column for mapped questions {no_column}")
    unread = sorted(set(columns) - read)
    if unread != sorted(extras):
        raise QuestionnaireError(
            f"the questions the mapping does not read are {unread}, but the extra questions "
            f"describe {sorted(extras)}"
        )
    for question_id, extra in extras.items():
        unknown = {extra.source, extra.prerequisite} - {None, *names}
        if unknown:
            raise QuestionnaireError(f"{question_id} names unknown indicators {sorted(unknown)}")

    owners: dict[str, MappingRow] = {}
    for question_id in sorted(read):
        group = [row for row in rows if row.question_id == question_id]
        inside = {row.indicator for row in group}
        parents = [row for row in group if row.prerequisite not in inside]
        if len(parents) != 1:
            raise QuestionnaireError(
                f"{question_id} feeds {sorted(inside)}; exactly one of them must not depend on "
                "another"
            )
        owners[question_id] = parents[0]
    return QuestionMap(tuple(rows), columns, owners, dict(extras), dropped)


def answer_questions(
    values: Sequence[str], probbase: Probbase, qmap: QuestionMap
) -> tuple[str, ...]:
    """Answers to every question, in the export's column order, from one record's indicators."""
    present = {ind.name: v == PRESENT for ind, v in zip(probbase.indicators, values, strict=True)}
    missing = {ind.name: v == MISSING for ind, v in zip(probbase.indicators, values, strict=True)}
    name_of = {ind.probbase_name: ind.name for ind in probbase.indicators}
    by_name = {ind.name: ind for ind in probbase.indicators}

    def on(probbase_name: str) -> bool:
        return present.get(name_of.get(probbase_name, ""), False)

    def answer(indicator: str, condition: str, prerequisite: str | None) -> str:
        if present[indicator]:
            return condition
        ind = by_name[indicator]
        skipped = (prerequisite is not None and not present[prerequisite]) or (
            ind.probbase_name not in DEMOGRAPHIC
            and (
                any(on(d) for d in ind.dont_ask) or (ind.ask_if is not None and not on(ind.ask_if))
            )
        )
        if skipped:
            return NOT_ASKED
        if missing[indicator]:
            return DONT_KNOW
        return NO if condition == YES else YES

    answers = []
    for question_id in qmap.columns:
        if question_id in qmap.owners:
            row = qmap.owners[question_id]
            answers.append(answer(row.indicator, row.condition, row.prerequisite))
            continue
        extra = qmap.extras[question_id]
        if extra.source is not None:
            answers.append(answer(extra.source, YES, extra.prerequisite))
        elif extra.prerequisite is None or present[extra.prerequisite]:
            answers.append(NO)
        else:
            answers.append(NOT_ASKED)
    return tuple(answers)


def answer_records(
    indicators: Sequence[IndicatorRecord], probbase: Probbase, qmap: QuestionMap
) -> dict[str, tuple[str, ...]]:
    """Answers for every record, keyed by record id."""
    return {r.record_id: answer_questions(r.values, probbase, qmap) for r in indicators}


def to_indicators(answers: Mapping[str, str], qmap: QuestionMap) -> dict[str, int]:
    """Convert one record's answers to InterVA-4 indicators exactly as pyCrossVA does.

    pyCrossVA (``configuration.py``, ``CrossVA.process``) sets an indicator where the answer
    equals the row's condition and the prerequisite indicator is present. An empty answer is NA,
    and InterVA-4 output counts NA as absent. Answers are compared exactly: ``Yes`` is not
    ``yes``.
    """
    out: dict[str, int] = {}
    for row in qmap.rows:
        if row.question_id not in answers:
            raise QuestionnaireError(f"no answer for {row.question_id}, needed by {row.indicator}")
        met = answers[row.question_id] == row.condition
        out[row.indicator] = int(met and (row.prerequisite is None or out[row.prerequisite] == 1))
    return out


def lossy_indicators(qmap: QuestionMap, probbase: Probbase) -> frozenset[str]:
    """Indicators whose generated value may not survive the round trip through the questionnaire.

    Two kinds: an indicator read from another indicator's question, and an indicator whose
    pyCrossVA prerequisite is not InterVA-4's "ask if" indicator for it.
    """
    name_of = {ind.probbase_name: ind.name for ind in probbase.indicators}
    ask_if = {
        ind.name: name_of.get(ind.ask_if) if ind.ask_if else None for ind in probbase.indicators
    }
    owners = {row.indicator for row in qmap.owners.values()}
    return frozenset(
        row.indicator
        for row in qmap.rows
        if row.indicator not in owners or row.prerequisite not in (None, ask_if[row.indicator])
    )


def codebook_rows(qmap: QuestionMap, *, module: str) -> list[dict[str, str]]:
    """One codebook row per question, in the export's column order."""
    rows = []
    for question_id in qmap.columns:
        read = qmap.indicators_read_from(question_id)
        if question_id in qmap.extras:
            note = qmap.extras[question_id].note
        else:
            owner = qmap.owners[question_id]
            notes = []
            if owner.condition == NO:
                notes.append(f"{owner.indicator} is present when the answer is no.")
            notes += [
                f"pyCrossVA also reads {other} from this question, so after conversion {other} "
                f"always equals {owner.indicator}."
                for other in read
                if other != owner.indicator
            ]
            note = " ".join(notes)
        rows.append(
            {
                "variable": question_id,
                "question": qmap.question(question_id),
                "module": module,
                "type": "categorical",
                "coding": ANSWER_CODING,
                "interva4_indicators": " ".join(read),
                "note": note,
            }
        )
    return rows
