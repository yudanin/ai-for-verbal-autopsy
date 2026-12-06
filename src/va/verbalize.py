"""Verbalisation: the coded questionnaire as text, for the data-level fusion arm (P6.2.1).

P6.2.1 reads the same structured columns P3 reads — the openVA-binarised PHMRC symptoms, coded
``yes`` / ``no`` / ``dk`` — and writes them into the prompt as sentences. Two rules, pinned and
hashed (docs/decisions.md, ``p6-2-verbalisation-v1``):

* **V1, positives only**: the demographics line, then the questions answered *yes*, grouped by
  questionnaire section. *No* and *don't know* are left out.
* **V3, full questionnaire**: the demographics line, then every question with its answer, in
  questionnaire order, under section headings.

Both put the narrative last (demographics, questionnaire, narrative: the LAVA order).

Each question's text comes from the export codebook (IHME's own wording). Fifty-eight of the
166 columns are not plain recodes but openVA's threshold and grouping rules — "fever lasted
longer than 8.8 days", "rash on the trunk" — whose codebook text is the raw question, so
``yes`` would read as nonsense. :data:`DERIVED` gives each of those its own statement, written
from the rules in openVA's ``toBinary_file9``, ``toBinary_file10`` and ``toBinary_unhandeled``
(durations are in days in IHME's derived columns: an hour appears as 0.0417). Sex and age are
given exactly in the demographics line, so their symptom columns are dropped from the
questionnaire.

The rule's hash covers the rule, the statement table and the question texts actually used, so a
change to any of them is a new configuration.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The two pinned rules.
POSITIVES_ONLY = "V1"
FULL = "V3"
RULES = (POSITIVES_ONLY, FULL)

#: Questionnaire sections by column prefix, in questionnaire order.
SECTIONS: tuple[tuple[str, str], ...] = (
    ("a1_", "Conditions diagnosed before the final illness"),
    ("a2_", "Signs and symptoms of the final illness"),
    ("a3_", "Women's health"),
    ("a4_", "Tobacco and alcohol"),
    ("a5_", "Injuries and accidents"),
)

#: Where a column outside every section goes, so that nothing is dropped unnoticed.
OTHER_SECTION = "Other questions"

#: Columns the demographics line already states exactly.
DROPPED = frozenset({"g1_05", "g1_05_s1", "g1_07a"})

#: Statements for openVA's derived symptoms: ``column -> (when yes, when no)``. ``None`` for
#: "when no" means the column is not stated when the answer is no (V3 writes "not …" itself).
DERIVED: dict[str, tuple[str, str | None]] = {
    # Durations above openVA's cutoff (days).
    "a2_01": ("was ill for more than 529 days before death", "was ill for 529 days or less"),
    "a2_03": ("the fever lasted more than 8.8 days", "the fever lasted 8.8 days or less"),
    "a2_08": ("the rash lasted more than 3.1 days", "the rash lasted 3.1 days or less"),
    "a2_15": (
        "the ulcer oozed pus for more than 0.3 days",
        "the ulcer oozed pus for 0.3 days or less",
    ),
    "a2_22": (
        "the yellow discoloration lasted more than 54 days",
        "the yellow discoloration lasted 54 days or less",
    ),
    "a2_24": (
        "the ankle swelling lasted more than 55 days",
        "the ankle swelling lasted 55 days or less",
    ),
    "a2_26": (
        "the puffiness of the face lasted more than 36 days",
        "the puffiness of the face lasted 36 days or less",
    ),
    "a2_28": (
        "the puffiness all over the body lasted more than 20 days",
        "the puffiness all over the body lasted 20 days or less",
    ),
    "a2_33": ("the cough lasted more than 107 days", "the cough lasted 107 days or less"),
    "a2_37": (
        "the difficulty breathing lasted more than 100 days",
        "the difficulty breathing lasted 100 days or less",
    ),
    "a2_41": (
        "the fast breathing lasted more than 43 days",
        "the fast breathing lasted 43 days or less",
    ),
    "a2_48": (
        "the loose or liquid stools lasted more than 4.9 days",
        "the loose or liquid stools lasted 4.9 days or less",
    ),
    "a2_54": ("the vomiting lasted more than 3.2 days", "the vomiting lasted 3.2 days or less"),
    "a2_58": (
        "the difficulty swallowing lasted more than 55 days",
        "the difficulty swallowing lasted 55 days or less",
    ),
    "a2_62": ("the belly pain lasted more than 17 days", "the belly pain lasted 17 days or less"),
    "a2_65": (
        "the protruding belly lasted more than 45 days",
        "the protruding belly lasted 45 days or less",
    ),
    "a2_68": (
        "the mass in the belly lasted more than 34 days",
        "the mass in the belly lasted 34 days or less",
    ),
    "a2_70": ("the headaches lasted more than 3.2 days", "the headaches lasted 3.2 days or less"),
    "a2_73": ("the stiff neck lasted more than 2.2 days", "the stiff neck lasted 2.2 days or less"),
    "a2_76": (
        "the loss of consciousness lasted more than 1.1 days",
        "the loss of consciousness lasted 1.1 days or less",
    ),
    "a2_79": ("the confusion lasted more than 7.8 days", "the confusion lasted 7.8 days or less"),
    "a2_83": (
        "the convulsions lasted some time before death",
        "no duration of convulsions was recorded",
    ),
    "a2_86": ("the paralysis lasted more than 20 days", "the paralysis lasted 20 days or less"),
    "a3_08": (
        "her period was more than 2.9 days overdue",
        "her period was overdue by 2.9 days or less",
    ),
    "a4_03": (
        "used more than 1.2 units of pipe or chewing tobacco daily",
        "used 1.2 units of pipe or chewing tobacco daily or less",
    ),
    "a4_04": ("smoked more than 4.2 cigarettes daily", "smoked 4.2 cigarettes daily or less"),
    "a5_04": (
        "survived more than 8.5 days after the injury",
        "survived 8.5 days or less after the injury",
    ),
    # Grouped answers (openVA toBinary_file10 / toBinary_unhandeled).
    "a2_19": ("the loss of weight was moderate or large", "the loss of weight was slight"),
    "a2_04": ("the fever was moderate or severe", "the fever was mild"),
    "a2_05": ("the fever was continuous", "the fever was not continuous"),
    "a2_05_s1": ("the fever came on and off", "the fever did not come on and off"),
    "a2_09_1a": ("the rash was on the face", "the rash was not on the face"),
    "a2_09_1a_s1": ("the rash was on the trunk", "the rash was not on the trunk"),
    "a2_09_1a_s2": ("the rash was on the extremities", "the rash was not on the extremities"),
    "a2_09_1a_s3": ("the rash was everywhere", "the rash was not everywhere"),
    "a2_09_1b": ("the rash was somewhere else", "the rash was not somewhere else"),
    "a2_39_1": (
        "the difficulty breathing got worse when lying",
        "the difficulty breathing did not get worse when lying",
    ),
    "a2_39_1_s1": (
        "the difficulty breathing got worse when sitting",
        "the difficulty breathing did not get worse when sitting",
    ),
    "a2_39_1_s2": (
        "the difficulty breathing got worse when walking or exerting",
        "the difficulty breathing did not get worse when walking or exerting",
    ),
    "a2_39_1_s3": (
        "the position did not matter to the difficulty breathing",
        "the position mattered to the difficulty breathing",
    ),
    "a2_38": (
        "the difficulty breathing was continuous",
        "the difficulty breathing was not continuous",
    ),
    "a2_38_s1": (
        "the difficulty breathing came on and off",
        "the difficulty breathing did not come on and off",
    ),
    "a2_44": ("the chest pain lasted more than 24 hours", "the chest pain lasted 24 hours or less"),
    "a2_46a": (
        "the pain was in the chest (upper, middle or lower)",
        "the pain was not in the chest",
    ),
    "a2_46a_s1": ("the pain was in the left arm", "the pain was not in the left arm"),
    "a2_46b": ("the pain was somewhere else", "the pain was not somewhere else"),
    "a2_59": (
        "the difficulty swallowing was with both liquids and solids",
        "the difficulty swallowing was with liquids or solids only",
    ),
    "a2_63_1": ("the belly pain was in the lower belly", "the belly pain was in the upper belly"),
    "a2_63_2": (
        "the second belly pain was in the lower belly",
        "the second belly pain was in the upper belly",
    ),
    "a2_71": ("the headache came on fast", "the headache came on slowly"),
    "a2_75": (
        "the loss of consciousness started suddenly",
        "the loss of consciousness started slowly",
    ),
    "a2_80": ("the confusion started suddenly", "the confusion started slowly"),
    "a2_66": ("the protruding belly developed rapidly", "the protruding belly developed slowly"),
    "a4_06": (
        "drank a moderate or high amount of alcohol daily",
        "drank a low amount of alcohol daily",
    ),
    "a4_06_s1": (
        "drank a low amount of alcohol daily",
        "did not drink a low amount of alcohol daily",
    ),
    "g1_05": ("female", "male"),
    "g1_05_s1": ("male", "female"),
    "g1_07a": ("older than 67.6 years", "67.6 years old or younger"),
}

ANSWER_WORDS = {"yes": "yes", "no": "no", "dk": "not known", "ref": "not answered", "": "not asked"}


class VerbaliseError(ValueError):
    """The questionnaire cannot be written as asked."""


def read_question_texts(codebook: str | Path) -> dict[str, str]:
    """``variable -> question`` from the export codebook (columns ``variable``, ``question``)."""
    path = Path(codebook)
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise VerbaliseError(f"cannot read the codebook {path}: {exc}") from exc
    if not rows or "variable" not in rows[0] or "question" not in rows[0]:
        raise VerbaliseError(f"{path} is not a codebook with 'variable' and 'question' columns")
    return {row["variable"]: (row["question"] or "").strip() for row in rows}


@dataclass(frozen=True)
class Verbaliser:
    """One pinned rule over one question list, with the texts it uses."""

    rule: str
    questions: tuple[str, ...]
    texts: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise VerbaliseError(f"unknown verbalisation rule {self.rule!r}; use one of {RULES}")
        missing = [q for q in self.questions if q not in DROPPED and not self._text(q)]
        if missing:
            raise VerbaliseError(
                f"{len(missing)} question(s) have no text in the codebook and no statement: "
                f"{missing[:5]}"
            )

    @property
    def hash(self) -> str:
        """Over the rule, the statements and the texts of exactly these questions."""
        payload = {
            "rule": self.rule,
            "sections": [*SECTIONS, ("", OTHER_SECTION)],
            "dropped": sorted(DROPPED),
            "derived": {q: DERIVED[q] for q in self.questions if q in DERIVED},
            "texts": {q: self._text(q) for q in self.questions},
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "hash": self.hash, "questions": len(self.questions)}

    # -- rendering ----------------------------------------------------------------

    def render(
        self,
        answers: Sequence[str],
        *,
        narrative: str | None,
        sex: str,
        age_years: float | None,
        site: str,
        include_narrative: bool = True,
    ) -> str:
        """The user message for one record: demographics, questionnaire, narrative.

        ``include_narrative=False`` leaves the narrative out altogether, with no line saying it
        is missing: the questionnaire-only arms (P3.2, P3.3) must not hint that one exists.
        """
        if len(answers) != len(self.questions):
            raise VerbaliseError(f"{len(answers)} answers for {len(self.questions)} questions")
        parts = [
            demographics_line(sex=sex, age_years=age_years, site=site),
            self.questionnaire(answers),
        ]
        if include_narrative:
            parts += ["NARRATIVE:", narrative_text(narrative)]
        return "\n".join(parts)

    def questionnaire(self, answers: Sequence[str]) -> str:
        """The QUESTIONNAIRE block for one record's answers, under this rule."""
        if len(answers) != len(self.questions):
            raise VerbaliseError(f"{len(answers)} answers for {len(self.questions)} questions")
        lines = []
        groups = self._sections(answers)
        if self.rule == POSITIVES_ONLY:
            lines.append(
                "QUESTIONNAIRE (the family's answers to a fixed list of questions; only the "
                "questions answered yes are listed):"
            )
            for title, members in groups:
                items = [self._statement(q, "yes") for q, a in members if a == "yes"]
                if title == OTHER_SECTION and not items:
                    continue
                lines.append(f"- {title}: " + ("; ".join(items) + "." if items else "none."))
        else:
            lines.append(
                "QUESTIONNAIRE (the family's answers to a fixed list of questions: yes, no, or "
                "not known):"
            )
            for title, members in groups:
                if title == OTHER_SECTION and not members:
                    continue
                lines.append(f"[{title}]")
                lines.extend(self._statement(q, a) for q, a in members)
        return "\n".join(lines)

    def questionnaire_of(self, record: Any) -> str:
        """The QUESTIONNAIRE block for a dataset record (its harness answers)."""
        return self.questionnaire(record.answers)

    def _sections(self, answers: Sequence[str]) -> list[tuple[str, list[tuple[str, str]]]]:
        """``(title, [(question, answer), …])`` per section, questionnaire order inside each;
        a column that belongs to no section goes under :data:`OTHER_SECTION`."""
        groups: list[tuple[str, list[tuple[str, str]]]] = [(t, []) for _, t in SECTIONS]
        other: list[tuple[str, str]] = []
        for q, a in zip(self.questions, answers, strict=True):
            if q in DROPPED:
                continue
            for (prefix, _), (_, members) in zip(SECTIONS, groups, strict=True):
                if q.startswith(prefix):
                    members.append((q, a))
                    break
            else:
                other.append((q, a))
        return [*groups, (OTHER_SECTION, other)]

    def _text(self, q: str) -> str:
        if q in DERIVED:
            return DERIVED[q][0]
        return (self.texts.get(q) or "").replace("[name]", "the deceased").strip()

    def _statement(self, q: str, answer: str) -> str:
        if q in DERIVED:
            yes, no = DERIVED[q]
            if answer == "yes":
                return yes
            if answer == "no" and no is not None:
                return no
            return f"{yes}: {ANSWER_WORDS.get(answer, answer)}"
        question = self._text(q).rstrip("?").rstrip(".")
        if self.rule == POSITIVES_ONLY:
            return question
        return f"{question}: {ANSWER_WORDS.get(answer, answer)}"


def narrative_text(narrative: str | None) -> str:
    """The narrative as the prompt carries it; a record without one says so."""
    text = (narrative or "").strip()
    return text if text else "(no narrative was recorded)"


def demographics_line(*, sex: str, age_years: float | None, site: str) -> str:
    age = "unknown age" if age_years is None else f"{int(age_years)}-year-old"
    who = f"{age} {sex}".strip() if sex else age
    return f"DEMOGRAPHICS: {who}, site {site}." if site else f"DEMOGRAPHICS: {who}."


# -- the raw questionnaire (P6.2.2) ------------------------------------------------------------

#: The two pinned rules over the raw questionnaire. R1 states the answers that carry
#: information: every *yes*, every number above zero with its unit, every category given, every
#: short text; *no*, zero, "don't know", "refused" and blanks are left out. R3 states every
#: question with its answer as given.
RAW_POSITIVES = "R1"
RAW_FULL = "R3"
RAW_RULES = (RAW_POSITIVES, RAW_FULL)

RAW_ANSWER_WORDS = {
    "Yes": "yes",
    "No": "no",
    "Don't Know": "not known",
    "Refused to Answer": "not answered",
    "": "not asked",
}


@dataclass(frozen=True)
class RawQuestion:
    """One raw column as the raw codebook describes it: text, type and unit."""

    variable: str
    question: str
    kind: str  # "yes/no", "number", "category", "text"
    unit: str = ""


def read_raw_codebook(path: str | Path) -> tuple[RawQuestion, ...]:
    """The raw export's codebook: ``variable, question, type, unit``, in questionnaire order."""
    path = Path(path)
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise VerbaliseError(f"cannot read the raw codebook {path}: {exc}") from exc
    needed = {"variable", "question", "type", "unit"}
    if not rows or not needed <= set(rows[0]):
        raise VerbaliseError(f"{path} is not a raw codebook with columns {sorted(needed)}")
    questions = tuple(
        RawQuestion(
            r["variable"], r["question"].strip(), r["type"].strip(), (r["unit"] or "").strip()
        )
        for r in rows
    )
    bad = [q.variable for q in questions if q.kind not in ("yes/no", "number", "category", "text")]
    if bad:
        raise VerbaliseError(f"unknown question type(s) in {path}: {bad[:5]}")
    return questions


def read_raw_answers(
    path: str | Path, questions: Sequence[RawQuestion]
) -> dict[str, dict[str, str]]:
    """``record id -> {variable: value}`` from the raw export: ``sid`` plus the codebook's
    columns."""
    path = Path(path)
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            missing = [q.variable for q in questions if q.variable not in (reader.fieldnames or [])]
            if "sid" not in (reader.fieldnames or []) or missing:
                raise VerbaliseError(
                    f"{path} lacks 'sid' or {len(missing)} codebook column(s): {missing[:5]}"
                )
            table = {
                row["sid"]: {q.variable: row[q.variable].strip() for q in questions}
                for row in reader
            }
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise VerbaliseError(f"cannot read the raw answers {path}: {exc}") from exc
    return table


def duration_text(value: str, unit: str) -> str:
    """A number as the family would say it: days become hours or minutes below a day, months
    above two months; other units keep their name."""
    try:
        number = float(value)
    except ValueError:
        return value
    if unit != "days":
        plain = f"{number:g}"
        return f"{plain} {unit}".strip()
    if number >= 60:
        return f"{number:g} days (about {number / 30:.0f} months)"
    if number >= 1:
        return f"{number:g} days" if number != 1 else "1 day"
    hours = number * 24
    if hours >= 1:
        return f"about {hours:.0f} hour{'s' if round(hours) != 1 else ''}"
    return f"about {hours * 60:.0f} minutes"


@dataclass(frozen=True)
class RawVerbaliser:
    """One pinned rule over the raw questionnaire, with the per-record answers it reads."""

    rule: str
    questions: tuple[RawQuestion, ...]
    answers: Mapping[str, Mapping[str, str]]

    def __post_init__(self) -> None:
        if self.rule not in RAW_RULES:
            raise VerbaliseError(
                f"unknown raw verbalisation rule {self.rule!r}; use one of {RAW_RULES}"
            )
        if not self.questions:
            raise VerbaliseError("the raw codebook names no questions")

    @property
    def hash(self) -> str:
        """Over the rule and the codebook (texts, types, units) — not over the answers."""
        payload = {
            "rule": self.rule,
            "sections": [*SECTIONS, ("", OTHER_SECTION)],
            "questions": [[q.variable, q.question, q.kind, q.unit] for q in self.questions],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "hash": self.hash, "questions": len(self.questions)}

    def check_covers(self, record_ids: Sequence[str]) -> None:
        missing = [r for r in record_ids if r not in self.answers]
        if missing:
            raise VerbaliseError(
                f"{len(missing)} record(s) have no raw questionnaire row: {missing[:5]}"
            )

    def questionnaire_of(self, record: Any) -> str:
        row = self.answers.get(record.record_id)
        if row is None:
            raise VerbaliseError(f"record {record.record_id!r} has no raw questionnaire row")
        return self.questionnaire(row)

    def questionnaire(self, row: Mapping[str, str]) -> str:
        lines = []
        if self.rule == RAW_POSITIVES:
            lines.append(
                "QUESTIONNAIRE (the family's answers to a fixed list of questions; only the "
                "answers that carry information are listed — yes answers, durations and amounts "
                "above zero, choices made, and details given):"
            )
            for title, members in self._sections():
                items = [s for q in members if (s := self._positive(q, row.get(q.variable, "")))]
                if title == OTHER_SECTION and not items:
                    continue
                lines.append(f"- {title}: " + ("; ".join(items) + "." if items else "none."))
        else:
            lines.append(
                "QUESTIONNAIRE (the family's answers to a fixed list of questions, as given):"
            )
            for title, members in self._sections():
                if title == OTHER_SECTION and not members:
                    continue
                lines.append(f"[{title}]")
                lines.extend(self._full(q, row.get(q.variable, "")) for q in members)
        return "\n".join(lines)

    def _sections(self) -> list[tuple[str, list[RawQuestion]]]:
        groups: list[tuple[str, list[RawQuestion]]] = [(t, []) for _, t in SECTIONS]
        other: list[RawQuestion] = []
        for q in self.questions:
            for (prefix, _), (_, members) in zip(SECTIONS, groups, strict=True):
                if q.variable.startswith(prefix):
                    members.append(q)
                    break
            else:
                other.append(q)
        return [*groups, (OTHER_SECTION, other)]

    @staticmethod
    def _text(q: RawQuestion) -> str:
        return q.question.replace("[name]", "the deceased").rstrip("?").rstrip(".").strip()

    def _positive(self, q: RawQuestion, value: str) -> str | None:
        """The statement an informative answer makes under R1; ``None`` when it makes none."""
        text = self._text(q)
        if q.kind == "yes/no":
            return text if value == "Yes" else None
        if q.kind == "number":
            try:
                number = float(value)
            except ValueError:
                return None
            return f"{text}: {duration_text(value, q.unit)}" if number > 0 else None
        if value in RAW_ANSWER_WORDS:
            return None
        return f"{text}: {value}"

    def _full(self, q: RawQuestion, value: str) -> str:
        text = self._text(q)
        if q.kind == "number":
            if value == "":
                return f"{text}: not asked"
            try:
                return f"{text}: {duration_text(value, q.unit)}"
            except ValueError:
                return f"{text}: {value}"
        return f"{text}: {RAW_ANSWER_WORDS.get(value, value)}"


#: Fabricated raw answers for the sample prompt (the same invented death as SAMPLE_RECORD).
SAMPLE_RAW_ANSWERS: dict[str, str] = {
    "a1_01_10": "Yes",
    "a2_01": "14",
    "a2_02": "Yes",
    "a2_03": "10",
    "a2_04": "Moderate",
    "a2_05": "On and Off",
    "a2_32": "Yes",
    "a2_33": "12",
    "a2_36": "Yes",
    "a2_37": "5",
    "a2_38": "Continuous",
    "a2_39_1": "Lying",
    "a2_40": "Yes",
    "a4_01": "No",
    "a5_01_8": "Yes",
}


def sample_raw_prompt(verbaliser: RawVerbaliser) -> str:
    """The user message for the fabricated record under a raw rule: fabricated data only."""
    row = {
        q.variable: SAMPLE_RAW_ANSWERS.get(q.variable, "No" if q.kind == "yes/no" else "")
        for q in verbaliser.questions
    }
    return "\n".join(
        [
            demographics_line(
                sex=SAMPLE_RECORD["sex"],
                age_years=SAMPLE_RECORD["age_years"],
                site=SAMPLE_RECORD["site"],
            ),
            verbaliser.questionnaire(row),
            "NARRATIVE:",
            narrative_text(SAMPLE_RECORD["narrative"]),
        ]
    )


#: A fabricated record for the sample prompt shown on the run viewer: no real death behind it.
SAMPLE_RECORD: dict[str, Any] = {
    "sex": "female",
    "age_years": 58,
    "site": "Example",
    "answers_yes": {"a1_01_10", "a2_02", "a2_04", "a2_32", "a2_36", "a2_37", "a2_40"},
    "answers_dk": {"a2_03", "a4_06"},
    "narrative": (
        "She had high blood pressure for many years and took tablets from [HOSPITAL]. "
        "Two weeks before she died she developed a cough and a fever, then her breathing "
        "became fast and difficult, worse at night. [DOCTOR] gave her an injection on [DATE]. "
        "She died at home three days later while sleeping."
    ),
}


def sample_prompt(verbaliser: Verbaliser, *, include_narrative: bool = True) -> str:
    """The user message for :data:`SAMPLE_RECORD` under this rule: fabricated data only."""
    answers = [
        "yes"
        if q in SAMPLE_RECORD["answers_yes"]
        else "dk"
        if q in SAMPLE_RECORD["answers_dk"]
        else "no"
        for q in verbaliser.questions
    ]
    return verbaliser.render(
        answers,
        narrative=SAMPLE_RECORD["narrative"],
        sex=SAMPLE_RECORD["sex"],
        age_years=SAMPLE_RECORD["age_years"],
        site=SAMPLE_RECORD["site"],
        include_narrative=include_narrative,
    )
