"""Derivations: the one file a user fills in → the training-layout files a package's models read.

A package with an ``upload`` section takes one file from the user (D18). Its ``derive`` names a
method here, which rebuilds every input file of the package, in the exact training layout, from
that one file. The checks run on the user's file first (each column against the values seen in
training, D11), then on the derived files, so a value the models never saw is still refused.

``phmrc-adult-openva-1.2.0``
    The user's file is the PHMRC adult questionnaire as collected: ``sid``, ``site``, sex
    (``g1_05``), year of death (``g1_06y``), the two ages (``g1_07a``, ``g5_04a``), the 162
    answers of sections a1-a5 in the GHDx order, and the narrative. From it:

    * ``main`` (``phmrc_harness.csv``'s layout): the context columns as
      ``export_phmrc_for_harness.py`` built them, and the 166 yes/no/dk questions from openVA
      1.2.0's ``ConvertData.phmrc`` (adult, default cut-offs), ported below rule for rule.
    * ``raw`` (``phmrc_raw_questionnaire.csv``'s layout): the 162 answers as
      ``export_phmrc_raw_for_p6_2_2.py`` wrote them (trimmed; pandas's missing-value words as
      blank; numbers in the 8 columns pandas read as decimals written as decimals).

    The port was compared with openVA's own output: 0 of 7,841 × 168 cells differ. Each package
    export repeats the comparison on every training-file record (``derivation_check``).

openVA's rules are kept as they are, quirks included: ``a4_04`` (cigarettes a day) is coded from
``a4_03``'s values, and an answer no rule names keeps its text, which the derived file's checks
then refuse (the training files hold only yes, no and dk).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from va.package import Column, InputFile, PackageError

PHMRC_ADULT = "phmrc-adult-openva-1.2.0"

#: Sections a1-a5 of the PHMRC adult questionnaire, in the GHDx file's order: openVA reads the
#: columns from a1_01_1 to a5_04, and the raw training file holds exactly these.
ANSWERS: tuple[str, ...] = (
    "a1_01_1", "a1_01_2", "a1_01_3", "a1_01_4", "a1_01_5", "a1_01_6", "a1_01_7", "a1_01_8",
    "a1_01_9", "a1_01_10", "a1_01_11", "a1_01_12", "a1_01_13", "a1_01_14", "a2_01", "a2_02",
    "a2_03", "a2_04", "a2_05", "a2_06", "a2_07", "a2_08", "a2_09_1a", "a2_09_1b", "a2_09_2a",
    "a2_09_2b", "a2_10", "a2_11", "a2_12", "a2_13", "a2_14", "a2_15", "a2_16", "a2_17", "a2_18",
    "a2_19", "a2_20", "a2_21", "a2_22", "a2_23", "a2_24", "a2_25", "a2_26", "a2_27", "a2_28",
    "a2_29", "a2_30", "a2_31", "a2_32", "a2_33", "a2_34", "a2_35", "a2_36", "a2_37", "a2_38",
    "a2_39_1", "a2_39_2", "a2_40", "a2_41", "a2_42", "a2_43", "a2_44", "a2_45", "a2_46a",
    "a2_46b", "a2_47", "a2_48", "a2_49", "a2_50", "a2_51", "a2_52", "a2_53", "a2_54", "a2_55",
    "a2_56", "a2_57", "a2_58", "a2_59", "a2_60", "a2_61", "a2_62", "a2_63_1", "a2_63_2", "a2_64",
    "a2_65", "a2_66", "a2_67", "a2_68", "a2_69", "a2_70", "a2_71", "a2_72", "a2_73", "a2_74",
    "a2_75", "a2_76", "a2_77", "a2_78", "a2_79", "a2_80", "a2_81", "a2_82", "a2_83", "a2_84",
    "a2_85", "a2_86", "a2_87_1", "a2_87_2", "a2_87_3", "a2_87_4", "a2_87_5", "a2_87_6", "a2_87_7",
    "a2_87_8", "a2_87_9", "a2_87_10a", "a2_87_10b", "a3_01", "a3_02", "a3_03", "a3_04", "a3_05",
    "a3_06", "a3_07", "a3_08", "a3_09", "a3_10", "a3_11", "a3_12", "a3_13", "a3_14", "a3_15",
    "a3_16", "a3_17", "a3_18", "a3_19", "a3_20", "a4_01", "a4_02_1", "a4_02_2", "a4_02_3",
    "a4_02_4", "a4_02_5a", "a4_02_5b", "a4_02_6", "a4_02_7", "a4_03", "a4_04", "a4_05", "a4_06",
    "a5_01_1", "a5_01_2", "a5_01_3", "a5_01_4", "a5_01_5", "a5_01_6", "a5_01_7", "a5_01_8",
    "a5_01_9a", "a5_02", "a5_03", "a5_04",
)  # fmt: skip
GENERAL = ("site", "g1_05", "g1_06y", "g1_07a", "g5_04a")
NARRATIVE = "narrative"
UPLOAD_HEADER: tuple[str, ...] = ("sid", *GENERAL, *ANSWERS, NARRATIVE)

#: The general columns' questions (GHDx 2013 codebook).
GENERAL_QUESTIONS = {
    "sid": "Study ID (PHMRC newid): the same death has the same id in its results",
    "site": "Site",
    "g1_05": "Sex of deceased",
    "g1_06y": "Date of death [year]",
    "g1_07a": "Last known age of the deceased [years]",
    "g5_04a": "What was the last known age of the deceased? [years]",
}

# --------------------------------------------------------------------------------------------
# openVA 1.2.0, phmrc_adult_convert(type = "default"): ConvertData.r, toBinary_file9 (cut-offs),
# toBinary_file10 (groupings) and toBinary_unhandeled. Output coding: "Y", "" (no), "." (missing).

_MISS = ("Don't Know", "Refused to Answer")
# R's as.numeric(): a decimal number, surrounding spaces allowed.
_R_NUMBER = re.compile(r"^\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*$")
#: Days (or years for g1_07a) above which the symptom is "yes".
CUTOFFS = {
    "a2_01": 528.8, "a2_03": 8.8, "a2_08": 3.1, "a2_15": 0.3, "a2_22": 54.1, "a2_24": 55.2,
    "a2_26": 36.0, "a2_28": 20.3, "a2_33": 107.0, "a2_37": 100.3, "a2_41": 43.0, "a2_48": 4.9,
    "a2_54": 3.2, "a2_58": 55.2, "a2_62": 16.7, "a2_65": 45.4, "a2_68": 34.4, "a2_70": 3.2,
    "a2_73": 2.2, "a2_76": 1.1, "a2_79": 7.8, "a2_83": 0.0, "a2_86": 20.4, "a3_08": 2.9,
    "a4_03": 1.2, "a5_04": 8.5, "g1_07a": 67.6,
}  # fmt: skip
#: openVA codes a4_04 (cigarettes a day) from a4_03's values (pipe or chewing tobacco).
CUTOFF_FROM = {"a4_04": ("a4_03", 4.2)}
_DK, _DR = ("Don't Know",), ("Don't Know", "Refused to Answer")
#: symptom: (source, yes values, no values, missing values)
GROUPS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "a2_19": ("a2_19", ("Moderate", "Large"), ("Slight",), _DK),
    "a2_04": ("a2_04", ("Moderate", "Severe"), ("Mild",), _DK),
    "a2_05": ("a2_05", ("Continuous",), ("On and Off", "Only at Night"), _DK),
    "a2_05_s1": ("a2_05", ("On and Off",), ("Continuous", "Only at Night"), _DK),
    "a2_38": ("a2_38", ("Continuous",), ("On and Off",), _DK),
    "a2_38_s1": ("a2_38", ("On and Off",), ("Continuous",), _DK),
    "a2_44": ("a2_44", (">24 hr",), ("<30 minutes", "0.5-24 hours"), _DR),
    "a2_46a": ("a2_46a", ("Upper/middle chest", "Lower chest"), ("Left Arm", "Other"), _DR),
    "a2_46a_s1": ("a2_46a", ("Left Arm",), ("Upper/middle chest", "Lower chest", "Other"), _DR),
    "a2_46b": ("a2_46a", ("Other",), ("Left Arm", "Upper/middle chest", "Lower chest"), _DR),
    "a2_59": ("a2_59", ("Both",), ("Liquids", "Solids"), _DR),
    "a2_63_1": ("a2_63_1", ("Lower belly",), ("Upper belly",), _DR),
    "a2_63_2": ("a2_63_2", ("Lower belly",), ("Upper belly",), _DR),
    "a2_71": ("a2_71", ("Rapidly/Fast",), ("Slow(ly)",), _DR),
    "a2_75": ("a2_75", ("Suddenly",), ("Slowly",), _DK),
    "a2_80": ("a2_80", ("Suddenly",), ("Slowly",), _DK),
    "a4_06": ("a4_06", ("Moderate", "High"), ("Low",), _DR),
    "a4_06_s1": ("a4_06", ("Low",), ("Moderate", "High"), _DR),
    "a2_66": ("a2_66", ("Rapidly/Fast",), ("Slow(ly)",), _DK),
    "g1_05": ("g1_05", ("Female",), ("Male",), ("Don't Know", "")),
    "g1_05_s1": ("g1_05", ("Male",), ("Female",), ("Don't Know", "")),
}
_RASH = ("Face", "Trunk", "Extremities", "Everywhere", "Other")
_POSITION = ("Lying", "Sitting", "Walking/Exertion", "Didn't matter")
#: symptom: (first source, second source, yes value, no values, missing values). The second
#: source can only turn the symptom to yes (openVA's toBinary_group2).
PAIRS: dict[str, tuple[str, str, str, tuple[str, ...], tuple[str, ...]]] = {
    **{
        name: ("a2_09_1a", "a2_09_2a", where, tuple(v for v in _RASH if v != where), _DK)
        for name, where in (
            ("a2_09_1a", "Face"),
            ("a2_09_1a_s1", "Trunk"),
            ("a2_09_1a_s2", "Extremities"),
            ("a2_09_1a_s3", "Everywhere"),
            ("a2_09_1b", "Other"),
        )
    },
    **{
        name: (
            "a2_39_1",
            "a2_39_2",
            where,
            tuple(v for v in _POSITION if v != where),
            # openVA lists "Didn't matter" as missing for the first three, too.
            (("Didn't matter",) if where != "Didn't matter" else ()) + _MISS[::-1],
        )
        for name, where in (
            ("a2_39_1", "Lying"),
            ("a2_39_1_s1", "Sitting"),
            ("a2_39_1_s2", "Walking/Exertion"),
            ("a2_39_1_s3", "Didn't matter"),
        )
    },
}
#: Columns openVA drops (second answers folded into PAIRS, and "specify" texts and units).
DROPPED = frozenset({"a2_09_2a", "a2_09_2b", "a2_39_2", "a2_87_10b", "a3_11", "a3_16", "a4_02_5b"})
_PLAIN = {"Yes": "Y", "No": "", "Don't Know": ".", "Refused to Answer": ".", "": "."}
_FINAL = {"YesYes": "Y", "NoNo": "", "MissingMissing": "."}


def _cutoff(value: str, cut: float) -> str:
    if value in _MISS:
        return "."
    if _R_NUMBER.match(value):
        return "YesYes" if float(value) > cut else "NoNo"
    return value


def _group(value: str, yes: Sequence[str], no: Sequence[str], missing: Sequence[str]) -> str:
    if value in yes:
        return "YesYes"
    if value in no:
        return "NoNo"
    if value in missing:
        return "MissingMissing"
    return value


def openva_symptoms(record: Mapping[str, str]) -> dict[str, str]:
    """openVA's 168 adult symptoms for one record, coded "Y", "" or "."."""
    out = {name: _PLAIN.get(record[name], "") for name in ("g1_05", "g1_07a", *ANSWERS)}
    for name, cut in CUTOFFS.items():
        out[name] = _cutoff(record[name], cut)
    for name, (source, cut) in CUTOFF_FROM.items():
        out[name] = _cutoff(record[source], cut)
    for name, (source, yes, no, missing) in GROUPS.items():
        out[name] = _group(record[source], yes, no, missing)
    for name, (first, second, yes, no, missing) in PAIRS.items():
        value = _group(record[first], (yes,), no, missing)
        out[name] = "YesYes" if record[second] == yes else value
    for name in DROPPED:
        out.pop(name, None)
    return {name: _FINAL.get(value, value) for name, value in out.items()}


SYMPTOMS = frozenset(openva_symptoms(dict.fromkeys(UPLOAD_HEADER, "")))


def symptom_sources(name: str) -> tuple[str, ...]:
    """The user's columns one openVA symptom is computed from."""
    if name in CUTOFF_FROM:
        return (CUTOFF_FROM[name][0],)
    if name in GROUPS:
        return (GROUPS[name][0],)
    if name in PAIRS:
        return PAIRS[name][:2]
    return (name,)


# --------------------------------------------------------------------------------------------
# The two training layouts

#: export_phmrc_for_harness.py: openVA coding → the harness's answer coding.
SYMPTOM_CODES = {"Y": "yes", "": "no", ".": "dk"}
SEX = {"Male": "male", "Female": "female"}
MAIN_CONSTANTS = {"study": "phmrc", "module": "adult", "physician_reviewed": "1"}
#: main column: the user's columns it comes from (constants come from none).
MAIN_CONTEXT = {
    "sid": ("sid",),
    "study": (),
    "site": ("site",),
    "module": (),
    "physician_reviewed": (),
    "physician_cause": (),
    "year": ("g1_06y",),
    "sex": ("g1_05",),
    "age_years": ("g5_04a",),
    NARRATIVE: (NARRATIVE,),
}
#: Missing-value words pandas 2 reads as blank (pandas._libs.parsers.STR_NA_VALUES).
PANDAS_NA = frozenset({
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
})  # fmt: skip
#: Answer columns pandas read as decimals (and so wrote as "7.0") and as whole numbers.
RAW_DECIMAL = frozenset({"a2_54", "a2_62", "a2_70", "a2_76", "a2_79", "a2_83", "a3_16", "a5_04"})
RAW_WHOLE = frozenset({
    "a2_01", "a2_03", "a2_08", "a2_15", "a2_22", "a2_24", "a2_26", "a2_28", "a2_33", "a2_37",
    "a2_41", "a2_48", "a2_58", "a2_65", "a2_68", "a2_73", "a2_86", "a3_08", "a3_11", "a4_03",
    "a4_04",
})  # fmt: skip


def _number_or_blank(value: str) -> str:
    """export_phmrc_for_harness.numeric_or_blank: '51' and '51.0' → '51'; text → ''."""
    try:
        number = float(value)
    except ValueError:
        return ""
    if not math.isfinite(number):
        return ""
    return str(int(number)) if number.is_integer() else str(number)


def _raw_value(name: str, value: str) -> str:
    """One answer as the raw training file holds it."""
    value = "" if value in PANDAS_NA else value.strip()
    if (name in RAW_DECIMAL or name in RAW_WHOLE) and _R_NUMBER.match(value):
        number = float(value)
        if name in RAW_WHOLE and number.is_integer():
            return str(int(number))
        return repr(number)
    return value


def _main_row(record: Mapping[str, str], header: Sequence[str]) -> dict[str, str]:
    symptoms = openva_symptoms(record)
    row = {
        "sid": record["sid"],
        **MAIN_CONSTANTS,
        "site": record["site"],
        "physician_cause": "",
        "year": _number_or_blank(record["g1_06y"]),
        "sex": SEX.get(record["g1_05"], ""),
        "age_years": _number_or_blank(record["g5_04a"]),
        NARRATIVE: record[NARRATIVE],
    }
    for name in header:
        if name not in row:
            # A value no rule names keeps its text: the derived file's check refuses it.
            row[name] = SYMPTOM_CODES.get(symptoms[name], symptoms[name])
    return {name: row[name] for name in header}


def _raw_row(record: Mapping[str, str], header: Sequence[str]) -> dict[str, str]:
    return {
        name: record[name] if name == "sid" else _raw_value(name, record[name]) for name in header
    }


class PhmrcAdult:
    """``phmrc-adult-openva-1.2.0``: the PHMRC adult questionnaire → ``main`` and ``raw``."""

    method = PHMRC_ADULT
    upload_header = UPLOAD_HEADER
    builds = ("main", "raw")

    def producible(self, input_id: str) -> frozenset[str]:
        if input_id == "main":
            return frozenset(MAIN_CONTEXT) | SYMPTOMS
        if input_id == "raw":
            return frozenset(("sid", *ANSWERS))
        return frozenset()

    def check(self, upload: InputFile, inputs: Sequence[InputFile]) -> None:
        if upload.header != self.upload_header:
            raise PackageError(f"upload: the header is not the layout {self.method} reads")
        if upload.key != "sid":
            raise PackageError("upload: the id column must be sid")
        for item in inputs:
            if item.id not in self.builds:
                raise PackageError(f"{self.method} builds {list(self.builds)}, not {item.id!r}")
            if item.key != "sid":
                raise PackageError(f"input {item.id!r}: the id column must be sid")
            missing = [c for c in item.header if c not in self.producible(item.id)]
            if missing:
                raise PackageError(
                    f"{self.method} cannot build input {item.id!r}'s columns {missing[:8]}"
                )
            for column in item.columns:
                if column.type == "constant" and column.name in MAIN_CONSTANTS:
                    if column.allowed != (MAIN_CONSTANTS[column.name],):
                        raise PackageError(f"input {item.id!r}: {column.name} is not the constant")

    def derive(
        self, records: Sequence[Mapping[str, str]], inputs: Sequence[InputFile]
    ) -> dict[str, list[dict[str, str]]]:
        """Each input file's rows, in its training layout, from the user's records."""
        tables: dict[str, list[dict[str, str]]] = {}
        for item in inputs:
            make = _main_row if item.id == "main" else _raw_row
            tables[item.id] = [make(record, item.header) for record in records]
        return tables

    def sources(self, input_id: str, column: str) -> tuple[str, ...]:
        """The user's columns one derived column comes from."""
        if input_id == "main":
            return MAIN_CONTEXT[column] if column in MAIN_CONTEXT else symptom_sources(column)
        return (column,)


DERIVERS: dict[str, Any] = {PHMRC_ADULT: PhmrcAdult()}


def deriver(method: str) -> Any:
    try:
        return DERIVERS[method]
    except KeyError:
        raise PackageError(f"this tool has no derivation {method!r}") from None


# --------------------------------------------------------------------------------------------
# For the export: the upload's specification and the derivation check


def read_by(method: str, inputs: Sequence[InputFile], read_inputs: set[str]) -> set[str]:
    """The user's columns some model reads: a source of a read column of a read input."""
    found: set[str] = set()
    for item in inputs:
        if item.id not in read_inputs:
            continue
        for column in item.columns:
            if column.read:
                found.update(deriver(method).sources(item.id, column.name))
    return found


def upload_input(
    *,
    method: str,
    training: Sequence[Mapping[str, str]],
    raw_codebook: Sequence[Mapping[str, str]],
    inputs: Sequence[InputFile],
    read_inputs: set[str],
) -> InputFile:
    """The one file's specification, from the training records in its layout (D11, D18)."""
    method_ = deriver(method)
    read = read_by(method, inputs, read_inputs)
    book = {row["variable"]: row for row in raw_codebook}
    if [name for name in ANSWERS if name not in book]:
        raise PackageError("the raw codebook does not name every a1-a5 answer")
    narrative = next(
        (c for item in inputs for c in item.columns if c.name == NARRATIVE and c.type == "text"),
        None,
    )

    def seen(name: str) -> tuple[list[str], bool]:
        values = {row[name].strip() for row in training}
        return sorted(v for v in values if v), "" in values

    def numbers(values: Sequence[str]) -> tuple[float, float] | None:
        found = [float(v) for v in values if _R_NUMBER.match(v)]
        return (min(found), max(found)) if found else None

    specs = [Column("sid", "id", read=False, question=GENERAL_QUESTIONS["sid"])]
    for name in method_.upload_header[1:]:
        is_read = name in read
        values, blank = seen(name) if name != NARRATIVE else ([], True)
        if not is_read:
            # No model of this package reads it: any value is accepted, as in the main layout.
            question = GENERAL_QUESTIONS.get(name) or book.get(name, {}).get("question", "")
            specs.append(Column(name, "text", read=False, question=question))
        elif name == NARRATIVE:
            specs.append(
                Column(
                    name,
                    "text",
                    read=is_read,
                    question=narrative.question if narrative else "The verbal autopsy narrative",
                    min_content_words=narrative.min_content_words if narrative and is_read else 0,
                )
            )
        elif name in ("site", "g1_05"):
            specs.append(
                Column(name, "category", allowed=tuple(values), blank=blank, read=is_read,
                       question=GENERAL_QUESTIONS[name])
            )  # fmt: skip
        elif name in ("g1_06y", "g1_07a", "g5_04a"):
            words = tuple(v for v in values if not _R_NUMBER.match(v))
            # g5_04a gives the age the adult rule (R2) checks after derivation: no range here,
            # so an age under 15 is excluded with that rule's reason.
            span = None if name == "g5_04a" else numbers(values)
            specs.append(
                Column(name, "number", allowed=words, range=span, blank=blank, read=is_read,
                       question=GENERAL_QUESTIONS[name], unit="years" if name != "g1_06y" else "")
            )  # fmt: skip
        else:
            entry = book[name]
            question = entry["question"]
            if entry["type"] in ("yes/no", "category"):
                spec = Column(name, "category", allowed=tuple(values), blank=blank,
                              read=is_read, question=question)  # fmt: skip
            elif entry["type"] == "number":
                spec = Column(name, "number", range=numbers(values), blank=blank, read=is_read,
                              question=question, unit=entry.get("unit", ""))  # fmt: skip
            elif entry["type"] == "text":
                spec = Column(name, "text", read=is_read, question=question)
            else:
                raise PackageError(f"{name}: raw codebook type {entry['type']!r} has no rule")
            specs.append(spec)
    return InputFile(
        id="main",
        template="main_template.csv",
        description=(
            "One row per death: the PHMRC adult questionnaire as collected (site, sex, year of "
            "death, the two ages, the 162 answers of sections a1-a5 in the GHDx file's order) "
            "and the narrative. The tool builds the files the models were trained on from it."
        ),
        columns=tuple(specs),
    )


def derivation_check(
    method: str,
    upload: Sequence[Mapping[str, str]],
    inputs: Sequence[InputFile],
    training: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, Any]:
    """Derive every training record from its upload row and compare cell by cell."""
    derived = deriver(method).derive(upload, inputs)
    result: dict[str, Any] = {
        "method": method,
        "records": len(upload),
        # The reference cause: kept in the training file's layout, absent from the user's file.
        "not_compared": ["physician_cause"],
        "files": {},
    }
    for item in inputs:
        expected = {row["sid"]: row for row in training[item.id]}
        rows = derived[item.id]
        if sorted(r["sid"] for r in rows) != sorted(expected):
            raise PackageError(f"{item.id}: the upload rows are not the training file's records")
        differing = [
            (row["sid"], name)
            for row in rows
            for name in item.header
            if name != "physician_cause" and row[name] != expected[row["sid"]][name]
        ]
        result["files"][item.id] = {
            "cells": len(rows) * len(item.header),
            "differing": len(differing),
            "first_differences": [f"{sid}:{name}" for sid, name in differing[:5]],
        }
    return result
