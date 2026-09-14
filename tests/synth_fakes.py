"""A tiny stand-in for InterVA-4's table, so stages 2 and 3 can be tested without it."""

from __future__ import annotations

import numpy as np

from va.synth.inputs import Indicator, Probbase

#: (probbase_name, position, description, dont_ask, ask_if)
ROWS = [
    ("elder", 1, "Age 65+ years", ("adult", "midage"), None),
    ("midage", 2, "Age 50-64 years", ("adult", "elder"), None),
    ("adult", 3, "Age 15-49 years", ("elder", "midage"), None),
    ("child", 4, "Age 5-14 years", ("adult", "elder", "midage"), None),
    ("under5", 5, "Age 1-4 years", ("adult", "elder", "midage"), None),
    ("infant", 6, "Age 1-11 months", ("adult", "elder", "midage"), None),
    ("neonate", 7, "Age <1 month (28 days)", ("adult", "elder", "midage"), None),
    ("male", 8, "Male", ("female",), None),
    ("female", 9, "Female", ("male",), None),
    ("magegp1", 10, "Woman 12-19 years", ("male", "midage", "elder", "magegp2", "magegp3"), None),
    ("magegp2", 11, "Woman 20-34 years", ("male", "midage", "elder", "magegp1", "magegp3"), None),
    ("magegp3", 12, "Woman 35-49 years", ("male", "midage", "elder", "magegp1", "magegp2"), None),
    ("tuber", 23, "History of tuberculosis", (), None),
    ("fever", 42, "Fever of any kind", (), None),
    ("ac_fever", 43, "Fever lasting < 2 weeks", ("ch_fever",), "fever"),
    ("ch_fever", 44, "Fever lasting 2 weeks or more", ("ac_fever",), "fever"),
    ("cough", 46, "Cough of any kind", (), None),
    ("swe_neck", 110, "Lumps/swelling in the neck", (), None),
    ("cs_prev", 132, "Mother had a previous C-section", ("male", "midage", "elder"), None),
    (
        "born_early",
        161,
        "Baby was born after < 34 weeks of pregnancy",
        ("adult", "midage", "elder"),
        None,
    ),
    ("injury", 211, "Suffered any injury or accident that lead to death", (), None),
    ("traffic", 212, "Road traffic accident", (), "injury"),
]

NAMES = [r[0] for r in ROWS]


def probabilities(**overrides: float) -> np.ndarray:
    """All zero except the named indicators."""
    probs = np.zeros(len(ROWS))
    for name, p in overrides.items():
        probs[NAMES.index(name)] = p
    return probs


#: (indicator, question id, condition, prerequisite) — a small copy of pyCrossVA's mapping shape.
MAPPING = [
    ("ELDER", "1A260A", "yes", ""),
    ("MIDAGE", "1A260B", "yes", ""),
    ("ADULT", "1A260C", "yes", ""),
    ("CHILD", "1A260D", "yes", ""),
    ("UNDER5", "1A260E", "yes", ""),
    ("INFANT", "1A260F", "yes", ""),
    ("NEONATE", "1A260G", "yes", ""),
    ("MALE", "1A110A", "yes", ""),
    ("FEMALE", "1A110", "yes", ""),
    ("MAGEGP1", "1A260L", "yes", "FEMALE"),
    ("MAGEGP2", "1A260M", "yes", "FEMALE"),
    ("MAGEGP3", "1A260N", "yes", "FEMALE"),
    ("TUBER", "3A100", "yes", ""),
    ("FEVER", "3B100", "yes", ""),
    ("AC_FEVER", "3B100", "yes", "FEVER"),  # reads its parent's question, like BL_VOMIT
    ("CH_FEVER", "3B110B", "yes", "FEVER"),
    ("COUGH", "3B130", "yes", ""),
    ("SWE_NECK", "3B530", "yes", ""),
    ("CS_PREV", "3C300", "no", ""),  # condition "no", like MTTV
    ("BORN_EARLY", "3D100", "yes", "NEONATE"),
    ("INJURY", "3E100", "yes", ""),
    ("TRAFFIC", "3E110", "yes", "INJURY"),
]

#: Questions the fake mapping does not read, and a cell that is not a question.
EXPORT_EXTRAS = ["3B110A", "Not Found", "3E600"]


def fake_extras():
    from va.synth.questionnaire import ExtraQuestion

    return {
        "3B110A": ExtraQuestion(
            "Fever for less than 2 weeks?", "AC_FEVER", "FEVER", "own question"
        ),
        "3E600": ExtraQuestion("Injured by a fire arm?", None, "INJURY", "no information"),
    }


def default_export_columns(mapping=None):
    """Every question the mapping reads, in mapping order, then EXPORT_EXTRAS."""
    mapping = MAPPING if mapping is None else mapping
    return list(dict.fromkeys(row[1] for row in mapping)) + EXPORT_EXTRAS


def write_mapping_inputs(folder, mapping=None, export_columns=None):
    """Write a fake mapping CSV and a fake export header; return their paths."""
    import csv

    mapping = MAPPING if mapping is None else mapping
    mapping_path = folder / "mapping.csv"
    with mapping_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "New Column Name",
                "New Column Documentation",
                "Source Column ID",
                "Source Column Documentation",
                "Relationship",
                "Condition",
                "Prerequisite",
                "Notes",
            ]
        )
        for indicator, question_id, condition, prerequisite, *relationship in mapping:
            writer.writerow(
                [
                    indicator,
                    indicator.lower(),
                    question_id,
                    f"Question {question_id}?",
                    relationship[0] if relationship else "eq",
                    condition,
                    prerequisite,
                    "",
                ]
            )
    if export_columns is None:
        export_columns = default_export_columns(mapping)
    export_path = folder / "export.csv"
    with export_path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerow(export_columns)
    return mapping_path, export_path


def fake_probbase(tables: dict[str, np.ndarray] | None = None) -> Probbase:
    tables = tables or {
        "B_ONE": probabilities(fever=1.0, ac_fever=0.9, cough=0.5, tuber=0.3, born_early=1.0),
        "B_TWO": probabilities(injury=1.0, traffic=1.0),
        "B_NONE": probabilities(),  # no symptom can ever be drawn
    }
    indicators = tuple(
        Indicator(
            position=pos,
            name=name.upper(),
            probbase_name=name,
            description=desc,
            question=desc,
            dont_ask=dont,
            ask_if=ask_if,
        )
        for name, pos, desc, dont, ask_if in ROWS
    )
    return Probbase(
        indicators=indicators,
        cause_codes=tuple(tables),
        prior_grades=dict.fromkeys(tables, "C"),
        grades={code: tuple("N" for _ in ROWS) for code in tables},
        probability_table=tables,
    )
