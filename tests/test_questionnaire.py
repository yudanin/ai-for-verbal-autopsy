"""Stage 4 of the format twin: WHO 2012 questionnaire answers, and pyCrossVA's conversion back."""

from __future__ import annotations

import csv
from dataclasses import replace

import pytest

from synth_fakes import (
    EXPORT_EXTRAS,
    MAPPING,
    default_export_columns,
    fake_extras,
    fake_probbase,
    write_mapping_inputs,
)
from va.synth.indicators import ABSENT, MISSING, PRESENT, demographic_values
from va.synth.inputs import WHO2012_MOCK_EXPORT
from va.synth.questionnaire import (
    QuestionnaireError,
    answer_questions,
    codebook_rows,
    load_question_map,
    lossy_indicators,
    to_indicators,
)


@pytest.fixture
def fake(tmp_path):
    probbase = fake_probbase()
    mapping, export = write_mapping_inputs(tmp_path)
    return probbase, load_question_map(probbase, mapping, export, extras=fake_extras())


def coded(probbase, *, present=(), missing=(), age=30, sex="female"):
    demographics = demographic_values(age, sex)
    values = []
    for ind in probbase.indicators:
        if demographics.get(ind.probbase_name) == 1 or ind.name in present:
            values.append(PRESENT)
        elif ind.name in missing:
            values.append(MISSING)
        else:
            values.append(ABSENT)
    return tuple(values)


def answered(probbase, qmap, values):
    return dict(zip(qmap.columns, answer_questions(values, probbase, qmap), strict=True))


def test_the_map_keeps_export_order_and_drops_cells_that_are_not_questions(fake):
    _, qmap = fake
    assert "Not Found" not in qmap.columns
    assert qmap.columns[-2:] == ("3B110A", "3E600")
    assert qmap.owners["3B100"].indicator == "FEVER"
    assert qmap.indicators_read_from("3B100") == ("FEVER", "AC_FEVER")
    assert qmap.question("3E600") == "Injured by a fire arm?"
    assert qmap.question("3B130") == "Question 3B130?"


def test_conversion_follows_pycrossva(fake):
    _, qmap = fake
    answers = dict.fromkeys(qmap.columns, "")
    answers.update(
        {
            "1A260C": "yes",
            "1A110": "yes",
            "3B100": "yes",
            "3B110B": "yes",
            "3A100": "dk",
            "3B130": "Yes",
            "3C300": "no",
            "3E110": "yes",
            "3D100": "yes",
        }
    )
    got = to_indicators(answers, qmap)
    assert got["FEVER"] == got["AC_FEVER"] == got["CH_FEVER"] == 1  # AC_FEVER reads 3B100 too
    assert got["TUBER"] == 0  # dk is not yes
    assert got["COUGH"] == 0  # compared exactly, as pyCrossVA does
    assert got["CS_PREV"] == 1  # its condition is "no"
    assert got["TRAFFIC"] == 0  # yes, but its prerequisite INJURY is empty
    assert got["BORN_EARLY"] == 0
    assert got["MAGEGP2"] == 0  # empty is absent
    with pytest.raises(QuestionnaireError, match="no answer for 3B130"):
        to_indicators({k: v for k, v in answers.items() if k != "3B130"}, qmap)


def test_answers_follow_the_indicators_and_the_skip_rules(fake):
    probbase, qmap = fake
    values = coded(probbase, present={"FEVER", "AC_FEVER", "COUGH"}, missing={"TUBER", "TRAFFIC"})
    answers = answered(probbase, qmap, values)
    # Demographic questions are always answered.
    assert [answers[q] for q in ("1A260A", "1A260B", "1A260C", "1A260G")] == [
        "no",
        "no",
        "yes",
        "no",
    ]
    assert (answers["1A110A"], answers["1A110"]) == ("no", "yes")
    assert (answers["1A260L"], answers["1A260M"], answers["1A260N"]) == ("no", "yes", "no")
    assert answers["3B100"] == "yes"
    assert answers["3B110A"] == "yes"  # AC_FEVER keeps its own question in the export
    assert answers["3B110B"] == ""  # InterVA-4 does not ask CH_FEVER when AC_FEVER is present
    assert answers["3A100"] == "dk"  # missing
    assert answers["3B530"] == "no"
    assert answers["3C300"] == "yes"  # CS_PREV is absent, and its condition is "no"
    assert answers["3D100"] == ""  # BORN_EARLY's prerequisite NEONATE is absent
    assert answers["3E100"] == "no"
    assert answers["3E110"] == ""  # TRAFFIC is coded missing, but is not asked without INJURY
    assert answers["3E600"] == ""


def test_a_man_is_not_asked_questions_only_women_are_asked(fake):
    probbase, qmap = fake
    answers = answered(probbase, qmap, coded(probbase, sex="male", present={"INJURY"}))
    assert [answers[q] for q in ("1A260L", "1A260M", "1A260N")] == ["", "", ""]
    assert answers["3C300"] == ""  # CS_PREV's don't-ask list includes male
    assert answers["3E110"] == "no"
    assert answers["3E600"] == "no"  # carries no information, but is asked after an injury


def test_a_present_indicator_is_answered_even_where_a_rule_skips_it(fake):
    probbase, qmap = fake
    answers = answered(probbase, qmap, coded(probbase, present={"BORN_EARLY"}))
    assert answers["3D100"] == "yes"
    assert to_indicators(answers, qmap)["BORN_EARLY"] == 0  # pyCrossVA needs NEONATE


def test_the_round_trip_changes_only_indicators_the_mapping_cannot_carry(fake):
    probbase, qmap = fake
    values = coded(probbase, present={"FEVER", "CH_FEVER", "INJURY", "TRAFFIC"}, missing={"COUGH"})
    back = to_indicators(answered(probbase, qmap, values), qmap)
    drawn = {
        ind.name: int(v == PRESENT) for ind, v in zip(probbase.indicators, values, strict=True)
    }
    changed = {name for name in drawn if drawn[name] != back[name]}
    assert changed == {"AC_FEVER"}  # read from FEVER's question, so it follows FEVER
    assert changed <= lossy_indicators(qmap, probbase)


def test_lossy_indicators_are_shared_questions_and_foreign_prerequisites(fake):
    probbase, qmap = fake
    # CH_FEVER and TRAFFIC are not lossy: their prerequisite is InterVA-4's own "ask if".
    assert lossy_indicators(qmap, probbase) == {
        "AC_FEVER",
        "MAGEGP1",
        "MAGEGP2",
        "MAGEGP3",
        "BORN_EARLY",
    }


def test_the_codebook_describes_every_question(fake):
    _, qmap = fake
    rows = {r["variable"]: r for r in codebook_rows(qmap, module="adult")}
    assert list(rows) == list(qmap.columns)
    assert rows["3B100"]["interva4_indicators"] == "FEVER AC_FEVER"
    assert "AC_FEVER always equals FEVER" in rows["3B100"]["note"]
    assert "present when the answer is no" in rows["3C300"]["note"]
    assert rows["3E600"]["interva4_indicators"] == ""
    assert rows["3E600"]["note"] == "no information"
    assert {r["module"] for r in rows.values()} == {"adult"}


def _row(indicator, relationship=None, **changes):
    """MAPPING with one row changed; ``relationship`` adds the optional fifth field."""
    index = [r[0] for r in MAPPING].index(indicator)
    fields = ("indicator", "question", "condition", "prerequisite")
    row = {**dict(zip(fields, MAPPING[index], strict=True)), **changes}
    rows = list(MAPPING)
    rows[index] = (*(row[f] for f in fields), *([relationship] if relationship else []))
    return rows


@pytest.mark.parametrize(
    ("mapping", "columns", "message"),
    [
        (_row("TUBER", relationship="ge"), None, "only 'eq yes' and 'eq no'"),
        (_row("TUBER", condition="maybe"), None, "only 'eq yes' and 'eq no'"),
        (_row("TUBER", prerequisite="COUGH"), None, "not an earlier indicator"),
        ([MAPPING[1], MAPPING[0], *MAPPING[2:]], None, "not InterVA-4's, in input order"),
        (MAPPING, [c for c in default_export_columns() if c != "3B530"], r"no column .*3B530"),
        (MAPPING, [*default_export_columns(), "9Z999"], "does not read"),
        (_row("CH_FEVER", question="3B100", prerequisite=""), None, "exactly one of them"),
    ],
)
def test_a_mapping_this_stage_cannot_follow_is_refused(tmp_path, mapping, columns, message):
    paths = write_mapping_inputs(tmp_path, mapping, columns)
    with pytest.raises(QuestionnaireError, match=message):
        load_question_map(fake_probbase(), *paths, extras=fake_extras())


def test_a_repeated_export_column_is_kept_once_where_it_first_appears(tmp_path):
    columns = default_export_columns()
    paths = write_mapping_inputs(tmp_path, export_columns=[*columns, "3A100"])
    qmap = load_question_map(fake_probbase(), *paths, extras=fake_extras())
    assert qmap.columns == tuple(c for c in columns if c != "Not Found")
    assert qmap.dropped == ("Not Found", "3A100")


def test_an_extra_question_naming_an_unknown_indicator_is_refused(tmp_path):
    extras = fake_extras()
    extras["3E600"] = replace(extras["3E600"], prerequisite="NOPE")
    with pytest.raises(QuestionnaireError, match="unknown indicators"):
        load_question_map(fake_probbase(), *write_mapping_inputs(tmp_path), extras=extras)
    assert "3E600" in EXPORT_EXTRAS


def test_the_real_mapping_matches_the_mock_export(real_probbase, real_question_map):
    qmap = real_question_map
    assert len(qmap.columns) == 248 and qmap.dropped == ("Not Found", "3D460")
    assert set(qmap.extras) == {"1A110B", "3B320", "3B370A", "3E600", "3E610"}
    assert qmap.owners["3B310"].indicator == "VOMITING"
    assert qmap.owners["3B360"].indicator == "SWE_ABD"
    assert lossy_indicators(qmap, real_probbase) == {
        "BL_VOMIT",
        "AC_SWAB",
        "PEND_6W",
        "MEASRASH",
        "MAGEGP1",
        "MAGEGP2",
        "MAGEGP3",
        "DIED_D1",
        "DIED_D23",
        "DIED_D36",
        "DIED_W1",
    }


def test_the_mock_export_rows_convert_as_pycrossva_defines(real_question_map):
    with WHO2012_MOCK_EXPORT.cached_path().open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {k for k, v in to_indicators(rows[1], real_question_map).items() if v} == {"MTTV"}
    assert not any(to_indicators(rows[2], real_question_map).values())  # every answer dk
    assert not any(to_indicators(rows[3], real_question_map).values())  # every answer ref
