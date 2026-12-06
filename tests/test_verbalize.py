"""The verbalisation rules: codebook texts, openVA's derived symptoms as statements, V1 and V3,
the hash, and the fabricated sample."""

from __future__ import annotations

import csv

import pytest

from va.verbalize import (
    DERIVED,
    DROPPED,
    FULL,
    POSITIVES_ONLY,
    SAMPLE_RECORD,
    VerbaliseError,
    Verbaliser,
    demographics_line,
    narrative_text,
    read_question_texts,
    sample_prompt,
)

QUESTIONS = ("a1_01_1", "a2_02", "a2_03", "a2_05_s1", "a2_32", "a3_15", "a4_01", "a5_01_7", "g1_05")
TEXTS = {
    "a1_01_1": "Did Decedent Have Asthma?",
    "a2_02": "Did [name] have a fever?",
    "a2_03": "How many days did the fever last? [specify units]",
    "a2_05_s1": "What was the pattern of fever?",
    "a2_32": "Did [name] have a cough?",
    "a3_15": "Did she die during labor or delivery?",
    "a4_01": "Did [name] use tobacco?",
    "a5_01_7": "Decedent victim of violence",
    "g1_05": "Sex of deceased",
}
ANSWERS = ("no", "yes", "yes", "yes", "dk", "no", "", "no", "yes")


def test_positives_only_lists_yes_answers_by_section_with_derived_statements():
    v = Verbaliser(POSITIVES_ONLY, QUESTIONS, TEXTS)
    text = v.questionnaire(ANSWERS)
    assert text.startswith("QUESTIONNAIRE (")
    lines = text.splitlines()
    assert lines[1] == "- Conditions diagnosed before the final illness: none."
    assert lines[2] == (
        "- Signs and symptoms of the final illness: Did the deceased have a fever; "
        "the fever lasted more than 8.8 days; the fever came on and off."
    )
    assert lines[3] == "- Women's health: none."
    assert "- Injuries and accidents: none." in lines
    assert "Sex of deceased" not in text and "cough" not in text  # dk is not a positive


def test_full_rule_states_every_question_with_its_answer():
    v = Verbaliser(FULL, QUESTIONS, TEXTS)
    text = v.questionnaire(ANSWERS)
    assert "[Conditions diagnosed before the final illness]\nDid Decedent Have Asthma: no" in text
    assert "Did the deceased have a fever: yes" in text
    assert "the fever lasted more than 8.8 days" in text
    assert "the fever came on and off" in text
    assert "Did the deceased have a cough: not known" in text
    assert "Did the deceased use tobacco: not asked" in text
    assert "Sex of deceased" not in text  # the demographics line carries it
    # A derived symptom answered no gets its own negative statement, not "no".
    v_no = Verbaliser(FULL, ("a2_03",), TEXTS)
    assert "the fever lasted 8.8 days or less" in v_no.questionnaire(("no",)).splitlines()


def test_render_puts_demographics_questionnaire_then_narrative_and_handles_no_narrative():
    v = Verbaliser(POSITIVES_ONLY, QUESTIONS, TEXTS)
    text = v.render(ANSWERS, narrative="She fell.", sex="female", age_years=63.0, site="AP")
    lines = text.splitlines()
    assert lines[0] == "DEMOGRAPHICS: 63-year-old female, site AP."
    assert lines[1].startswith("QUESTIONNAIRE")
    assert lines[-2:] == ["NARRATIVE:", "She fell."]
    assert narrative_text(None) == "(no narrative was recorded)"
    assert narrative_text("  ") == "(no narrative was recorded)"
    assert (
        demographics_line(sex="male", age_years=None, site="") == "DEMOGRAPHICS: unknown age male."
    )


def test_the_hash_covers_the_rule_the_texts_and_the_statements():
    a = Verbaliser(POSITIVES_ONLY, QUESTIONS, TEXTS)
    assert a.hash == Verbaliser(POSITIVES_ONLY, QUESTIONS, dict(TEXTS)).hash
    assert a.hash != Verbaliser(FULL, QUESTIONS, TEXTS).hash
    changed = {**TEXTS, "a2_02": "Did [name] have a high fever?"}
    assert a.hash != Verbaliser(POSITIVES_ONLY, QUESTIONS, changed).hash
    assert a.hash != Verbaliser(POSITIVES_ONLY, QUESTIONS[:-1], TEXTS).hash
    assert a.as_dict() == {"rule": "V1", "hash": a.hash, "questions": len(QUESTIONS)}


def test_a_question_without_text_or_statement_is_refused_and_so_is_an_unknown_rule():
    with pytest.raises(VerbaliseError, match="no text"):
        Verbaliser(POSITIVES_ONLY, (*QUESTIONS, "a9_99"), TEXTS)
    with pytest.raises(VerbaliseError, match="unknown verbalisation rule"):
        Verbaliser("V2", QUESTIONS, TEXTS)
    with pytest.raises(VerbaliseError, match="answers for"):
        Verbaliser(FULL, QUESTIONS, TEXTS).questionnaire(("yes",))


def test_every_derived_symptom_has_two_statements_and_the_dropped_ones_are_demographics():
    assert len(DERIVED) == 58
    for column, (yes, no) in DERIVED.items():
        assert yes and (no is None or no), column
    assert DROPPED == {"g1_05", "g1_05_s1", "g1_07a"}


def test_the_codebook_reader_and_the_fabricated_sample(tmp_path):
    path = tmp_path / "codebook.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["variable", "question", "module"])
        for name, text in TEXTS.items():
            writer.writerow([name, text, "adult"])
    texts = read_question_texts(path)
    assert texts["a2_02"] == "Did [name] have a fever?"
    with pytest.raises(VerbaliseError, match="cannot read"):
        read_question_texts(tmp_path / "missing.csv")

    v = Verbaliser(FULL, QUESTIONS, texts)
    text = sample_prompt(v)
    assert text.startswith("DEMOGRAPHICS: 58-year-old female, site Example.")
    assert SAMPLE_RECORD["narrative"] in text
    assert "Did the deceased have a fever: yes" in text
    # The sample names nobody and no real site.
    assert SAMPLE_RECORD["site"] not in ("AP", "UP", "Dar", "Mexico", "Bohol", "Pemba")
