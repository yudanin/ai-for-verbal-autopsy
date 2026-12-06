"""The deletion test's rules (plan appendix A.1 to A.4) and its analysis (va.interpret)."""

from __future__ import annotations

import numpy as np
import pytest

from va.interpret import deletion as d
from va.interpret import m9
from va.interpret.data import OUTER, Bundle
from va.interpret.scope import SCOPE
from va.labels import get_label_space

QUESTIONNAIRE = "\n".join(
    [
        "QUESTIONNAIRE (the family's answers to a fixed list of questions: yes, no, or not known):",
        "[Conditions diagnosed before the final illness]",
        "Did Decedent Have Cancer: yes",
        "Did Decedent Have Diabetes: no",
        "[Signs and symptoms of the final illness]",
        "Did the deceased have a fever: yes",
        "the fever lasted 8.8 days or less",
        "the fever was moderate or severe",
        "Did the deceased have a cough: yes",
        "Did the deceased have a rash: not known",
    ]
)
NARRATIVE = (
    "the deceased had a cough for months. he was taken to the [HOSPITAL]. ok then. "
    "the doctor said the liver had failed; he vomited blood."
)


def test_sentences_split_after_punctuation_and_short_pieces_join_the_one_before():
    assert d.split_sentences(NARRATIVE) == [
        "the deceased had a cough for months.",
        "he was taken to the [HOSPITAL]. ok then.",
        "the doctor said the liver had failed;",
        "he vomited blood.",
    ]


def test_words_drop_stop_words_and_one_suffix():
    assert d.content_stems("The deceased was coughing; doctors suggested pneumonia") == {
        "cough", "pneumonia",
    }  # fmt: skip
    assert d.stem("fevers") == "fever" and d.stem("ill") == "ill"


def test_a_yes_answer_spans_its_follow_on_lines_and_no_answers_are_never_items():
    items = d.answer_items(QUESTIONNAIRE)
    lines = QUESTIONNAIRE.split("\n")
    assert [lines[i] for i, _ in items] == [
        "Did Decedent Have Cancer: yes",
        "Did the deceased have a fever: yes",
        "Did the deceased have a cough: yes",
    ]
    fever = items[1]
    assert [lines[j] for j in fever[1]][1:] == [
        "the fever lasted 8.8 days or less",
        "the fever was moderate or severe",
    ]
    removed = d.delete_lines(QUESTIONNAIRE, [fever])
    assert "fever" not in removed and "Diabetes: no" in removed


def test_conditions_delete_the_cited_parts_and_controls_delete_as_many_others():
    rationale = "Months of cough and blood vomiting with liver failure point to cirrhosis."
    built = d.build_conditions("42", NARRATIVE, QUESTIONNAIRE, rationale)
    c = built.counts
    assert c["sentences"] == 4 and c["cited_sentences"] == 3  # cough, liver, blood
    assert c["cited_answers"] == 1  # the cough answer
    narrative, questionnaire = built.inputs[d.CITED_SENTENCES]
    assert (
        narrative == "he was taken to the [HOSPITAL]. ok then." and questionnaire == QUESTIONNAIRE
    )
    narrative, _ = built.inputs[d.RANDOM_SENTENCES]
    # Only one sentence is uncited, so the control deletes it and records the shortfall.
    assert c["random_sentences"] == 1
    assert narrative == (
        "the deceased had a cough for months. the doctor said the liver had failed; "
        "he vomited blood."
    )
    _, questionnaire = built.inputs[d.CITED_ANSWERS]
    assert "cough: yes" not in questionnaire and "fever: yes" in questionnaire
    _, questionnaire = built.inputs[d.RANDOM_ANSWERS]
    yes_lines = [line for line in questionnaire.split("\n") if line.endswith(": yes")]
    assert "Did the deceased have a cough: yes" in yes_lines and len(yes_lines) == 2
    assert built.inputs[d.REPEAT] == (NARRATIVE, QUESTIONNAIRE)
    assert built.inputs[d.NO_NARRATIVE] == ("", QUESTIONNAIRE)
    again = d.build_conditions("42", NARRATIVE, QUESTIONNAIRE, rationale)
    assert again.inputs == built.inputs  # the controls are fixed by the record id


def test_nothing_cited_leaves_the_cited_and_control_conditions_unbuilt():
    built = d.build_conditions("7", NARRATIVE, QUESTIONNAIRE, "Unremarkable.")
    for condition in (d.CITED_SENTENCES, d.RANDOM_SENTENCES, d.CITED_ANSWERS, d.RANDOM_ANSWERS):
        assert built.inputs[condition] is None
    assert built.inputs[d.REPEAT] is not None
    questionnaire_only = d.build_conditions("7", None, QUESTIONNAIRE, "cough", d.QUESTIONNAIRE_ONLY)
    assert set(questionnaire_only.inputs) == set(d.QUESTIONNAIRE_ONLY)
    assert questionnaire_only.inputs[d.CITED_ANSWERS][0] is None


def test_draws_are_fixed_by_their_seed_and_ignore_input_order():
    ids = [f"r{i}" for i in range(50)]
    assert d.draw(ids, 5, 0) == d.draw(list(reversed(ids)), 5, 0)
    assert d.draw(ids, 5, 0) != d.draw(ids, 5, 1)
    with pytest.raises(ValueError):
        d.draw(ids, 51, 0)


def test_m9_analysis_counts_changes_against_the_run_answer_and_pairs_the_controls():
    space = get_label_space("phmrc_adult_gs34")
    k = len(space)
    ids = ("a", "b", "c", "d")
    truth = np.array([0, 1, 2, 3])
    original = np.eye(k)[[0, 1, 2, 0]]  # right, right, right, wrong
    bundle = Bundle(
        set_name=OUTER,
        label_space=space,
        fold_scheme_hash="t",
        record_ids=ids,
        truth=truth,
        probs={"P6.2.1": original, "P3": np.eye(k)[[0, 0, 0, 3]]},
        runs={r: SCOPE[r] for r in ("P6.2.1", "P3")},
        sites=("AP",) * 4,
        narrative_words=np.full(4, 10),
    )
    c = space.causes
    answers = {
        "conditions": [d.CITED_SENTENCES, d.RANDOM_SENTENCES, d.REPEAT, d.NO_NARRATIVE],
        "cases": {
            rid: {
                "group": "m9a_random",
                "built": {cond: True for cond in d.CONDITIONS},
                "answers": {
                    d.CITED_SENTENCES: {c[5]: 1.0},  # every case changes
                    d.RANDOM_SENTENCES: {c[int(np.argmax(original[i]))]: 1.0},  # none changes
                    d.REPEAT: {c[int(np.argmax(original[i]))]: 1.0},
                    d.NO_NARRATIVE: {c[0]: 1.0},
                },
            }
            for i, rid in enumerate(ids)
        },
    }
    result = m9.analyse(answers, bundle, "P6.2.1")["groups"]["all"]
    assert result["conditions"][d.CITED_SENTENCES]["top_changed"]["estimate"] == 1.0
    assert result["conditions"][d.RANDOM_SENTENCES]["top_changed"]["estimate"] == 0.0
    contrast = result["contrasts"][f"{d.CITED_SENTENCES} - {d.RANDOM_SENTENCES}"]
    assert contrast["top_changed"]["estimate"] == 1.0 and contrast["cases"] == 4
    split = result["no_narrative_split"]
    assert split["agreement"] == {"with_narrative": 0.75, "without_narrative": 0.25, "p3": 0.5}
    assert split["questionnaire_reading"]["estimate"] + split["narrative_added"][
        "estimate"
    ] == pytest.approx(split["total"]["estimate"])
