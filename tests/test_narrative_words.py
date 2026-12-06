"""R3's counter: the rule that admitted the PHMRC training narratives (build_joined.py)."""

from __future__ import annotations

import pytest

from va.narrative_words import MIN_CONTENT_WORDS, content_word_count

pytest.importorskip("nltk")


def test_stopwords_interviewer_wording_and_care_remarks_do_not_count():
    assert content_word_count("The client thanked the interviewer for the visit") == 0
    assert content_word_count("The nurses and doctors at the hospital were good") == 0


def test_illness_words_count_once_each_after_stemming():
    assert content_word_count("He had fever, coughing and vomiting") == 3
    assert content_word_count("fevers fever") == 2


def test_redaction_tokens_and_excel_line_breaks_are_removed():
    assert content_word_count("[PERSON] [VILLAGE]_x000D_ cough") == 1


def test_words_shorter_than_three_letters_and_non_text_do_not_count():
    assert content_word_count("TB HIV ok") == 1  # "hiv"; "tb" is too short, "ok" a stopword
    assert content_word_count(None) == 0
    assert content_word_count(float("nan")) == 0


def test_the_minimum_is_the_training_rules():
    assert MIN_CONTENT_WORDS == 3
