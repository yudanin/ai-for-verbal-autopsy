"""The model names and descriptions the P6.1 packages' cards carry."""

from __future__ import annotations

from va.export_fusion import CLAUDE_ID, P3_ID, P41_ID, VARIANTS, model_subtitle, model_title


def test_the_title_names_the_combiner_and_the_parts():
    assert model_title("soft_vote", VARIANTS["P6.1.6"]) == (
        "Average of questionnaire XGBoost and narrative e5"
    )
    assert model_title("logistic", VARIANTS["P6.1.2"]) == (
        "Logistic regression combining questionnaire XGBoost and Claude Opus 5.5"
    )
    assert model_title("logistic", VARIANTS["P6.1.3"]) == (
        "Logistic regression combining questionnaire XGBoost, narrative e5 and Claude Opus 5.5"
    )


def test_the_description_says_what_the_model_needs():
    assert "your Anthropic key" in model_subtitle((P3_ID, CLAUDE_ID))
    assert "1.3 GB" not in model_subtitle((P3_ID, CLAUDE_ID))
    offline = model_subtitle((P3_ID, P41_ID))
    assert "free" in offline and "1.3 GB" in offline and "Claude" not in offline
