"""The model names and descriptions the P6.1 packages' cards carry."""

from __future__ import annotations

from va.cv import HOLDOUT_MODEL_FIT
from va.export_fusion import (
    VARIANTS,
    combination_text,
    fold_choices,
    model_short_title,
    model_subtitle,
    model_title,
)


def test_the_method_names_the_combiner_and_the_parts():
    assert model_title("soft_vote", VARIANTS["P6.1.6"]) == (
        "Average of questionnaire XGBoost and narrative e5"
    )
    assert model_title("logistic", VARIANTS["P6.1.2"]) == (
        "Logistic regression combining questionnaire XGBoost and Claude Opus 5.5"
    )
    assert model_title("logistic", VARIANTS["P6.1.3"]) == (
        "Logistic regression combining questionnaire XGBoost, narrative e5 and Claude Opus 5.5"
    )


def test_the_title_says_how_many_models_and_whether_online():
    assert model_short_title(VARIANTS["P6.1.2"]) == "Two-model fusion, online"
    assert model_short_title(VARIANTS["P6.1.3"]) == "Three-model fusion, online"
    assert model_short_title(VARIANTS["P6.1.6"]) == "Two-model fusion, offline"


def test_the_description_names_each_method_and_what_the_model_needs():
    assert model_subtitle("soft_vote", VARIANTS["P6.1.6"]) == (
        "XGBoost on the coded questionnaire answers, and logistic regression on e5-large-v2 "
        "embeddings of the narrative. The tool averages the two models' cause probabilities. "
        "Runs on this computer, so no records leave it and there is no cost. "
        "The first run downloads the e5 model (1.3 GB) once."
    )
    online = model_subtitle("logistic", VARIANTS["P6.1.2"])
    assert online.startswith("Logistic regression combines two models: XGBoost on the coded")
    assert "your Anthropic key" in online and "1.3 GB" not in online
    three = model_subtitle("logistic", VARIANTS["P6.1.3"])
    assert three.startswith("Logistic regression combines three models: ")
    assert "e5-large-v2" in three and "Claude Opus 5.5" in three and "1.3 GB" in three
    assert "—" not in online + three


def test_the_combination_and_the_fold_choices():
    assert combination_text("soft_vote", 2) == (
        "The average of the two models' cause probabilities (soft vote)."
    )
    assert combination_text("logistic", 3) == (
        "Logistic regression on the three models' cause probabilities."
    )
    families = ["logistic", "soft_vote", "logistic", "soft_vote", "soft_vote"]
    log = {
        "fits": [{"fold_id": f"outer-{k}", "chosen": {"family": f}} for k, f in enumerate(families)]
        + [{"fold_id": HOLDOUT_MODEL_FIT, "chosen": {"family": "soft_vote"}}]
    }
    assert fold_choices(log) == {
        "final": "soft_vote",
        "outer_folds": 5,
        "same_as_final": 3,
        "others": {"logistic": 2},
    }
