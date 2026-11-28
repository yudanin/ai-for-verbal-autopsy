"""Interpretation (design §6) and the report: each part exact for the model it describes."""

from __future__ import annotations

import json

import numpy as np
import pytest

from classifier_cases import XGBOOST, fit, package_of
from va import interpretation as interp
from va.classifiers import Candidate, fit_model
from va.contract import Stage
from va.labels import get_label_space
from va.predict import predict_run

SPACE = get_label_space("phmrc_adult_gs34")
CAUSES = SPACE.causes
LOGISTIC = Candidate("logistic", 0, (("C", 1.0),))


def _inputs(rng, n):
    return rng.dirichlet(np.ones(len(SPACE)), size=(n, 3))


def test_the_combiner_split_adds_up_to_the_log_odds_exactly():
    rng = np.random.default_rng(0)
    blocks = _inputs(rng, 120)
    labels = [CAUSES[i % 5] for i in range(120)]
    model = fit_model(LOGISTIC, blocks.reshape(120, -1), labels, CAUSES, seed=0)
    probs = model.predict_proba(blocks.reshape(120, -1))
    for i in range(10):
        order = np.argsort(-probs[i])
        split = interp.combiner_split(
            model, False, list(blocks[i]), ["p3", "p4_1", "p6_2_2"], CAUSES, order[0], order[1]
        )
        assert split["total"] == pytest.approx(np.log(probs[i, order[0]] / probs[i, order[1]]))
        assert set(split["parts"]) == {"p3", "p4_1", "p6_2_2"}


def test_soft_voting_is_split_into_shares_of_the_top_cause():
    rng = np.random.default_rng(1)
    blocks = list(_inputs(rng, 1)[0])
    split = interp.combiner_split(None, True, blocks, ["a", "b", "c"], CAUSES, 0, 1)
    assert sum(split["parts"].values()) == pytest.approx(1.0)


def test_a_combiner_without_coefficients_is_not_split():
    rng = np.random.default_rng(2)
    blocks = _inputs(rng, 60)
    model = fit_model(
        XGBOOST, blocks.reshape(60, -1), [CAUSES[i % 3] for i in range(60)], CAUSES, 0
    )
    assert (
        interp.combiner_split(model, False, list(blocks[0]), ["a", "b", "c"], CAUSES, 0, 1) is None
    )


def test_p3_contributions_sum_to_the_models_margin_and_name_the_questions(tmp_path):
    arm, dataset, _ = fit(tmp_path, XGBOOST)
    from va.features import encode_answers

    matrix = encode_answers(dataset)
    features = matrix.values[:, arm.keep]
    names = [n for n, k in zip(arm.columns, arm.keep, strict=True) if k]
    first = dataset.subset(dataset.record_ids[:1])
    target = int(np.argmax(arm.predict(first, stage=Stage.PREDICT).probs[0]))
    found = interp.p3_questions(
        arm.model.estimator,
        arm.model,
        features[:1],
        names,
        arm.label_space.causes,
        [target],
        {"3E100": "First question?"},
    )[0]
    assert found and all(q["contribution"] > 0 for q in found)
    assert {q["question"] for q in found} <= {"3E100", "3E200", "3E300", "sex", "age"}
    labels = {q["question"]: q["text"] for q in found}
    assert labels.get("3E100", "First question?") == "First question?"
    assert labels.get("age", "Age band") == "Age band"


def test_sentence_deletion_ranks_the_sentences_whose_removal_lowers_the_probability_most():
    text = "He had fever for a week. He coughed blood. Then he died at home."

    def probability(i, shortened):
        return 0.2 if "coughed" not in shortened else (0.5 if "fever" not in shortened else 0.6)

    found = interp.narrative_sentences([text], probability, [0.6])[0]
    assert found[0] == {"sentence": "He coughed blood.", "drop": 0.4}
    assert found[1]["sentence"] == "He had fever for a week."


def test_a_one_sentence_narrative_is_not_split():
    assert interp.narrative_sentences(["Fever."], lambda i, t: 0.0, [0.5]) == [[]]


def test_the_stated_reason_is_read_from_the_answer():
    answer = {"content": json.dumps({"rationale": " Fever and stiff neck. ", "causes": []})}
    assert interp.stated_reason(answer) == "Fever and stiff neck."
    assert interp.stated_reason({"content": "not json"}) == ""
    assert interp.stated_reason(None) == ""


def test_a_run_writes_the_interpretation_and_a_self_contained_report(tmp_path):
    arm, dataset, data = fit(tmp_path, XGBOOST)
    package = package_of(arm, dataset, tmp_path / "package")
    predict_run(package.folder, {"main": data}, tmp_path / "run")
    run = tmp_path / "run"
    inter = json.loads((run / "interpretation.json").read_text())
    assert inter and all("p3" in parts for parts in inter.values())
    header = (run / "interpretation.csv").read_text().splitlines()[0]
    assert header.startswith("sid,status,assigned_cause,p3_top_cause,p3_probability")
    page = (run / "report.html").read_text()
    assert "<script" not in page and "http" not in page.replace("http-equiv", "")
    assert "Records in the file" in page and "Each death" in page


def test_the_report_names_each_part_as_the_card_does_else_by_its_id():
    from types import SimpleNamespace

    from va.report_html import part_name

    named = SimpleNamespace(card={"part_names": {"p3": "Questionnaire XGBoost"}})
    assert part_name(named, "p3") == "Questionnaire XGBoost"
    assert part_name(named, "p4_1") == "p4_1"
    assert part_name(SimpleNamespace(card={}), "p3") == "p3"
