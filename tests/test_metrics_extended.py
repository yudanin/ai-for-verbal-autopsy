"""The comparison measures (va.metrics.classification) and the cause groupings (va.cause_groups)."""

from __future__ import annotations

import numpy as np
import pytest

from va.cause_groups import CHU_LEVEL_3, WHO_2022, groupings_for, regroup, regroup_truth
from va.contract import PredictionSet, Provenance, Stage
from va.labels import get_label_space
from va.metrics import evaluate
from va.metrics.classification import classification_scores, pccc, top_k_agreement
from va.metrics.csmf import CHANCE_CSMF_ACCURACY, MetricError, chance_csmf_accuracy

PHMRC = get_label_space("phmrc_adult_gs34")


def test_top_k_counts_ties_at_their_expected_value_and_zeros_as_misses():
    probs = np.array(
        [
            [0.5, 0.3, 0.2, 0.0],  # truth 1: second, inside the top 2
            [0.5, 0.3, 0.2, 0.0],  # truth 3: probability 0, never a hit
            [0.25, 0.25, 0.25, 0.25],  # truth 2: four-way tie, a top 2 holds it half the time
        ]
    )
    truth = np.array([1, 3, 2])
    assert top_k_agreement(probs, truth, 2) == pytest.approx((1 + 0 + 0.5) / 3)
    assert top_k_agreement(probs, truth, 4) == pytest.approx(2 / 3)
    with pytest.raises(MetricError):
        top_k_agreement(probs, truth, 5)


def test_pccc_is_agreement_corrected_for_chance():
    assert pccc(1.0, 34) == 1.0
    assert pccc(1 / 34, 34) == pytest.approx(0.0)
    assert pccc(0.5, 10, k=5) == pytest.approx(0.0)


def test_classification_scores_match_hand_counts_and_treat_abstention_as_no_cause():
    reference = ["a", "a", "b", "b"]
    predicted = ["a", "b", "b", "b"]
    scores = classification_scores(predicted, reference)
    # Precision a 1, b 2/3; recall a 1/2, b 1; equal supports, so weighted = macro.
    assert scores.precision_macro == pytest.approx((1 + 2 / 3) / 2)
    assert scores.recall_macro == pytest.approx(0.75)
    assert scores.precision_weighted == pytest.approx(scores.precision_macro)
    assert scores.f1_micro == pytest.approx(0.75)  # equals agreement with no abstention
    # Kappa: observed 0.75, expected 0.5 x 0.25 + 0.5 x 0.75 = 0.5.
    assert scores.kappa == pytest.approx(0.5)
    abstained = classification_scores(predicted, reference, abstain=[False, False, False, True])
    assert abstained.recall_macro == pytest.approx((0.5 + 0.5) / 2)


def test_the_chance_level_reproduces_0_632s_definition_and_rises_for_short_lists():
    assert chance_csmf_accuracy(34) == pytest.approx(0.6374, abs=0.002)
    assert chance_csmf_accuracy(5) > chance_csmf_accuracy(11) > chance_csmf_accuracy(34)
    assert chance_csmf_accuracy(64) > 1 - np.exp(-1)
    assert CHANCE_CSMF_ACCURACY == 0.632


def test_both_groupings_cover_every_phmrc_cause_once():
    assert groupings_for(PHMRC) == (WHO_2022, CHU_LEVEL_3)
    assert len(WHO_2022.groups) == 11 and len(CHU_LEVEL_3.groups) == 5
    assert WHO_2022.cause_group["Pneumonia"].startswith("VAs-01")
    assert WHO_2022.cause_group["Acute Myocardial Infarction"].startswith("VAs-04")
    assert (
        CHU_LEVEL_3.cause_group["TB"] == CHU_LEVEL_3.cause_group["AIDS"] == "HIV and pulmonary TB"
    )
    assert groupings_for(get_label_space("rakai_study34")) == ()


def _predictions(probs, records):
    provenance = Provenance(
        model_id="PX",
        model_version="0",
        label_space_id=PHMRC.id,
        label_space_hash=PHMRC.hash,
        stage=Stage.OUTER,
        fold_id="outer-0",
    )
    return PredictionSet(tuple(records), probs, provenance)


def test_regrouping_sums_probabilities_and_scores_at_the_level():
    rng = np.random.default_rng(0)
    n = 60
    probs = rng.dirichlet(np.ones(len(PHMRC)), size=n)
    records = [str(i) for i in range(n)]
    truth = {r: PHMRC.causes[i % len(PHMRC)] for i, r in enumerate(records)}
    grouped, space = regroup(_predictions(probs, records), PHMRC, CHU_LEVEL_3)
    assert grouped.probs.shape == (n, 5) and np.allclose(grouped.probs.sum(axis=1), 1.0)
    aids, tb = PHMRC.index("AIDS"), PHMRC.index("TB")
    group = space.index("HIV and pulmonary TB")
    assert np.allclose(grouped.probs[:, group], probs[:, aids] + probs[:, tb])
    chance = chance_csmf_accuracy(5)
    report = evaluate(grouped, regroup_truth(truth, CHU_LEVEL_3), space, csmf_chance=chance)
    assert report.top5 is None and report.csmf_chance == chance
    assert report.cccsmf == pytest.approx((report.csmf_accuracy - chance) / (1 - chance))
    full = evaluate(_predictions(probs, records), truth, PHMRC)
    assert full.top5 is not None and full.classification is not None
