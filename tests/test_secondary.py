"""H2–H4, the secondary family (va.metrics.secondary, docs/decisions.md h2-h4-tests)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from va.contract import PredictionSet, Provenance, Stage
from va.labels import get_label_space
from va.metrics.calibration import reliability_curve
from va.metrics.csmf import MetricError
from va.metrics.inference import holm
from va.metrics.secondary import (
    GROUPING,
    H2_GROUP,
    H3_GROUP,
    SECONDARY_FAMILY,
    SECONDARY_ONE_SIDED_ALPHA,
    SecondaryOutcome,
    describe_pair,
    ece,
    group_scores,
    secondary_decision,
)
from va.policy import ANSWER_ALWAYS

SPACE = get_label_space("phmrc_adult_gs34")
NCD = [c for c in SPACE.causes if GROUPING.cause_group[c] == H2_GROUP]
INJURY = [c for c in SPACE.causes if GROUPING.cause_group[c] == H3_GROUP]
OTHER = [c for c in SPACE.causes if c not in NCD and c not in INJURY]


def _truth(n_per_group=200):
    causes = (
        [NCD[i % len(NCD)] for i in range(n_per_group)]
        + [INJURY[i % len(INJURY)] for i in range(n_per_group)]
        + [OTHER[i % len(OTHER)] for i in range(n_per_group)]
    )
    return {f"r{i:04d}": c for i, c in enumerate(causes)}


def _arm(truth, model_id, *, right, confidence, seed):
    """A pooled outer-fold set that names the reference cause on a share ``right`` of the
    records in each group, with top probability ``confidence``."""
    rng = np.random.default_rng(seed)
    ids = tuple(truth)
    probs = np.full((len(ids), len(SPACE)), 0.0)
    for i, r in enumerate(ids):
        ref = SPACE.index(truth[r])
        hit = rng.random() < right[GROUPING.cause_group[truth[r]]]
        top = ref if hit else (ref + 1 + rng.integers(0, len(SPACE) - 1)) % len(SPACE)
        probs[i] = (1.0 - confidence) / (len(SPACE) - 1)
        probs[i, top] = confidence
    raw = PredictionSet(
        record_ids=ids,
        probs=probs,
        provenance=Provenance(
            model_id=model_id,
            model_version="1",
            label_space_id=SPACE.id,
            label_space_hash=SPACE.hash,
            stage=Stage.OUTER,
            fold_id="pooled",
            fold_scheme_hash="scheme-1",
        ),
    )
    return ANSWER_ALWAYS.apply(raw)


def _rates(ncd, injury, other=0.5):
    groups = set(GROUPING.cause_group.values())
    return {g: ncd if g == H2_GROUP else injury if g == H3_GROUP else other for g in groups}


def test_the_fast_ece_is_the_reliability_curves():
    rng = np.random.default_rng(0)
    confidence = rng.random(2000)
    confidence[:5] = [0.0, 0.1, 0.5, 1.0, 0.95]
    correct = rng.random(2000) < confidence
    assert ece(confidence, correct) == pytest.approx(reliability_curve(confidence, correct).ece)


def test_a_better_narrative_model_is_supported_on_all_three():
    truth = _truth()
    # Right 60% of the time and saying 0.6: calibrated. The comparator and the control are right
    # 40% of the time and say 0.9: overconfident.
    tested = _arm(truth, "P6.1.4", right=_rates(0.6, 0.6), confidence=0.6, seed=1)
    comparator = _arm(truth, "P3", right=_rates(0.4, 0.4), confidence=0.9, seed=2)
    control = _arm(truth, "P6.1.0", right=_rates(0.4, 0.4), confidence=0.9, seed=3)
    results = secondary_decision(tested, comparator, control, truth, SPACE)
    assert list(results) == list(SECONDARY_FAMILY)
    assert all(r.outcome is SecondaryOutcome.SUPPORTED for r in results.values())
    assert results["H2"].n == 200 and results["H3"].n == 200 and results["H4"].n == 600
    assert results["H2"].clears_reference and results["H4"].clears_reference
    # Holm at one-sided 0.025 across exactly the three p-values.
    corrected = {
        r.name: r
        for r in holm({n: r.p_value for n, r in results.items()}, alpha=SECONDARY_ONE_SIDED_ALPHA)
    }
    assert all(results[n].adjusted == corrected[n].adjusted for n in SECONDARY_FAMILY)
    # The guards are reported for every arm.
    assert set(results["H2"].guards) == {"tested", "comparator", "control"}
    assert {"ece", "mce", "brier"} <= set(results["H4"].guards["tested"])


def test_worse_is_contradicted_and_equal_is_inconclusive():
    truth = _truth()
    comparator = _arm(truth, "P3", right=_rates(0.6, 0.5), confidence=0.6, seed=2)
    control = _arm(truth, "P6.1.0", right=_rates(0.5, 0.5), confidence=0.5, seed=3)
    # Worse on NCDs, and the comparator's own predictions on every other record.
    worse = _arm(truth, "P6.1.4", right=_rates(0.3, 0.5), confidence=0.6, seed=4)
    ncd_rows = np.array([GROUPING.cause_group[truth[r]] == H2_GROUP for r in truth])
    probs = np.where(ncd_rows[:, None], worse.probs, comparator.probs)
    tested = replace(worse, probs=probs)
    results = secondary_decision(tested, comparator, control, truth, SPACE)
    assert results["H3"].interval.estimate == 0.0
    assert results["H2"].outcome is SecondaryOutcome.CONTRADICTED
    assert results["H3"].outcome is SecondaryOutcome.INCONCLUSIVE
    assert not results["H2"].clears_reference


def test_record_order_cannot_move_a_result():
    truth = _truth()
    tested = _arm(truth, "P6.1.4", right=_rates(0.55, 0.5), confidence=0.6, seed=1)
    comparator = _arm(truth, "P3", right=_rates(0.5, 0.5), confidence=0.8, seed=2)
    control = _arm(truth, "P6.1.0", right=_rates(0.5, 0.5), confidence=0.7, seed=3)
    order = np.random.default_rng(9).permutation(len(tested))
    shuffled = replace(
        tested,
        record_ids=tuple(tested.record_ids[i] for i in order),
        probs=tested.probs[order],
        abstain=tested.abstain[order],
    )
    a = secondary_decision(tested, comparator, control, truth, SPACE)
    b = secondary_decision(shuffled, comparator, control, truth, SPACE)
    assert a == b


def test_sets_the_decision_does_not_read_are_refused():
    truth = _truth()
    tested = _arm(truth, "P6.1.4", right=_rates(0.6, 0.6), confidence=0.6, seed=1)
    comparator = _arm(truth, "P3", right=_rates(0.4, 0.4), confidence=0.9, seed=2)
    oof = replace(tested, provenance=replace(tested.provenance, stage=Stage.OOF, fold_id="outer-0"))
    with pytest.raises(MetricError, match="outer"):
        secondary_decision(oof, comparator, comparator, truth, SPACE)


def test_group_scores_count_exact_causes_and_the_assignment_ratio():
    a, b = NCD[0], NCD[1]
    inj, other = INJURY[0], OTHER[0]
    reference = np.array([a, a, b, inj, other, other], dtype=object)
    assigned = np.array([a, b, b, a, other, a], dtype=object)
    scores = group_scores(assigned, reference, H2_GROUP)
    # Reference NCD: records 0-2, two exact (0 and 2). Assigned NCD: 0, 1, 2, 3, 5; exact 0, 2.
    assert scores["sensitivity"] == pytest.approx(2 / 3)
    assert scores["precision"] == pytest.approx(2 / 5)
    assert scores["f1"] == pytest.approx(2 * (2 / 5) * (2 / 3) / (2 / 5 + 2 / 3))
    assert scores["assignment_ratio"] == pytest.approx((5 / 6) / (3 / 6))


def test_a_descriptive_pair_gives_intervals_and_no_verdict():
    truth = _truth()
    a = _arm(truth, "P6.3", right=_rates(0.6, 0.6), confidence=0.6, seed=1)
    b = _arm(truth, "P3.3", right=_rates(0.4, 0.4), confidence=0.9, seed=2)
    out = describe_pair(a, b, truth, SPACE)
    assert set(out) == set(SECONDARY_FAMILY)
    assert all(set(v) == {"n", "estimate", "low", "high", "level", "guards"} for v in out.values())
    assert set(out["H2"]["guards"]) == {"a", "b"} and "brier" in out["H4"]["guards"]["a"]
    assert out["H2"]["estimate"] > 0 and out["H4"]["estimate"] > 0
