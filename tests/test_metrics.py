"""The metric layer, and the null pipelines as its acceptance test.

The point of the null arms is that a broken metric layer flatters them. If chance-corrected
CSMF accuracy does not sit at ~0 for an arm that ignores its input, something here is wrong
and every later number in the study would inherit it.
"""

from __future__ import annotations

import numpy as np
import pytest

from va.contract import PredictionSet, Provenance, Stage
from va.labels import LabelSpace
from va.metrics import (
    ASSIGNMENT,
    CHANCE_CSMF_ACCURACY,
    Outcome,
    assigned_causes,
    bootstrap_p_above_margin,
    cccsmf,
    chance_corrected_concordance,
    csmf,
    csmf_accuracy,
    csmf_from_causes,
    discordance,
    evaluate,
    h1_decision,
    h5_decision,
    holm,
    individual_agreement,
    mcnemar_p,
    minimum_detectable_effect,
    minimum_effect_for_superiority,
    paired_bootstrap,
    paired_bootstrap_statistic,
    per_cause_sensitivity,
    reliability_curve,
    superiority_power,
    truth_vector,
)
from va.metrics.csmf import MetricError
from va.metrics.inference import _csmf_non_inferior, _h1_decision_scores
from va.pipelines.null import NullRandom, NullUniform
from va.policy import ThresholdPolicy

SPACE4 = LabelSpace(
    id="test4",
    version="1",
    causes=("Malaria", "Pneumonia", "Stroke", "TB"),
    verified=True,
    source="synthetic fixture",
)


def make_space(n_causes: int) -> LabelSpace:
    return LabelSpace(
        id=f"c{n_causes}",
        version="1",
        causes=tuple(f"cause_{i:02d}" for i in range(n_causes)),
        verified=True,
        source="synthetic fixture",
    )


def make_predictions(probs, space, *, stage=Stage.DEV, model_id="test", fold_id=None):
    probs = np.asarray(probs, dtype=np.float64)
    return PredictionSet(
        record_ids=tuple(f"r{i:03d}" for i in range(probs.shape[0])),
        probs=probs,
        provenance=Provenance(
            model_id=model_id,
            model_version="1.0.0",
            label_space_id=space.id,
            label_space_hash=space.hash,
            stage=stage,
            fold_id=fold_id,
        ),
    )


# -- the chance constant ----------------------------------------------------------


def test_chance_is_an_expectation_not_a_property_of_one_dataset():
    """0.632 is not the CSMF accuracy of a uniform prediction against *a* truth.

    This is the error the earlier wording of README/HARNESS contained. Against a truth
    concentrated on one cause a uniform prediction scores near 0; against a uniform truth
    it scores 1. Asserting 0.632 on a single dataset would fail or pass by luck.
    """
    space = make_space(34)
    uniform = np.full(len(space), 1 / len(space))

    concentrated = np.zeros(len(space))
    concentrated[0] = 1.0
    assert csmf_accuracy(uniform, concentrated) < 0.05

    assert csmf_accuracy(uniform, uniform) == pytest.approx(1.0)


def test_uniform_prediction_lands_on_the_chance_constant_over_random_truths():
    """The constant is the mean over random true CSMFs, converging from above in C."""
    rng = np.random.default_rng(0)
    space = make_space(64)
    uniform = np.full(len(space), 1 / len(space))
    truths = rng.dirichlet(np.ones(len(space)), 20_000)
    mean_acc = np.mean([csmf_accuracy(uniform, t) for t in truths])
    assert mean_acc == pytest.approx(CHANCE_CSMF_ACCURACY, abs=0.005)


def test_a_randomly_drawn_csmf_is_not_at_the_chance_constant():
    """Guards the distinction: random *prediction* sits near 0.50, not 0.632."""
    rng = np.random.default_rng(1)
    space = make_space(34)
    truths = rng.dirichlet(np.ones(len(space)), 5_000)
    preds = rng.dirichlet(np.ones(len(space)), 5_000)
    mean_acc = np.mean([csmf_accuracy(p, t) for p, t in zip(preds, truths, strict=True)])
    assert 0.48 < mean_acc < 0.53
    assert abs(mean_acc - CHANCE_CSMF_ACCURACY) > 0.1


# -- the acceptance test: the arms that must lose ---------------------------------


@pytest.mark.parametrize("arm", ["uniform", "random"])
def test_null_arms_sit_at_chance(arm):
    """CCCSMF ~ 0 and individual agreement ~ 1/C for an arm that ignores its input."""
    space = make_space(34)
    rng = np.random.default_rng(11)
    ids = [f"r{i:04d}" for i in range(400)]

    accuracies, agreements = [], []
    for _ in range(120):
        fractions = rng.dirichlet(np.ones(len(space)))
        drawn = rng.choice(len(space), size=len(ids), p=fractions)
        truth = {r: space.causes[c] for r, c in zip(ids, drawn, strict=True)}
        pipeline = NullUniform(space) if arm == "uniform" else NullRandom(space, seed=3)
        predictions = pipeline.fit(ids).predict(ids, stage=Stage.DEV)

        accuracies.append(
            csmf_accuracy(csmf(predictions), truth_vector(predictions.record_ids, truth, space))
        )
        predicted, reference = assigned_causes(predictions, space, truth)
        agreements.append(individual_agreement(predicted, reference).agreement)

    assert cccsmf(float(np.mean(accuracies))) == pytest.approx(0.0, abs=0.05)
    assert float(np.mean(agreements)) == pytest.approx(1 / len(space), abs=0.01)


def test_null_uniform_csmf_is_uniform_under_both_definitions():
    space = make_space(8)
    predictions = (
        NullUniform(space)
        .fit([f"r{i}" for i in range(40)])
        .predict([f"r{i}" for i in range(40)], stage=Stage.DEV)
    )
    assert csmf(predictions) == pytest.approx(np.full(len(space), 1 / len(space)))
    # Ties in argmax break to the lower index, so assignment-based collapses onto cause 0.
    assert csmf(predictions, method=ASSIGNMENT)[0] == pytest.approx(1.0)


# -- CSMF ------------------------------------------------------------------------


def test_csmf_definitions_differ_and_both_sum_to_one():
    probs = np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.6, 0.2, 0.1]])
    predictions = make_predictions(probs, SPACE4)
    by_probability = csmf(predictions)
    by_assignment = csmf(predictions, method=ASSIGNMENT)
    assert by_probability.sum() == pytest.approx(1.0)
    assert by_assignment.sum() == pytest.approx(1.0)
    assert not np.allclose(by_probability, by_assignment)
    assert by_assignment == pytest.approx([0.5, 0.5, 0.0, 0.0])


def test_csmf_rejects_an_unknown_method():
    predictions = make_predictions(np.full((2, 4), 0.25), SPACE4)
    with pytest.raises(MetricError, match="unknown CSMF method"):
        csmf(predictions, method="vibes")


def test_csmf_from_causes_rejects_causes_outside_the_label_space():
    with pytest.raises(MetricError, match="not in label space"):
        csmf_from_causes(["Malaria", "Ebola"], SPACE4)


def test_truth_vector_refuses_to_drop_unlabelled_records():
    predictions = make_predictions(np.full((2, 4), 0.25), SPACE4)
    with pytest.raises(MetricError, match="no reference cause"):
        truth_vector(predictions.record_ids, {"r000": "Malaria"}, SPACE4)


# -- resampled compositions: the figure that carries evidence -------------------------------


def _stratified_truth(space, per_cause):
    ids = tuple(f"r{i:03d}" for i in range(per_cause * len(space)))
    truth = {r: space.causes[i % len(space)] for i, r in enumerate(ids)}
    index = np.array([space.index(truth[r]) for r in ids])
    return ids, truth, index


def test_a_base_rate_prediction_saturates_the_natural_figure_and_not_the_resampled_one():
    """The 2026-09-27 finding on PHMRC: a prediction that ignores every record and emits the
    training cause frequencies scores 1.000 on a stratified fold's own composition. Averaged
    over random compositions it scores as the uninformative arm it is."""
    from va.metrics import CHANCE_CSMF_ACCURACY, csmf_accuracy_resampled, csmf_from_probs

    space = make_space(20)
    weights = np.arange(1, len(space) + 1, dtype=float)  # an unequal, fixed base rate
    ids, truth, index = _stratified_truth(space, per_cause=1)
    index = np.repeat(index, weights.astype(int))  # record counts follow the base rate
    prior = weights / weights.sum()
    probs = np.tile(prior, (len(index), 1))

    natural = csmf_accuracy(csmf_from_probs(probs), np.bincount(index) / len(index))
    resampled = csmf_accuracy_resampled(probs, index, len(space))
    assert natural == pytest.approx(1.0)
    assert resampled < CHANCE_CSMF_ACCURACY + 0.05


def test_a_perfect_prediction_scores_one_on_both_compositions():
    from va.metrics import csmf_accuracy_resampled, csmf_from_probs

    ids, truth, index = _stratified_truth(SPACE4, per_cause=5)
    probs = np.eye(len(SPACE4))[index]
    assert csmf_accuracy(csmf_from_probs(probs), np.bincount(index) / len(index)) == 1.0
    assert csmf_accuracy_resampled(probs, index, len(SPACE4)) == pytest.approx(1.0)


def test_resampled_accuracy_equals_murray_done_by_brute_force():
    """The matrix form is exactly Murray's procedure in expectation: for each composition, the
    reweighted records' predicted CSMF scored against that composition, averaged over draws."""
    from va.metrics import compositions, csmf_accuracy_resampled

    rng = np.random.default_rng(3)
    ids, truth, index = _stratified_truth(SPACE4, per_cause=6)
    probs = rng.dirichlet(np.ones(len(SPACE4)), len(index))
    drawn = compositions(np.arange(len(SPACE4)), len(SPACE4), n=50, seed=7)
    by_hand = []
    for w in drawn:
        weights = w[index] / np.bincount(index, minlength=len(SPACE4))[index]
        predicted = (weights[:, None] * probs).sum(axis=0)
        by_hand.append(csmf_accuracy(predicted / predicted.sum(), w))
    fast = csmf_accuracy_resampled(probs, index, len(SPACE4), n_compositions=50, seed=7)
    assert fast == pytest.approx(float(np.mean(by_hand)))


def test_resampled_accuracy_is_fixed_by_its_seed_and_draws_only_present_causes():
    from va.metrics import compositions, csmf_accuracy_resampled

    ids, truth, index = _stratified_truth(SPACE4, per_cause=3)
    probs = np.random.default_rng(0).dirichlet(np.ones(len(SPACE4)), len(index))
    assert csmf_accuracy_resampled(probs, index, 4) == csmf_accuracy_resampled(probs, index, 4)
    assert csmf_accuracy_resampled(probs, index, 4, seed=1) != csmf_accuracy_resampled(
        probs, index, 4
    )
    drawn = compositions(np.array([0, 2]), 4, n=10, seed=0)
    assert drawn.shape == (10, 4)
    assert np.all(drawn[:, [1, 3]] == 0)
    assert drawn.sum(axis=1) == pytest.approx(np.ones(10))
    with pytest.raises(MetricError, match="no cause is present"):
        compositions(np.array([], dtype=int), 4)


def test_resampled_accuracy_supports_the_assignment_form():
    from va.metrics import ASSIGNMENT, csmf_accuracy_resampled

    ids, truth, index = _stratified_truth(SPACE4, per_cause=5)
    probs = np.eye(len(SPACE4))[index] * 0.6 + 0.1
    assert csmf_accuracy_resampled(probs, index, 4, method=ASSIGNMENT) == pytest.approx(1.0)
    assert csmf_accuracy_resampled(probs, index, 4) < 1.0
    with pytest.raises(MetricError, match="unknown CSMF method"):
        csmf_accuracy_resampled(probs, index, 4, method="votes")


def test_cccsmf_is_negative_below_chance():
    assert cccsmf(CHANCE_CSMF_ACCURACY) == pytest.approx(0.0)
    assert cccsmf(1.0) == pytest.approx(1.0)
    assert cccsmf(0.4) < 0


# -- agreement -------------------------------------------------------------------


def test_abstention_counts_as_disagreement_and_coverage_is_reported():
    predicted = ["Malaria", "Malaria", "TB", "TB"]
    reference = ["Malaria", "Malaria", "TB", "Stroke"]
    result = individual_agreement(predicted, reference, abstain=[False, True, False, False])

    assert result.agreement == pytest.approx(0.5)  # the abstained hit does not count
    assert result.conditional_agreement == pytest.approx(2 / 3)
    assert result.coverage == pytest.approx(0.75)
    assert (result.n, result.n_answered, result.n_agreed) == (4, 3, 2)


def test_abstaining_everywhere_cannot_score():
    result = individual_agreement(["Malaria"], ["Malaria"], abstain=[True])
    assert result.agreement == 0.0
    assert result.conditional_agreement is None
    assert result.coverage == 0.0


def test_per_cause_rates_withhold_thin_denominators():
    reference = ["Malaria"] * 12 + ["TB"] * 3
    predicted = ["Malaria"] * 12 + ["TB"] * 3
    rates = {r.cause: r for r in per_cause_sensitivity(predicted, reference, SPACE4)}

    assert rates["Malaria"].value == pytest.approx(1.0)
    assert rates["Malaria"].support == 12
    assert rates["TB"].value is None  # perfect, but on n=3
    assert rates["TB"].support == 3
    assert rates["TB"].reportable is False


def test_ccc_excludes_thin_causes_and_refuses_when_nothing_qualifies():
    reference = ["Malaria"] * 20 + ["TB"] * 2
    predicted = ["Malaria"] * 20 + ["Stroke"] * 2
    assert chance_corrected_concordance(predicted, reference, SPACE4) == pytest.approx(1.0)

    with pytest.raises(MetricError, match="would be noise"):
        chance_corrected_concordance(["Malaria"] * 3, ["Malaria"] * 3, SPACE4)


def test_discordance_splits_the_two_directions():
    reference = ["Malaria", "Malaria", "TB", "TB", "Stroke"]
    arm_a = ["Malaria", "Malaria", "Stroke", "TB", "TB"]
    arm_b = ["Malaria", "TB", "TB", "TB", "Malaria"]
    result = discordance(arm_a, arm_b, reference)

    assert result.p10 == pytest.approx(1 / 5)  # record 1: A right, B wrong
    assert result.p01 == pytest.approx(1 / 5)  # record 2: B right, A wrong
    assert result.rate == pytest.approx(2 / 5)
    assert result.difference == pytest.approx(0.0)


# -- calibration -----------------------------------------------------------------


def test_a_perfectly_calibrated_arm_has_near_zero_ece():
    rng = np.random.default_rng(4)
    confidence = rng.uniform(0.05, 0.95, 40_000)
    correct = rng.uniform(size=confidence.size) < confidence
    curve = reliability_curve(confidence, correct)
    assert curve.ece < 0.01
    assert curve.n == 40_000


def test_an_overconfident_arm_is_caught():
    confidence = np.full(1_000, 0.95)
    correct = np.zeros(1_000, dtype=bool)
    correct[:500] = True
    curve = reliability_curve(confidence, correct)
    assert curve.ece == pytest.approx(0.45, abs=0.01)
    assert curve.mce == pytest.approx(0.45, abs=0.01)
    top = curve.populated_bins[-1]
    assert top.gap > 0  # overconfident


def test_reliability_rejects_confidences_outside_the_unit_interval():
    with pytest.raises(MetricError, match=r"\[0, 1\]"):
        reliability_curve([1.4], [True])


# -- comparison ------------------------------------------------------------------


def test_paired_bootstrap_recovers_a_known_difference():
    a = np.zeros(1_000)
    b = np.zeros(1_000)
    a[:600] = 1.0  # 60% agreement
    b[:500] = 1.0  # 50% agreement, and every b-hit is also an a-hit
    interval = paired_bootstrap(a, b, seed=0)
    assert interval.estimate == pytest.approx(0.10)
    assert interval.low < 0.10 < interval.high
    assert interval.low > 0.0
    assert interval.level == 0.975


def test_paired_bootstrap_is_seeded():
    a, b = np.r_[np.ones(60), np.zeros(40)], np.r_[np.ones(50), np.zeros(50)]
    first = paired_bootstrap(a, b, seed=5, n_bootstrap=500)
    second = paired_bootstrap(a, b, seed=5, n_bootstrap=500)
    assert (first.low, first.high) == (second.low, second.high)


def test_paired_bootstrap_rejects_unequal_lengths():
    with pytest.raises(MetricError, match="equal lengths"):
        paired_bootstrap([1.0, 0.0], [1.0])


def test_an_h1_verdict_has_three_answers():
    from va.metrics.inference import _h1_outcome

    assert _h1_outcome(_interval(0.02, 0.08), superior=True) is Outcome.SUPERIOR
    assert _h1_outcome(_interval(-0.01, 0.02), superior=False) is Outcome.RULED_OUT
    assert _h1_outcome(_interval(-0.01, 0.06), superior=False) is Outcome.INCONCLUSIVE
    # A positive, significant, but sub-margin effect is "ruled out", not "superior".
    assert _h1_outcome(_interval(0.005, 0.02), superior=False) is Outcome.RULED_OUT


def test_csmf_non_inferiority_uses_the_lower_bound():
    from va.metrics.inference import Interval

    def interval(low):
        return Interval(
            estimate=low + 0.01, low=low, high=low + 0.02, level=0.975, n_bootstrap=10, seed=0
        )

    assert _csmf_non_inferior(interval(-0.03)) is True
    assert _csmf_non_inferior(interval(-0.07)) is False


def test_holm_steps_down_and_stops():
    results = {r.name: r for r in holm({"P6.1": 0.01, "P6.2": 0.30})}
    assert results["P6.1"].adjusted == pytest.approx(0.02)
    assert results["P6.1"].rejected is True
    assert results["P6.2"].rejected is False

    both = {r.name: r for r in holm({"P6.1": 0.001, "P6.2": 0.02})}
    assert both["P6.1"].rejected and both["P6.2"].rejected


def test_holm_never_reports_an_adjusted_value_below_an_earlier_one():
    results = holm({"a": 0.04, "b": 0.041, "c": 0.9})
    adjusted = [r.adjusted for r in results]
    assert adjusted == sorted(adjusted)


def test_minimum_detectable_effect_matches_the_documented_power_table():
    # HARNESS.md §6 and docs/pipelines.md §2: H1 is decided on the non-holdout records, about
    # 700 of 876 labels (512 of 640). 80% power, one-sided 0.0125 (Holm's first step).
    assert minimum_detectable_effect(700, 0.35) == pytest.approx(0.069, abs=0.002)
    assert minimum_detectable_effect(512, 0.35) == pytest.approx(0.081, abs=0.002)
    # More discordance means less power, so a larger effect is needed.
    assert minimum_detectable_effect(876, 0.45) > minimum_detectable_effect(876, 0.25)


def test_mcnemar_uses_only_discordant_pairs():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(30, 30) == pytest.approx(1.0)
    assert mcnemar_p(40, 10) < 0.001


# -- the one-call-per-arm report --------------------------------------------------


def test_evaluate_produces_a_complete_report():
    probs = np.array(
        [
            [0.7, 0.1, 0.1, 0.1],
            [0.6, 0.2, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.25, 0.25, 0.25, 0.25],
        ]
    )
    predictions = make_predictions(probs, SPACE4, stage=Stage.OUTER, fold_id="fold1")
    truth = {"r000": "Malaria", "r001": "Malaria", "r002": "Stroke", "r003": "TB"}

    report = evaluate(predictions, truth, SPACE4)

    assert report.stage == "outer"
    assert report.fold_id == "fold1"
    assert report.agreement.agreement == pytest.approx(0.75)
    assert report.cccsmf == pytest.approx(cccsmf(report.csmf_accuracy))
    assert report.cccsmf_resampled == pytest.approx(cccsmf(report.csmf_accuracy_resampled))
    assert report.ccc is None  # no cause reaches 10 answered records
    assert report.ccc_n_causes == 0
    assert len(report.per_cause) == len(SPACE4)
    assert "agreement=" in report.summary()


def test_evaluate_refuses_records_without_a_reference_cause():
    predictions = make_predictions(np.full((2, 4), 0.25), SPACE4)
    with pytest.raises(MetricError, match="no reference cause"):
        evaluate(predictions, {"r000": "Malaria"}, SPACE4)


# -- power for the rule we actually run --------------------------------------------


def test_superiority_needs_a_bigger_effect_than_a_test_against_zero():
    """The two questions differ by roughly the margin. Quoting only the first misleads."""
    from va.metrics import minimum_effect_for_superiority

    against_zero = minimum_detectable_effect(700, 0.35)
    for_superiority = minimum_effect_for_superiority(700, 0.35)

    assert against_zero == pytest.approx(0.069, abs=0.002)
    assert for_superiority == pytest.approx(0.099, abs=0.002)
    assert minimum_effect_for_superiority(512, 0.35) == pytest.approx(0.111, abs=0.002)
    assert for_superiority - against_zero == pytest.approx(0.03, abs=1e-9)


def test_superiority_power_is_tiny_at_the_expected_effect_size():
    """Chu's prior is 3 points. The pre-registered rule fires ~1% of the time there for the
    variant that faces Holm's first step, at the n ≈ 700 records that decide H1."""
    from va.metrics import superiority_power

    assert superiority_power(0.03, 700, 0.35) == pytest.approx(0.01, abs=0.01)
    assert superiority_power(0.06, 700, 0.35) == pytest.approx(0.18, abs=0.02)
    assert superiority_power(0.09, 700, 0.35) == pytest.approx(0.67, abs=0.02)


def test_superiority_power_reaches_80_percent_at_the_documented_effect():
    from va.metrics import minimum_effect_for_superiority, superiority_power

    mde = minimum_effect_for_superiority(700, 0.35)
    assert superiority_power(mde, 700, 0.35) == pytest.approx(0.80, abs=0.01)


# -- the p-value the H1 family is actually corrected on ------------------------------


def test_bootstrap_p_tests_the_margin_not_zero():
    from va.metrics import bootstrap_p_above_margin

    # A 10-point difference: clearly beats a 3-point margin, so p is small.
    a = np.r_[np.ones(600), np.zeros(400)]
    b = np.r_[np.ones(500), np.zeros(500)]
    assert bootstrap_p_above_margin(a, b, seed=0, n_bootstrap=2000) < 0.01

    # A 2-point difference: below the margin, so it must NOT look significant, even though
    # a test against zero would.
    a2 = np.r_[np.ones(520), np.zeros(480)]
    b2 = np.r_[np.ones(500), np.zeros(500)]
    assert bootstrap_p_above_margin(a2, b2, seed=0, n_bootstrap=2000) > 0.5
    assert mcnemar_p(20, 0) < 0.01  # the same data against zero: "significant"


def test_bootstrap_p_is_never_exactly_zero():
    from va.metrics import bootstrap_p_above_margin

    a, b = np.ones(200), np.zeros(200)
    assert bootstrap_p_above_margin(a, b, seed=0, n_bootstrap=500) == pytest.approx(1 / 500)


def test_h1_decision_is_holm_on_the_margin_p_values_at_the_pre_registered_constants():
    """The superiority verdict is Holm on bootstrap_p_above_margin, at the pre-registered
    margin, level and alpha, not the interval's lower bound."""
    from va.metrics import H1_LEVEL, H1_MARGIN, H1_ONE_SIDED_ALPHA
    from va.metrics.inference import _h1_outcome

    wide = _interval(0.02, 0.08)
    # The interval alone does not decide superiority; the corrected test does.
    assert _h1_outcome(wide, superior=True) is Outcome.SUPERIOR
    assert _h1_outcome(wide, superior=False) is Outcome.INCONCLUSIVE

    comparator = np.r_[np.ones(500), np.zeros(500)]
    scores = {"P6.1": np.r_[np.ones(600), np.zeros(400)], "P6.2": comparator.copy()}
    results = _h1_decision_scores(scores, comparator, n_bootstrap=2000, seed=0)
    p_values = {
        name: bootstrap_p_above_margin(s, comparator, margin=H1_MARGIN, n_bootstrap=2000, seed=0)
        for name, s in scores.items()
    }
    corrected = {r.name: r for r in holm(p_values, alpha=H1_ONE_SIDED_ALPHA)}
    for name, result in results.items():
        assert result.p_value == p_values[name]
        assert result.adjusted == corrected[name].adjusted
        assert result.interval == paired_bootstrap(
            scores[name], comparator, level=H1_LEVEL, n_bootstrap=2000, seed=0
        )
    assert results["P6.1"].outcome is Outcome.SUPERIOR
    assert results["P6.2"].outcome is Outcome.RULED_OUT


def test_holms_second_step_can_win_while_the_interval_includes_the_margin():
    """HARNESS.md §6: once the first variant has won, the other is tested at 0.025, so it can be
    superior while its 97.5% interval still includes 3 points. The verdict must come from Holm,
    not from the interval's lower bound."""
    from va.metrics import H1_MARGIN

    comparator = np.r_[np.ones(500), np.zeros(500)]
    family = {
        "P6.1": np.r_[np.ones(548), np.zeros(452)],
        "P6.2": np.r_[np.ones(543), np.zeros(457)],
    }
    results = _h1_decision_scores(family, comparator, n_bootstrap=2000, seed=0)
    first, second = results["P6.1"], results["P6.2"]
    assert 1 / 2000 < first.p_value < 0.0125  # off the p-value floor, and below the first bar
    assert 0.0125 <= second.p_value < 0.025
    assert second.interval.low <= H1_MARGIN
    assert first.outcome is Outcome.SUPERIOR and second.outcome is Outcome.SUPERIOR
    # Both p-values and intervals rest on the same replicates as same-seed direct calls
    # (HARNESS.md §6).
    same = {"n_bootstrap": 2000, "seed": 0}
    for name, result in results.items():
        assert result.p_value == bootstrap_p_above_margin(family[name], comparator, **same)
        assert result.interval == paired_bootstrap(family[name], comparator, **same)


def _decision_arms(n=120, seed=0, id_format="r{i:03d}"):
    """Two A6 variants and a comparator as pooled outer-fold sets from the no-cutoff run."""
    from va.policy import ANSWER_ALWAYS

    rng = np.random.default_rng(seed)
    ids = tuple(id_format.format(i=i) for i in range(n))
    truth = {r: SPACE4.causes[i % len(SPACE4)] for i, r in enumerate(ids)}

    def arm(model_id, bias):
        probs = rng.dirichlet(np.ones(len(SPACE4)), n)
        for i, r in enumerate(ids):
            probs[i, SPACE4.index(truth[r])] += bias
        probs = probs / probs.sum(axis=1, keepdims=True)
        raw = PredictionSet(
            record_ids=ids,
            probs=probs,
            provenance=Provenance(
                model_id=model_id,
                model_version="1",
                label_space_id=SPACE4.id,
                label_space_hash=SPACE4.hash,
                stage=Stage.OUTER,
                fold_id="pooled",
                fold_scheme_hash="scheme-1",
            ),
        )
        return ANSWER_ALWAYS.apply(raw)

    variants = {"P6.1": arm("p6_1", 2.0), "P6.2": arm("p6_2", 0.3)}
    return variants, arm("comparator", 0.3), truth


def _shuffled(predictions, seed=1):
    from dataclasses import replace

    order = np.random.default_rng(seed).permutation(len(predictions))
    return replace(
        predictions,
        record_ids=tuple(predictions.record_ids[i] for i in order),
        probs=predictions.probs[order],
        abstain=predictions.abstain[order],
    )


def _in_sorted_order(predictions):
    from dataclasses import replace

    order = sorted(range(len(predictions)), key=lambda i: predictions.record_ids[i])
    return replace(
        predictions,
        record_ids=tuple(predictions.record_ids[i] for i in order),
        probs=predictions.probs[order],
        abstain=predictions.abstain[order],
    )


def _with_policy(predictions, policy):
    from dataclasses import replace

    raw = replace(
        predictions,
        abstain=np.zeros(len(predictions), dtype=bool),
        provenance=replace(predictions.provenance, abstention_policy=None),
    )
    return policy.apply(raw)


def _without_policy(predictions):
    from dataclasses import replace

    return replace(predictions, provenance=replace(predictions.provenance, abstention_policy=None))


def _at_stage(predictions, stage):
    from dataclasses import replace

    return replace(predictions, provenance=replace(predictions.provenance, stage=stage))


def _first(predictions, n):
    from dataclasses import replace

    return replace(
        predictions,
        record_ids=predictions.record_ids[:n],
        probs=predictions.probs[:n],
        abstain=predictions.abstain[:n],
    )


def test_h1_decision_scores_top_causes_on_aligned_records_at_the_constants():
    """h1_decision is the score-level decision at N_BOOTSTRAP and BOOTSTRAP_SEED, on top-cause
    agreement, in sorted record-id order whatever order each set is in. The ids are unpadded
    (r1, r2, r10), so a different sort order gives a different result."""
    from va.metrics import BOOTSTRAP_SEED, N_BOOTSTRAP

    variants, comparator, truth = _decision_arms(id_format="r{i}")

    def scores(predictions):
        causes = dict(zip(predictions.record_ids, predictions.top_cause(SPACE4), strict=True))
        return np.array([causes[r] == truth[r] for r in sorted(truth)], dtype=float)

    expected = _h1_decision_scores(
        {name: scores(p) for name, p in variants.items()},
        scores(comparator),
        n_bootstrap=N_BOOTSTRAP,
        seed=BOOTSTRAP_SEED,
    )
    assert h1_decision(variants, _shuffled(comparator), truth, SPACE4) == expected
    assert expected["P6.1"].interval.n_bootstrap == 10_000


def test_h5_decision_is_the_csmf_interval_at_the_pre_registered_constants():
    from va.metrics import (
        BOOTSTRAP_SEED,
        H5_COMPOSITION,
        H5_CSMF_MARGIN,
        H5_LEVEL,
        N_BOOTSTRAP,
        PROBABILITY,
        paired_csmf_difference,
    )

    variants, comparator, truth = _decision_arms(id_format="r{i}")
    results = h5_decision(variants, _shuffled(comparator), truth, SPACE4)
    for name, predictions in variants.items():
        interval = paired_csmf_difference(
            _in_sorted_order(predictions),
            comparator,
            truth,
            SPACE4,
            method=PROBABILITY,
            composition=H5_COMPOSITION,
            level=H5_LEVEL,
            n_bootstrap=N_BOOTSTRAP,
            seed=BOOTSTRAP_SEED,
        )
        assert results[name].interval == interval
        assert results[name].non_inferior is (interval.low > -H5_CSMF_MARGIN)


def _flagged(predictions):
    """One record flagged as abstained, while the policy name still says answer-always."""
    from dataclasses import replace

    flags = np.zeros(len(predictions), dtype=bool)
    flags[0] = True
    return replace(predictions, abstain=flags)


def _with_scheme(predictions, fold_scheme_hash):
    from dataclasses import replace

    provenance = replace(predictions.provenance, fold_scheme_hash=fold_scheme_hash)
    return replace(predictions, provenance=provenance)


def _renamed(predictions, index, record_id):
    from dataclasses import replace

    ids = list(predictions.record_ids)
    ids[index] = record_id
    return replace(predictions, record_ids=tuple(ids))


def test_the_decisions_do_not_depend_on_record_or_key_order():
    """The bootstrap draws record positions, so an order the caller chose would act as a second
    seed. Both decisions align every set to sorted record ids."""
    variants, comparator, truth = _decision_arms(n=40)
    reordered = {
        "P6.2": _shuffled(variants["P6.2"], seed=3),
        "P6.1": _shuffled(variants["P6.1"], seed=4),
    }
    shuffled_comparator = _shuffled(comparator, seed=5)
    for decision in (h1_decision, h5_decision):
        expected = decision(variants, comparator, truth, SPACE4)
        assert decision(reordered, shuffled_comparator, truth, SPACE4) == expected


@pytest.mark.parametrize("decision", ["h1_decision", "h5_decision"])
@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda v, c, t: (v, _with_policy(c, ThresholdPolicy()), t), "no-cutoff run"),
        (lambda v, c, t: (v, _without_policy(c), t), "no-cutoff run"),
        (lambda v, c, t: (v, _at_stage(c, Stage.DEV), t), "pooled outer-fold"),
        (lambda v, c, t: (v, _first(c, len(c) - 1), t), "same records"),
        (lambda v, c, t: (v, _renamed(c, 0, "x000"), t), "same records"),
        (lambda v, c, t: (v, _flagged(c), t), "no record abstains"),
        (lambda v, c, t: (v, _with_scheme(c, "scheme-2"), t), "one fold scheme"),
        (
            lambda v, c, t: (
                {name: _with_scheme(s, None) for name, s in v.items()},
                _with_scheme(c, None),
                t,
            ),
            "one fold scheme",
        ),
        (
            lambda v, c, t: (
                {name: _with_scheme(s, "  ") for name, s in v.items()},
                _with_scheme(c, "  "),
                t,
            ),
            "one fold scheme",
        ),
        (lambda v, c, t: (v, c, {r: t[r] for r in list(t)[1:]}), "no reference cause"),
        (lambda v, c, t: ({"P6.1": v["P6.1"]}, c, t), "exactly the A6 variants"),
    ],
    ids=[
        "0.4-cutoff run",
        "no policy",
        "development stage",
        "a record missing",
        "a record renamed",
        "an abstained record under answer-always",
        "another fold scheme",
        "no fold scheme",
        "a blank fold scheme",
        "a reference missing",
        "one variant",
    ],
)
def test_the_decisions_refuse_sets_they_are_not_decided_on(decision, damage, message):
    """HARNESS.md §6: H1 and H5 are decided on the pooled outer-fold sets of the no-cutoff run,
    every arm on the same records."""
    from va.metrics import inference

    variants, comparator, truth = damage(*_decision_arms(n=20))
    with pytest.raises(MetricError, match=message):
        getattr(inference, decision)(variants, comparator, truth, SPACE4)


# -- abstention: one rule per number, each saying which -----------------------------


def _abstaining_set(n=12, prob=0.30):
    space = SPACE4
    probs = np.tile([prob, 0.25, 0.25, 1.0 - prob - 0.50], (n, 1))
    probs = probs / probs.sum(axis=1, keepdims=True)
    predictions = make_predictions(probs, space)
    from va.policy import ThresholdPolicy

    return ThresholdPolicy().apply(predictions), {r: "Malaria" for r in predictions.record_ids}


def test_per_cause_and_ccc_are_conditional_on_answering():
    """The finding: all correct, all abstained, used to give agreement 0.0 but CCC 1.0."""
    predictions, truth = _abstaining_set()
    report = evaluate(predictions, truth, SPACE4, min_support=5)

    assert report.agreement.agreement == 0.0  # all-records rule: abstention is disagreement
    malaria = next(c for c in report.per_cause if c.cause == "Malaria")
    assert malaria.value is None  # conditional rule: nothing was answered
    assert (malaria.support, malaria.answered) == (12, 0)
    assert malaria.coverage == 0.0
    assert report.ccc is None


def test_per_cause_denominators_show_the_size_of_the_exclusion():
    predicted = ["Malaria"] * 20
    reference = ["Malaria"] * 20
    abstain = [True] * 8 + [False] * 12
    rate = next(
        r
        for r in per_cause_sensitivity(predicted, reference, SPACE4, abstain=abstain)
        if r.cause == "Malaria"
    )
    assert rate.value == pytest.approx(1.0)
    assert (rate.support, rate.answered) == (20, 12)
    assert rate.coverage == pytest.approx(0.6)


def test_discordance_uses_the_all_records_rule():
    """An abstained record is a disagreement, because that is how the arm is scored."""
    reference = ["Malaria"] * 4
    arm_a = ["Malaria"] * 4
    arm_b = ["Malaria"] * 4
    plain = discordance(arm_a, arm_b, reference)
    assert plain.rate == 0.0

    thresholded = discordance(
        arm_a, arm_b, reference, abstain_a=[True, True, False, False], abstain_b=[False] * 4
    )
    assert thresholded.p01 == pytest.approx(0.5)  # b right, a abstained
    assert thresholded.rate == pytest.approx(0.5)


def test_the_report_records_which_policy_ran():
    predictions, truth = _abstaining_set()
    report = evaluate(predictions, truth, SPACE4, min_support=5)
    assert report.abstention_policy == "anchor-0.4"
    assert "policy=anchor-0.4" in report.summary()


def test_an_unthresholded_report_says_so():
    probs = np.array([[0.7, 0.1, 0.1, 0.1], [0.6, 0.2, 0.1, 0.1]])
    report = evaluate(
        make_predictions(probs, SPACE4), {"r000": "Malaria", "r001": "Malaria"}, SPACE4
    )
    assert report.abstention_policy is None
    assert "policy=none" in report.summary()


def test_evaluate_refuses_a_mismatched_label_space():
    """Scoring against a reordered cause list must be an error, not a plausible number."""
    reordered = LabelSpace(
        id="test4",
        version="1",
        causes=("Pneumonia", "Malaria", "Stroke", "TB"),
        verified=True,
        source="synthetic fixture",
    )
    probs = np.array([[0.8, 0.1, 0.05, 0.05], [0.1, 0.8, 0.05, 0.05]])
    predictions = make_predictions(probs, SPACE4)
    from va.contract import ContractError

    with pytest.raises(ContractError, match="label space hash mismatch"):
        evaluate(predictions, {"r000": "Pneumonia", "r001": "Malaria"}, reordered)


# -- CSMF differences: the reference must be resampled too ---------------------------


def _two_arms(n=200, seed=0):
    rng = np.random.default_rng(seed)
    ids = tuple(f"r{i:03d}" for i in range(n))
    truth = {r: SPACE4.causes[i % len(SPACE4)] for i, r in enumerate(ids)}

    def build(bias):
        probs = rng.dirichlet(np.ones(len(SPACE4)), n)
        for i, r in enumerate(ids):
            probs[i, SPACE4.index(truth[r])] += bias
        probs = probs / probs.sum(axis=1, keepdims=True)
        return PredictionSet(
            record_ids=ids,
            probs=probs,
            provenance=Provenance(
                model_id="arm",
                model_version="1",
                label_space_id=SPACE4.id,
                label_space_hash=SPACE4.hash,
                stage=Stage.OUTER,
                fold_id="f0",
            ),
        )

    return build(3.0), build(0.0), truth


def test_paired_csmf_difference_favours_the_better_arm():
    from va.metrics import NATURAL, paired_csmf_difference

    good, poor, truth = _two_arms()
    interval = paired_csmf_difference(good, poor, truth, SPACE4, n_bootstrap=400, seed=0)

    assert interval.estimate > 0
    assert interval.low < interval.estimate < interval.high
    good_causes, reference = assigned_causes(good, SPACE4, truth)
    poor_causes, _ = assigned_causes(poor, SPACE4, truth)
    agreement_gap = (
        individual_agreement(good_causes, reference).agreement
        - individual_agreement(poor_causes, reference).agreement
    )
    assert agreement_gap > 0.30
    # On the resampled compositions — the default, and the H5 setting — the poor arm's mean
    # vector is uniform whatever the true mix, so it is caught, and the gap is real.
    assert interval.estimate > agreement_gap / 5

    # On the natural composition the gap nearly vanishes: the truth here is balanced, and a
    # uniform mean prediction matches a balanced truth without reading a record. That is the
    # saturation H5 must not be decided on (docs/decisions.md, h5-resampled-composition).
    natural = paired_csmf_difference(
        good, poor, truth, SPACE4, composition=NATURAL, n_bootstrap=400, seed=0
    )
    assert 0 < natural.estimate < agreement_gap / 5


def test_paired_csmf_difference_refuses_an_unknown_composition():
    from va.metrics import paired_csmf_difference

    good, poor, truth = _two_arms(n=40)
    with pytest.raises(MetricError, match="composition"):
        paired_csmf_difference(good, poor, truth, SPACE4, composition="folds", n_bootstrap=5)


def test_paired_csmf_difference_resamples_the_reference():
    """Holding the truth vector fixed treats the true CSMF as known. It is estimated from
    the same records, so it must move with each resample."""
    from va.metrics import csmf_from_probs, paired_bootstrap_statistic, paired_csmf_difference

    good, poor, truth = _two_arms()
    correct = paired_csmf_difference(good, poor, truth, SPACE4, n_bootstrap=400, seed=0)

    fixed_reference = truth_vector(good.record_ids, truth, SPACE4)

    def wrong(idx):
        return csmf_accuracy(csmf_from_probs(good.probs[idx]), fixed_reference) - csmf_accuracy(
            csmf_from_probs(poor.probs[idx]), fixed_reference
        )

    naive = paired_bootstrap_statistic(wrong, len(good), n_bootstrap=400, seed=0)
    assert (correct.low, correct.high) != (naive.low, naive.high)


def test_paired_csmf_difference_reorders_the_second_arm():
    from va.metrics import paired_csmf_difference

    good, poor, truth = _two_arms(n=80)
    shuffled = PredictionSet(
        record_ids=tuple(reversed(poor.record_ids)),
        probs=poor.probs[::-1],
        provenance=poor.provenance,
    )
    a = paired_csmf_difference(good, poor, truth, SPACE4, n_bootstrap=200, seed=3)
    b = paired_csmf_difference(good, shuffled, truth, SPACE4, n_bootstrap=200, seed=3)
    assert (a.estimate, a.low, a.high) == pytest.approx((b.estimate, b.low, b.high))


def test_paired_csmf_difference_refuses_mismatched_records():
    from va.metrics import paired_csmf_difference

    good, poor, truth = _two_arms(n=40)
    short = PredictionSet(
        record_ids=poor.record_ids[:-1],
        probs=poor.probs[:-1],
        provenance=poor.provenance,
    )
    with pytest.raises(MetricError, match="same records"):
        paired_csmf_difference(good, short, truth, SPACE4, n_bootstrap=10)


def test_probability_aggregated_csmf_is_exactly_the_column_mean():
    """The pre-registered definition (HARNESS §5). Nothing else — not a median, not a
    trimmed mean — may stand in for it, so pin the arithmetic."""
    probs = np.array(
        [
            [0.90, 0.04, 0.03, 0.03],
            [0.10, 0.70, 0.10, 0.10],
            [0.10, 0.10, 0.70, 0.10],
            [0.10, 0.10, 0.10, 0.70],
        ]
    )
    predictions = make_predictions(probs, SPACE4)
    assert csmf(predictions) == pytest.approx(probs.mean(axis=0))
    # A median would give [0.10, 0.10, 0.10, 0.10] -> uniform after renormalising, which
    # still sums to 1 and would pass every shape check.
    assert not np.allclose(csmf(predictions), np.full(4, 0.25))


def test_the_bootstrap_interval_honours_the_level_it_is_asked_for():
    """The H1 report rests on a 97.5% interval. A narrower one would look like a result."""
    rng = np.random.default_rng(0)
    n = 4000
    a = (rng.uniform(size=n) < 0.55).astype(float)
    b = (rng.uniform(size=n) < 0.45).astype(float)

    narrow = paired_bootstrap(a, b, level=0.90, n_bootstrap=2000, seed=0)
    wide = paired_bootstrap(a, b, level=0.975, n_bootstrap=2000, seed=0)
    assert (wide.high - wide.low) > (narrow.high - narrow.low)

    # Against the analytic half-width for a paired mean: z(1 - (1-level)/2) * SE.
    from va.metrics.inference import _normal_quantile

    se = (a - b).std(ddof=1) / np.sqrt(n)
    for level in (0.90, 0.95, 0.975):
        interval = paired_bootstrap(a, b, level=level, n_bootstrap=4000, seed=1)
        expected = _normal_quantile(1 - (1 - level) / 2) * se
        assert (interval.high - interval.low) / 2 == pytest.approx(expected, rel=0.12)


def test_a_higher_level_never_narrows_the_csmf_interval():
    from va.metrics import paired_csmf_difference

    good, poor, truth = _two_arms(n=150)
    narrow = paired_csmf_difference(good, poor, truth, SPACE4, level=0.90, n_bootstrap=400, seed=0)
    wide = paired_csmf_difference(good, poor, truth, SPACE4, level=0.975, n_bootstrap=400, seed=0)
    assert (wide.high - wide.low) >= (narrow.high - narrow.low)


def test_csmf_accuracy_normalises_by_the_worst_achievable_error():
    """Murray et al.: the denominator is 2 * (1 - min(truth)), not 2.

    It only bites when every cause has some records — with any cause at zero the two agree,
    which is why a truth vector with a gap cannot test this.
    """
    truth = np.array([0.4, 0.3, 0.2, 0.1])  # no zeros, so min(truth) = 0.1 matters
    predicted = np.array([0.3, 0.3, 0.2, 0.2])

    absolute_error = np.abs(predicted - truth).sum()
    assert absolute_error == pytest.approx(0.2)
    assert csmf_accuracy(predicted, truth) == pytest.approx(1 - 0.2 / (2 * 0.9))
    assert csmf_accuracy(predicted, truth) != pytest.approx(1 - 0.2 / 2)

    # And the bound the normaliser exists to enforce: the worst prediction scores 0.
    worst = np.zeros(4)
    worst[int(np.argmin(truth))] = 1.0
    assert csmf_accuracy(worst, truth) == pytest.approx(0.0)


def test_csmf_accuracy_is_one_for_a_perfect_match_whatever_the_distribution():
    for truth in (
        np.array([0.25] * 4),
        np.array([0.7, 0.1, 0.1, 0.1]),
        np.array([0.4, 0.3, 0.2, 0.1]),
    ):
        assert csmf_accuracy(truth, truth) == pytest.approx(1.0)


# -- guards on the load-bearing artifacts -------------------------------------------


@pytest.mark.parametrize(
    "causes, message",
    [
        ((), "is empty"),
        (("Malaria", "Malaria"), "duplicate causes"),
        (("Malaria", "  "), "blank cause names"),
    ],
)
def test_a_malformed_label_space_is_refused(causes, message):
    """The cause list is hashed into every prediction's provenance; a duplicate or blank
    entry would make column k ambiguous everywhere downstream."""
    with pytest.raises(ValueError, match=message):
        LabelSpace(id="bad", version="1", causes=causes, verified=False, source="x")


def test_csmf_from_probs_rejects_degenerate_input():
    from va.metrics import csmf_from_probs

    with pytest.raises(MetricError, match="non-empty 2-D"):
        csmf_from_probs(np.zeros((0, 4)))
    with pytest.raises(MetricError, match="non-empty 2-D"):
        csmf_from_probs(np.zeros(4))
    with pytest.raises(MetricError, match="carries no mass"):
        csmf_from_probs(np.zeros((3, 4)))


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: individual_agreement([], []), "nothing to score"),
        (lambda: individual_agreement(["a"], ["a", "b"]), "predictions for"),
        (lambda: individual_agreement(["a"], ["a"], abstain=[True, False]), "abstain has shape"),
        (lambda: per_cause_sensitivity(["a"], ["a", "b"], SPACE4), "predictions for"),
        (lambda: discordance([], [], []), "nothing to score"),
    ],
)
def test_agreement_input_guards(call, message):
    with pytest.raises(MetricError, match=message):
        call()


# -- pre-registered values, pinned against the documents ------------------------------


def test_the_pre_registered_constants_are_the_documented_ones():
    """HARNESS.md §5-§6. Each is a pre-registration decision, so a change must fail a test."""
    import importlib
    import inspect

    from va import metrics
    from va.metrics import inference

    # ``va.metrics.csmf`` the function shadows the submodule of the same name.
    csmf_module = importlib.import_module("va.metrics.csmf")

    assert metrics.N_BOOTSTRAP == 10_000
    assert metrics.H1_LEVEL == 0.975
    assert metrics.H1_ALPHA == 0.05  # family-wise, two-sided
    assert metrics.H1_ONE_SIDED_ALPHA == 0.025
    assert metrics.H1_FIRST_STEP_ALPHA == 0.0125
    assert metrics.H1_MARGIN == 0.03
    assert metrics.H5_LEVEL == 0.975
    assert metrics.H5_CSMF_MARGIN == 0.05
    assert metrics.MIN_CAUSE_SUPPORT == 10

    def default(function, name):
        return inspect.signature(function).parameters[name].default

    assert default(inference.paired_bootstrap, "level") == metrics.H1_LEVEL
    assert default(inference.paired_bootstrap, "n_bootstrap") == metrics.N_BOOTSTRAP
    assert default(inference.bootstrap_p_above_margin, "n_bootstrap") == metrics.N_BOOTSTRAP
    assert default(inference.paired_csmf_difference, "level") == metrics.H5_LEVEL
    assert default(inference.holm, "alpha") == metrics.H1_ONE_SIDED_ALPHA
    assert default(inference.superiority_power, "alpha") == metrics.H1_FIRST_STEP_ALPHA
    assert default(inference._h1_decision_scores, "n_bootstrap") == metrics.N_BOOTSTRAP
    assert default(inference._h1_decision_scores, "seed") == metrics.BOOTSTRAP_SEED
    assert metrics.BOOTSTRAP_SEED == 0
    for decision in (inference.h1_decision, inference.h5_decision):
        # Nothing that can move a verdict is an argument (HARNESS.md §6).
        parameters = list(inspect.signature(decision).parameters)
        assert parameters == ["predictions", "comparator", "truth", "label_space"]
    assert default(inference.paired_csmf_difference, "method") == metrics.PROBABILITY
    # H5 is decided on resampled compositions, 500 of them at seed 0 (h5-resampled-composition).
    assert metrics.H5_COMPOSITION == metrics.RESAMPLED
    assert metrics.N_COMPOSITIONS == 500
    assert metrics.COMPOSITION_SEED == 0
    assert default(inference.paired_csmf_difference, "composition") == metrics.RESAMPLED
    assert default(csmf_module.csmf_accuracy_resampled, "n_compositions") == metrics.N_COMPOSITIONS
    assert default(csmf_module.csmf_accuracy_resampled, "seed") == metrics.COMPOSITION_SEED


def test_holm_is_strict_at_each_step():
    """HARNESS.md §6: reject the smaller p-value below 0.0125 and the larger below 0.025.
    Equality is not a rejection, as for every boundary in the decision rule."""
    at_first_bar = {r.name: r for r in holm({"P6.1": 0.0125, "P6.2": 0.9})}
    assert at_first_bar["P6.1"].adjusted == 0.025
    assert at_first_bar["P6.1"].rejected is False
    assert {r.name: r for r in holm({"P6.1": 0.0124, "P6.2": 0.9})}["P6.1"].rejected is True

    at_second_bar = {r.name: r for r in holm({"P6.1": 0.001, "P6.2": 0.025})}
    assert at_second_bar["P6.1"].rejected is True
    assert at_second_bar["P6.2"].rejected is False
    assert {r.name: r for r in holm({"P6.1": 0.001, "P6.2": 0.0249})}["P6.2"].rejected is True


_OTHER_FAMILY = {"arm": [1.0, 0.0], "other": [0.0, 0.0]}
_NOT_AGREEMENT = {"P6.1": [0.9, 0.9], "P6.2": [0.0, 1.0]}
_BINARY_FAMILY = {"P6.1": [1.0, 0.0], "P6.2": [0.0, 1.0]}


def _interval(low, high):

    return _interval_at(0.975, low, high)


def _interval_at(level, low, high):
    from va.metrics.inference import Interval

    return Interval(
        estimate=(low + high) / 2, low=low, high=high, level=level, n_bootstrap=10, seed=0
    )


def test_every_verdict_boundary_is_strict():
    """A bound exactly on the margin is neither a win nor a rule-out, and a CSMF bound exactly
    on -5 points fails H5."""
    from va.metrics import H1_MARGIN, H5_CSMF_MARGIN
    from va.metrics.inference import _h1_outcome

    # Superiority is Holm's decision, strict at each bar (test_holm_is_strict_at_each_step).
    assert _h1_outcome(_interval(-0.02, H1_MARGIN), superior=False) is Outcome.INCONCLUSIVE
    assert _csmf_non_inferior(_interval(-H5_CSMF_MARGIN, 0.0)) is False


def test_the_margin_p_value_counts_replicates_on_the_margin():
    """H0 is `difference <= margin`, so a replicate exactly on the margin is evidence for H0."""
    same = np.r_[np.ones(50), np.zeros(50)]
    assert bootstrap_p_above_margin(same, same, margin=0.0, n_bootstrap=200) == 1.0


def test_the_interval_and_the_p_value_rest_on_the_same_replicates():
    """HARNESS.md §6 relies on this: Holm's first step and the 97.5% lower bound almost always
    agree only because both are read off identical resamples."""
    rng = np.random.default_rng(3)
    a = (rng.random(300) < 0.55).astype(float)
    b = (rng.random(300) < 0.45).astype(float)
    seed, n_bootstrap, margin = 11, 500, 0.03

    replay = np.random.default_rng(seed)
    draws = np.array(
        [(a - b)[replay.integers(0, 300, size=300)].mean() for _ in range(n_bootstrap)]
    )
    interval = paired_bootstrap(a, b, n_bootstrap=n_bootstrap, seed=seed)
    tail = (1.0 - interval.level) / 2.0
    expected = np.quantile(draws, [tail, 1.0 - tail])
    assert (interval.low, interval.high) == pytest.approx(tuple(expected), rel=1e-12)
    p = bootstrap_p_above_margin(a, b, margin=margin, n_bootstrap=n_bootstrap, seed=seed)
    assert p == max(int((draws <= margin).sum()), 1) / n_bootstrap


def test_the_power_helper_matches_the_decision_path():
    """superiority_power() is what HARNESS §6 quotes. Check it against the functions that
    decide — the score-level core of h1_decision, which runs bootstrap_p_above_margin and
    holm — not against its own formula.

    The other variant has no effect here, so this one faces Holm's first step. At the n ≈ 700
    records that decide H1, the helper gives 0.18; a decision path run at one-sided 0.025
    instead would fire about 0.27 of the time, outside the tolerance.
    """
    rng = np.random.default_rng(2026)
    n, discordance_rate, agreement, difference = 700, 0.35, 0.45, 0.06
    studies, n_bootstrap = 500, 400
    fired = 0
    for study in range(studies):
        comparator = (rng.random(n) < agreement).astype(float)
        arm = comparator.copy()
        right = comparator == 1
        arm[right] = rng.random(int(right.sum())) >= ((discordance_rate - difference) / 2) / (
            agreement
        )
        arm[~right] = rng.random(int((~right).sum())) < ((discordance_rate + difference) / 2) / (
            1 - agreement
        )
        # The other variant has no effect: its scores equal the comparator's, so its p is 1.
        family = {"P6.1": arm, "P6.2": comparator}
        results = _h1_decision_scores(family, comparator, n_bootstrap=n_bootstrap, seed=study)
        fired += results["P6.1"].outcome is Outcome.SUPERIOR

    expected = superiority_power(difference, n, discordance_rate)
    assert expected == pytest.approx(0.18, abs=0.01)
    tolerance = 3 * np.sqrt(expected * (1 - expected) / studies)
    assert abs(fired / studies - expected) < tolerance


def test_a_per_cause_rate_on_exactly_the_floor_is_reported():
    """HARNESS.md §5: withheld *below* 10 answered records, so 10 is reported and 9 is not."""
    at_floor = per_cause_sensitivity(["Malaria"] * 10, ["Malaria"] * 10, SPACE4)
    below = per_cause_sensitivity(["Malaria"] * 9, ["Malaria"] * 9, SPACE4)
    assert next(r for r in at_floor if r.cause == "Malaria").value == pytest.approx(1.0)
    assert next(r for r in below if r.cause == "Malaria").value is None


def test_reliability_bins_are_right_closed():
    """A confidence exactly on an edge belongs to the bin below it; 0 goes in the first bin and
    1 in the last (calibration.Bin)."""
    curve = reliability_curve([0.0, 0.1, 0.1000001, 1.0], [True, True, False, True], n_bins=10)
    counts = [b.count for b in curve.bins]
    assert counts[0] == 2  # 0.0, and exactly 0.1
    assert counts[1] == 1
    assert counts[-1] == 1


def test_abstention_changes_neither_csmf_accuracy_nor_calibration():
    """HARNESS.md §4: CSMF and calibration ignore abstention. Only agreement may move."""
    from va.policy import ThresholdPolicy

    probs = np.array(
        [
            [0.70, 0.10, 0.10, 0.10],
            [0.35, 0.30, 0.20, 0.15],
            [0.10, 0.10, 0.70, 0.10],
            [0.30, 0.30, 0.25, 0.15],
        ]
    )
    raw = make_predictions(probs, SPACE4)
    truth = {"r000": "Malaria", "r001": "Pneumonia", "r002": "Stroke", "r003": "Malaria"}
    thresholded = ThresholdPolicy().apply(raw)
    assert thresholded.abstain.any()

    before, after = evaluate(raw, truth, SPACE4), evaluate(thresholded, truth, SPACE4)
    assert after.csmf_accuracy == before.csmf_accuracy
    assert after.csmf_accuracy_resampled == before.csmf_accuracy_resampled
    assert after.calibration.ece == before.calibration.ece
    assert after.agreement.agreement < before.agreement.agreement


def test_the_report_says_how_many_causes_ccc_averages_over():
    causes = ["Malaria"] * 12 + ["TB"] * 12 + ["Stroke"] * 3
    probs = np.full((len(causes), len(SPACE4)), 0.1)
    for i, cause in enumerate(causes):
        probs[i, SPACE4.index(cause)] = 0.7
    predictions = make_predictions(probs, SPACE4)
    truth = dict(zip(predictions.record_ids, causes, strict=True))

    report = evaluate(predictions, truth, SPACE4)
    assert report.ccc is not None
    assert report.ccc_n_causes == 2  # Stroke has 3 records, below the floor


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: paired_bootstrap([1.0, np.nan], [0.0, 0.0]), "must be finite"),
        (lambda: bootstrap_p_above_margin([1.0, np.inf], [0.0, 0.0]), "must be finite"),
        (lambda: bootstrap_p_above_margin([1.0, 0.0], [0.0, 0.0], margin=np.nan), "margin"),
        (lambda: bootstrap_p_above_margin([1.0, 0.0], [0.0, 0.0], n_bootstrap=0), "n_bootstrap"),
        (lambda: paired_bootstrap([1.0, 0.0], [0.0, 0.0], level=1.0), "level"),
        (lambda: paired_bootstrap([1.0, 0.0], [0.0, 0.0], n_bootstrap=2.5), "n_bootstrap"),
        (lambda: paired_bootstrap_statistic(lambda idx: np.nan, 5, n_bootstrap=10), "non-finite"),
        (lambda: paired_bootstrap_statistic(lambda idx: 0.0, 5, level=0.0), "level"),
        (lambda: holm({"a": np.nan, "b": 0.01}), "p-values"),
        (lambda: holm({"a": -0.3, "b": 0.01}), "p-values"),
        (lambda: holm({"a": 1.5}), "p-values"),
        (lambda: holm({"a": 0.01}, alpha=np.nan), "alpha"),
        (lambda: minimum_detectable_effect(700, True), "discordance rate"),
        (lambda: minimum_detectable_effect(700, "0.35"), "discordance rate"),
        (lambda: superiority_power(0.06, 700, 1.5), "discordance rate"),
        (lambda: superiority_power(0.06, 876, 0.35, alpha=0.6), "alpha"),
        (lambda: paired_bootstrap([0.0, 1.0], [np.nan, 0.0]), "must be finite"),
        (
            lambda: paired_bootstrap_statistic(_finite_once_then_nan(), 5, n_bootstrap=10),
            "non-finite",
        ),
        (lambda: superiority_power(0.06, 700, 0.35, margin=np.nan), "margin"),
        (lambda: superiority_power(np.nan, 700, 0.35), "true_difference"),
        (lambda: minimum_effect_for_superiority(700, 0.35, margin=np.inf), "margin"),
        (lambda: minimum_detectable_effect(700, 0.35, power=1.5), "power"),
        (lambda: paired_bootstrap([1.0, 0.0], [0.0, 0.0], seed=None), "seed"),
        (lambda: bootstrap_p_above_margin([1.0, 0.0], [0.0, 0.0], seed=-1), "seed"),
        (lambda: paired_bootstrap_statistic(lambda idx: 0.0, 5, seed=None), "seed"),
        (
            lambda: _h1_decision_scores({"P6.1": [1.0, 0.0]}, [0.0, 0.0], n_bootstrap=10),
            "H1 family",
        ),
        (lambda: _h1_decision_scores(_OTHER_FAMILY, [0.0, 0.0], n_bootstrap=10), "H1 family"),
        (lambda: _h1_decision_scores(_NOT_AGREEMENT, [0.0, 1.0], n_bootstrap=10), "1.0 or 0.0"),
        (lambda: _h1_decision_scores(_BINARY_FAMILY, [0.5, 1.0], n_bootstrap=10), "'comparator'"),
        (lambda: superiority_power(0.06, 700.5, 0.35), "positive integer"),
        (lambda: minimum_detectable_effect(True, 0.35), "positive integer"),
    ],
)
def test_the_decision_path_refuses_inputs_that_would_read_as_evidence(call, message):
    """A NaN score fails every comparison, so two identical arms with a few NaN scores used
    to get a small p-value and a SUPERIOR verdict. Nothing non-finite may reach a decision."""
    with pytest.raises(MetricError, match=message):
        call()


@pytest.mark.parametrize("decision", ["h1_decision", "h5_decision"])
@pytest.mark.parametrize("argument", ["margin", "level", "alpha", "n_bootstrap", "seed", "method"])
def test_the_decisions_take_no_argument_that_could_move_a_verdict(decision, argument):
    """HARNESS.md §6: the margins, level, family-wise alpha, replicate count, seed and CSMF
    method are pre-registered. A decision that took one of them could be moved at reporting
    time."""
    from va.metrics import inference

    with pytest.raises(TypeError, match=argument):
        getattr(inference, decision)({}, None, {}, SPACE4, **{argument: 1})


def test_paired_csmf_difference_checks_the_contract_like_evaluate():
    """It feeds H5, so a reordered cause list must be an error here too, not a number."""
    from va.contract import ContractError
    from va.metrics import paired_csmf_difference

    good, poor, truth = _two_arms(n=40)
    reordered = LabelSpace(
        id="test4",
        version="1",
        causes=("Pneumonia", "Malaria", "Stroke", "TB"),
        verified=True,
        source="synthetic fixture",
    )
    with pytest.raises(ContractError, match="label space hash mismatch"):
        paired_csmf_difference(good, poor, truth, reordered, n_bootstrap=10)

    unknown = dict(truth)
    unknown[good.record_ids[0]] = "Ebola"
    with pytest.raises(MetricError, match="not in label space"):
        paired_csmf_difference(good, poor, unknown, SPACE4, n_bootstrap=10)


def test_paired_csmf_difference_checks_the_second_arm_too():
    from dataclasses import replace

    from va.contract import ContractError
    from va.metrics import paired_csmf_difference

    good, poor, truth = _two_arms(n=40)
    reordered = LabelSpace(
        id="test4",
        version="1",
        causes=("Pneumonia", "Malaria", "Stroke", "TB"),
        verified=True,
        source="synthetic fixture",
    )
    wrong_b = replace(poor, provenance=replace(poor.provenance, label_space_hash=reordered.hash))
    with pytest.raises(ContractError, match="label space hash mismatch"):
        paired_csmf_difference(good, wrong_b, truth, SPACE4, n_bootstrap=10)


def _finite_once_then_nan():
    """A paired statistic that is finite on the full sample and NaN on every resample."""
    calls = []

    def statistic(idx):
        calls.append(len(idx))
        return 0.0 if len(calls) == 1 else float("nan")

    return statistic


def test_the_ruled_out_rate_at_zero_effect_matches_the_documents():
    """HARNESS.md §6: with no true difference, "ruled out" fires about 19% of the time at the
    n ≈ 700 records that decide H1. Checked through the score-level core of h1_decision, with
    enough studies to tell 19% from the 23% the table stated at n = 876."""
    rng = np.random.default_rng(7)
    n, discordance_rate, agreement = 700, 0.35, 0.45
    studies, n_bootstrap = 1500, 300
    ruled_out = 0
    for study in range(studies):
        comparator = (rng.random(n) < agreement).astype(float)
        arm = comparator.copy()
        right = comparator == 1
        arm[right] = rng.random(int(right.sum())) >= (discordance_rate / 2) / agreement
        arm[~right] = rng.random(int((~right).sum())) < (discordance_rate / 2) / (1 - agreement)
        results = _h1_decision_scores(
            {"P6.1": arm, "P6.2": comparator}, comparator, n_bootstrap=n_bootstrap, seed=study
        )
        ruled_out += results["P6.1"].outcome is Outcome.RULED_OUT

    assert abs(ruled_out / studies - 0.19) < 3 * np.sqrt(0.19 * 0.81 / studies)


def test_the_claude_test_is_h1s_procedure_over_its_own_five_member_family():
    """h1_claude_decision and h5_claude_decision run H1's and H5's procedure, unchanged, over the
    five hosted-model variants (docs/decisions.md, h1-claude-secondary-test): each member's
    interval is the one H1 or H5 would give the same set, and Holm corrects over all five."""
    from va.metrics import CLAUDE_FAMILY, MetricError, h1_claude_decision, h5_claude_decision

    variants, comparator, truth = _decision_arms(id_format="r{i}")
    sets = [variants["P6.1"], variants["P6.2"]]
    claude = {name: sets[i % 2] for i, name in enumerate(CLAUDE_FAMILY)}
    h1 = h1_decision(variants, comparator, truth, SPACE4)
    h1c = h1_claude_decision(claude, _shuffled(comparator), truth, SPACE4)
    h5 = h5_decision(variants, comparator, truth, SPACE4)
    h5c = h5_claude_decision(claude, comparator, truth, SPACE4)
    for i, name in enumerate(CLAUDE_FAMILY):
        source = ("P6.1", "P6.2")[i % 2]
        assert h1c[name].interval == h1[source].interval
        assert h1c[name].p_value == h1[source].p_value
        assert h1c[name].adjusted >= h1[source].adjusted  # five comparisons, not two
        assert h5c[name].interval == h5[source].interval
    with pytest.raises(MetricError, match="exactly the A6 variants"):
        h1_claude_decision(variants, comparator, truth, SPACE4)
    with pytest.raises(MetricError, match="exactly the A6 variants"):
        h1_decision(claude, comparator, truth, SPACE4)
