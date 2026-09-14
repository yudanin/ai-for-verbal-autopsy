"""The abstention policy: one rule, applied identically to every arm."""

from __future__ import annotations

import numpy as np
import pytest

from va.contract import PredictionSet, Provenance, Stage
from va.labels import LabelSpace
from va.policy import ANCHOR_CUTOFF, ANSWER_ALWAYS, PolicyError, ThresholdPolicy

SPACE = LabelSpace(
    id="test4",
    version="1",
    causes=("Malaria", "Pneumonia", "Stroke", "TB"),
    verified=True,
    source="synthetic fixture",
)

PROBS = np.array(
    [
        [0.70, 0.10, 0.10, 0.10],  # confident
        [0.39, 0.31, 0.20, 0.10],  # just below the cutoff
        [0.40, 0.30, 0.20, 0.10],  # exactly at the cutoff: answered
        [0.25, 0.25, 0.25, 0.25],  # flat
    ]
)


def make_predictions(probs=PROBS, abstain=None):
    return PredictionSet(
        record_ids=tuple(f"r{i}" for i in range(len(probs))),
        probs=probs,
        abstain=abstain,
        provenance=Provenance(
            model_id="P1_interva5",
            model_version="1.0.0",
            label_space_id=SPACE.id,
            label_space_hash=SPACE.hash,
            stage=Stage.DEV,
        ),
    )


def test_the_anchor_cutoff_is_the_documented_one():
    assert ANCHOR_CUTOFF == 0.4
    assert ThresholdPolicy().cutoff == 0.4


def test_the_cutoff_is_inclusive_at_the_boundary():
    flags = ThresholdPolicy().decide(make_predictions())
    assert list(flags) == [False, True, False, True]


def test_apply_returns_a_copy_and_leaves_the_input_alone():
    predictions = make_predictions()
    thresholded = ThresholdPolicy().apply(predictions)
    assert not np.any(predictions.abstain)
    assert list(thresholded.abstain) == [False, True, False, True]
    assert thresholded.probs is predictions.probs  # the vectors are untouched


def test_answer_always_never_abstains():
    thresholded = ANSWER_ALWAYS.apply(make_predictions())
    assert not np.any(thresholded.abstain)


def test_applying_twice_is_refused():
    once = ThresholdPolicy().apply(make_predictions())
    with pytest.raises(PolicyError, match="already carries abstention policy"):
        ThresholdPolicy(cutoff=0.9).apply(once)


def test_a_policy_that_abstained_on_nothing_still_counts_as_applied():
    """The guard is on the recorded policy, not on whether any flag happens to be set."""
    once = ANSWER_ALWAYS.apply(make_predictions())
    assert not np.any(once.abstain)
    with pytest.raises(PolicyError, match="already carries abstention policy"):
        ThresholdPolicy().apply(once)


def test_the_policy_name_is_recorded_in_provenance():
    predictions = make_predictions()
    assert predictions.provenance.abstention_policy is None
    assert ThresholdPolicy().apply(predictions).provenance.abstention_policy == "anchor-0.4"
    assert ANSWER_ALWAYS.apply(predictions).provenance.abstention_policy == "answer-always"


def test_flags_set_without_a_policy_are_refused():
    rogue = make_predictions(abstain=[True, False, False, False])
    with pytest.raises(PolicyError, match="no policy recorded"):
        ThresholdPolicy().apply(rogue)


def test_a_cutoff_outside_the_unit_interval_is_refused():
    with pytest.raises(PolicyError, match=r"\[0, 1\]"):
        ThresholdPolicy(cutoff=1.4)


def test_a_flat_arm_abstains_everywhere_under_the_anchor_cutoff():
    flat = np.full((20, len(SPACE)), 1 / len(SPACE))
    thresholded = ThresholdPolicy().apply(make_predictions(flat))
    assert np.all(thresholded.abstain)


def test_a_policy_name_always_follows_its_cutoff():
    """A report names the rule that ran. The name is derived, never given, so it always says
    which cutoff ran and two cutoffs never share one — 0.40000001 is not the anchor rule."""
    assert ThresholdPolicy().name == "anchor-0.4"
    assert ThresholdPolicy(cutoff=0.0).name == "answer-always" == ANSWER_ALWAYS.name
    assert ThresholdPolicy(cutoff=0.9).name == "cutoff-0.9"
    assert ThresholdPolicy(cutoff=0.40000001).name == "cutoff-0.40000001"
    cutoffs = (0.0, 0.4, 0.45, 0.5, 0.40000001, 1.0)
    assert len({ThresholdPolicy(cutoff=c).name for c in cutoffs}) == len(cutoffs)


def test_a_policy_name_cannot_be_given():
    with pytest.raises(TypeError):
        ThresholdPolicy(cutoff=0.9, name="anchor-0.4")  # type: ignore[call-arg]
    with pytest.raises(PolicyError, match="must be a number"):
        ThresholdPolicy(cutoff="0.4")  # type: ignore[arg-type]


def test_parts_thresholded_at_different_cutoffs_do_not_stack():
    """stack_oof refuses parts under different policies; that only works if the names differ."""
    from va.contract import ContractError, stack_oof

    def part(ids, fold, policy):
        predictions = PredictionSet(
            record_ids=ids,
            probs=PROBS[: len(ids)],
            provenance=Provenance(
                model_id="P3_structured",
                model_version="1.0.0",
                label_space_id=SPACE.id,
                label_space_hash=SPACE.hash,
                stage=Stage.OOF,
                fold_id=fold,
            ),
        )
        return policy.apply(predictions)

    anchor = part(("a", "b"), "f1", ThresholdPolicy())
    stricter = part(("c", "d"), "f2", ThresholdPolicy(cutoff=0.9))
    with pytest.raises(ContractError, match="abstention polic"):
        stack_oof([anchor, stricter], SPACE)
