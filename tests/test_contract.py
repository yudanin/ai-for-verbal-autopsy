"""The contract is the load-bearing part of M0, so these tests are the point of M0."""

from __future__ import annotations

import numpy as np
import pytest

from va.contract import (
    ContractError,
    PredictionSet,
    Provenance,
    Stage,
    stack_oof,
    validate,
)
from va.labels import LabelSpace

SPACE = LabelSpace(
    id="test4",
    version="1",
    causes=("Malaria", "Pneumonia", "Stroke", "TB"),
    verified=True,
    source="synthetic fixture",
)


def provenance(stage: Stage = Stage.DEV, fold_id: str | None = None, **kw) -> Provenance:
    return Provenance(
        model_id=kw.pop("model_id", "test_model"),
        model_version=kw.pop("model_version", "1.0.0"),
        label_space_id=kw.pop("label_space_id", SPACE.id),
        label_space_hash=kw.pop("label_space_hash", SPACE.hash),
        stage=stage,
        fold_id=fold_id,
        **kw,
    )


def prediction_set(probs, ids=None, **kw) -> PredictionSet:
    probs = np.asarray(probs, dtype=float)
    ids = ids or [f"r{i}" for i in range(probs.shape[0])]
    return PredictionSet(record_ids=ids, probs=probs, provenance=provenance(**kw))


def uniform(n_records: int = 3) -> np.ndarray:
    return np.full((n_records, len(SPACE)), 1.0 / len(SPACE))


# -- shape and label space -------------------------------------------------------


def test_the_sum_tolerance_is_the_documented_one():
    """HARNESS.md §1: rows sum to 1 within ±1e-6. A looser tolerance must fail a test."""
    from va.contract import SUM_TOL

    assert SUM_TOL == 1e-6
    probs = uniform(1)
    probs[0, 0] += 2e-6
    with pytest.raises(ContractError, match="sum to 1"):
        validate(prediction_set(probs), SPACE)


def test_valid_set_passes():
    predictions = prediction_set(uniform())
    assert validate(predictions, SPACE) is predictions
    assert len(predictions) == 3
    assert predictions.n_causes == 4
    assert not predictions.abstain.any()


def test_wrong_number_of_columns_rejected():
    with pytest.raises(ContractError, match="3 columns but label space"):
        validate(prediction_set(np.full((2, 3), 1 / 3)), SPACE)


def test_one_dimensional_probs_rejected():
    with pytest.raises(ContractError, match="must be 2-D"):
        validate(prediction_set(np.array([0.25, 0.25, 0.25, 0.25])), SPACE)


def test_label_space_hash_mismatch_rejected():
    """A cause list edited under a stored result must not silently compare."""
    predictions = prediction_set(uniform(), label_space_hash="0" * 16)
    with pytest.raises(ContractError, match="hash mismatch"):
        validate(predictions, SPACE)


def test_label_space_id_mismatch_rejected():
    predictions = prediction_set(uniform(), label_space_id="other")
    with pytest.raises(ContractError, match="names label space"):
        validate(predictions, SPACE)


# -- the numbers themselves ------------------------------------------------------


def test_rows_must_sum_to_one():
    probs = uniform()
    probs[1, 0] += 0.01
    with pytest.raises(ContractError, match="sum to 1"):
        validate(prediction_set(probs), SPACE)


def test_sum_within_tolerance_accepted():
    probs = uniform()
    probs[0, 0] += 1e-9
    probs[0, 1] -= 1e-9
    validate(prediction_set(probs), SPACE)


def test_negative_probability_rejected():
    probs = uniform()
    probs[2, 0] = -0.25
    probs[2, 1] = 0.5
    with pytest.raises(ContractError, match="negative probabilities"):
        validate(prediction_set(probs), SPACE)


def test_nan_rejected():
    probs = uniform()
    probs[0, 0] = np.nan
    with pytest.raises(ContractError, match="non-finite"):
        validate(prediction_set(probs), SPACE)


def test_inf_rejected():
    probs = uniform()
    probs[0, 0] = np.inf
    with pytest.raises(ContractError, match="non-finite"):
        validate(prediction_set(probs), SPACE)


# -- records ---------------------------------------------------------------------


def test_duplicate_record_ids_rejected():
    with pytest.raises(ContractError, match="duplicate record ids"):
        validate(prediction_set(uniform(), ids=["a", "b", "a"]), SPACE)


def test_empty_set_rejected():
    with pytest.raises(ContractError, match="empty"):
        validate(prediction_set(np.empty((0, 4))), SPACE)


def test_expected_records_catches_missing_row():
    predictions = prediction_set(uniform(), ids=["a", "b", "c"])
    with pytest.raises(ContractError, match="coverage mismatch"):
        validate(predictions, SPACE, expected_records=["a", "b", "c", "d"])


# -- stage and folds -------------------------------------------------------------


def test_oof_without_fold_id_rejected():
    with pytest.raises(ContractError, match="requires a fold_id"):
        provenance(Stage.OOF)


def test_outer_without_fold_id_rejected():
    with pytest.raises(ContractError, match="requires a fold_id"):
        provenance(Stage.OUTER)


def test_oof_with_fold_id_accepted():
    assert provenance(Stage.OOF, fold_id="f1").fold_id == "f1"


def test_predict_stage_must_not_carry_fold():
    with pytest.raises(ContractError, match="must not carry a fold_id"):
        provenance(Stage.PREDICT, fold_id="f1")


def test_stage_must_be_enum():
    with pytest.raises(ContractError, match="must be a Stage"):
        provenance(stage="oof")  # type: ignore[arg-type]


# -- abstention ------------------------------------------------------------------


def test_with_abstain_records_policy_decision():
    predictions = prediction_set(uniform()).with_abstain([True, False, True])
    validate(predictions, SPACE)
    assert predictions.abstain.tolist() == [True, False, True]


def test_with_abstain_wrong_length_rejected():
    with pytest.raises(ContractError, match="expected"):
        prediction_set(uniform()).with_abstain([True, False])


# -- out-of-fold stitching -------------------------------------------------------


def fold_part(ids, fold_id):
    probs = np.full((len(ids), len(SPACE)), 1.0 / len(SPACE))
    return PredictionSet(
        record_ids=ids, probs=probs, provenance=provenance(Stage.OOF, fold_id=fold_id)
    )


def test_stack_oof_builds_full_matrix():
    stacked = stack_oof(
        [fold_part(["a", "b"], "f1"), fold_part(["c", "d"], "f2")],
        SPACE,
        expected_records=["a", "b", "c", "d"],
    )
    assert stacked.probs.shape == (4, 4)
    assert stacked.record_ids == ("a", "b", "c", "d")


def test_stack_oof_rejects_record_held_out_twice():
    with pytest.raises(ContractError, match="more than one out-of-fold part"):
        stack_oof([fold_part(["a", "b"], "f1"), fold_part(["b", "c"], "f2")], SPACE)


def test_stack_oof_rejects_non_oof_parts():
    in_fold = prediction_set(uniform(2), ids=["a", "b"], stage=Stage.DEV)
    with pytest.raises(ContractError, match="only stage 'oof'"):
        stack_oof([in_fold], SPACE)


def test_stack_oof_rejects_mixed_models():
    other = PredictionSet(
        record_ids=["c"],
        probs=np.full((1, len(SPACE)), 0.25),
        provenance=provenance(Stage.OOF, fold_id="f2", model_id="different_model"),
    )
    with pytest.raises(ContractError, match="disagree on model/config"):
        stack_oof([fold_part(["a", "b"], "f1"), other], SPACE)


def test_stack_oof_refuses_parts_from_different_fold_schemes():
    """Parts held out under two fold schemes are not one out-of-fold matrix, and the stacked set
    would record the first part's hash for every row."""

    def part(ids, fold_id, scheme):
        return PredictionSet(
            record_ids=ids,
            probs=np.full((len(ids), len(SPACE)), 1.0 / len(SPACE)),
            provenance=provenance(Stage.OOF, fold_id=fold_id, fold_scheme_hash=scheme),
        )

    with pytest.raises(ContractError, match="fold scheme"):
        stack_oof([part(["a", "b"], "f1", "scheme-A"), part(["c", "d"], "f2", "scheme-B")], SPACE)
    same = [part(["a", "b"], "f1", "scheme-A"), part(["c", "d"], "f2", "scheme-A")]
    assert stack_oof(same, SPACE).provenance.fold_scheme_hash == "scheme-A"


@pytest.mark.parametrize("field", ["prompt_hash", "fold_scheme_hash", "abstention_policy"])
def test_stack_oof_does_not_mistake_a_missing_value_for_the_text_none(field):
    """A part with no value and a part whose value is the text "None" have different
    provenances, so they are not stitched into one out-of-fold matrix."""

    def part(ids, fold_id, value):
        return PredictionSet(
            record_ids=ids,
            probs=np.full((len(ids), len(SPACE)), 1.0 / len(SPACE)),
            provenance=provenance(Stage.OOF, fold_id=fold_id, **{field: value}),
        )

    with pytest.raises(ContractError, match="2 distinct provenances"):
        stack_oof([part(["a", "b"], "f1", None), part(["c", "d"], "f2", "None")], SPACE)


def test_stack_oof_rejects_incomplete_coverage():
    with pytest.raises(ContractError, match="coverage mismatch"):
        stack_oof([fold_part(["a", "b"], "f1")], SPACE, expected_records=["a", "b", "c"])


def test_stack_oof_refuses_parts_thresholded_under_different_policies():
    """The OOF matrix is a meta-learner's training input. Stitching a thresholded part to
    an unthresholded one would train P6.1 or P7 on rows scored under two rules."""
    import numpy as np
    import pytest

    from va.contract import PredictionSet, Provenance, Stage, stack_oof
    from va.labels import LabelSpace
    from va.policy import ANSWER_ALWAYS, ThresholdPolicy

    space = LabelSpace(
        id="t2", version="1", causes=("a", "b"), verified=True, source="synthetic fixture"
    )

    def part(ids, fold):
        return PredictionSet(
            record_ids=ids,
            probs=np.tile([0.3, 0.7], (len(ids), 1)),
            provenance=Provenance(
                model_id="m",
                model_version="1",
                label_space_id=space.id,
                label_space_hash=space.hash,
                stage=Stage.OOF,
                fold_id=fold,
            ),
        )

    thresholded = ThresholdPolicy().apply(part(("r0", "r1"), "f0"))
    answered = ANSWER_ALWAYS.apply(part(("r2", "r3"), "f1"))
    with pytest.raises(Exception, match="abstention policies"):
        stack_oof([thresholded, answered], space)

    # The same two parts under one policy stitch fine.
    both = [
        ThresholdPolicy().apply(part(("r0", "r1"), "f0")),
        ThresholdPolicy().apply(part(("r2", "r3"), "f1")),
    ]
    assert len(stack_oof(both, space)) == 4
