"""Null pipelines, the plugin interface, and the guards that defend the A6/A7 boundary."""

from __future__ import annotations

import numpy as np
import pytest

from va.contract import PredictionSet, Provenance, Stage, validate
from va.labels import LabelSpace, get_label_space
from va.pipelines.base import (
    NARRATIVE,
    PREDICTIONS,
    STRUCTURED,
    Capabilities,
    Pipeline,
    PipelineError,
    reject_conventional,
    require_oof,
)
from va.pipelines.null import NullRandom, NullUniform

SPACE = LabelSpace(
    id="test4",
    version="1",
    causes=("Malaria", "Pneumonia", "Stroke", "TB"),
    verified=True,
    source="synthetic fixture",
)
RECORDS = [f"r{i:03d}" for i in range(50)]


# -- null pipelines --------------------------------------------------------------


def test_null_uniform_is_uniform_and_valid():
    pipeline = NullUniform(SPACE).fit(RECORDS)
    predictions = pipeline.predict(RECORDS, stage=Stage.DEV)
    validate(predictions, SPACE)
    assert np.allclose(predictions.probs, 1 / len(SPACE))
    assert predictions.provenance.model_id == "P0_null_uniform"


def test_null_random_is_valid_and_not_uniform():
    predictions = NullRandom(SPACE, seed=1).fit(RECORDS).predict(RECORDS, stage=Stage.DEV)
    validate(predictions, SPACE)
    assert not np.allclose(predictions.probs, 1 / len(SPACE))


def test_null_random_is_deterministic_per_seed():
    first = NullRandom(SPACE, seed=7).fit(RECORDS).predict(RECORDS, stage=Stage.DEV)
    second = NullRandom(SPACE, seed=7).fit(RECORDS).predict(RECORDS, stage=Stage.DEV)
    assert np.array_equal(first.probs, second.probs)


def test_null_random_differs_across_seeds():
    first = NullRandom(SPACE, seed=7).fit(RECORDS).predict(RECORDS, stage=Stage.DEV)
    second = NullRandom(SPACE, seed=8).fit(RECORDS).predict(RECORDS, stage=Stage.DEV)
    assert not np.array_equal(first.probs, second.probs)


def test_null_random_is_seeded_per_record_not_per_batch():
    """A record must get the same vector whichever fold or batch it arrives in."""
    pipeline = NullRandom(SPACE, seed=3).fit(RECORDS)
    whole = pipeline.predict(RECORDS, stage=Stage.DEV)
    subset = pipeline.predict(RECORDS[10:20], stage=Stage.DEV)
    assert np.array_equal(whole.probs[10:20], subset.probs)


def test_null_pipelines_accept_oof_stage_with_fold():
    predictions = NullUniform(SPACE).fit(RECORDS).predict(RECORDS, stage=Stage.OOF, fold_id="f1")
    validate(predictions, SPACE)
    assert predictions.provenance.fold_id == "f1"


def test_predict_before_fit_is_refused():
    class Trainable(NullUniform):
        capabilities = Capabilities(
            trains=True, is_conventional=False, consumes=frozenset({STRUCTURED})
        )

        def _fit(self, data, labels, context):
            return None

    with pytest.raises(PipelineError, match="before fit"):
        Trainable(SPACE).predict(RECORDS, stage=Stage.DEV)


def test_untrained_arm_refuses_labels():
    """P1/P2/P5 declare trains=False; handing them labels is a design error, not a no-op."""
    with pytest.raises(PipelineError, match="trains=False but was handed labels"):
        NullUniform(SPACE).fit(RECORDS, ["Malaria"] * len(RECORDS))


def test_shipped_label_space_round_trips():
    space = get_label_space("phmrc_adult_gs34")
    predictions = NullUniform(space).fit(RECORDS).predict(RECORDS, stage=Stage.DEV)
    validate(predictions, space)
    assert predictions.n_causes == len(space)


def test_shipped_label_space_is_internally_consistent():
    space = get_label_space("phmrc_adult_gs34")
    assert len(set(space.causes)) == len(space.causes)
    assert all(c.strip() for c in space.causes)
    assert len(space.hash) == 16


# -- capability declarations -----------------------------------------------------


def test_capabilities_reject_unknown_modality():
    with pytest.raises(ValueError, match="unknown input modality"):
        Capabilities(trains=True, is_conventional=False, consumes=frozenset({"audio"}))


def test_capabilities_reject_empty_consumes():
    with pytest.raises(ValueError, match="must consume something"):
        Capabilities(trains=True, is_conventional=False, consumes=frozenset())


# -- the A6/A7 boundary ----------------------------------------------------------


class FakeConventional(Pipeline):
    id = "P1_interva5"
    version = "5.0.0"
    capabilities = Capabilities(
        trains=False, is_conventional=True, consumes=frozenset({STRUCTURED})
    )

    def predict(self, data, *, stage, fold_id=None):  # pragma: no cover - not exercised
        raise NotImplementedError


class FakeLearned(Pipeline):
    id = "P4_1_frozen_embedding"
    version = "0.1.0"
    capabilities = Capabilities(trains=True, is_conventional=False, consumes=frozenset({NARRATIVE}))

    def _fit(self, data, labels, context):
        return None

    def predict(self, data, *, stage, fold_id=None):  # pragma: no cover - not exercised
        raise NotImplementedError


def test_fusion_rejects_conventional_inputs():
    """If P6.1 could take InterVA vectors, the primary A6 arm would silently become A7."""
    with pytest.raises(PipelineError, match="rejects conventional-algorithm inputs"):
        reject_conventional([FakeLearned(SPACE), FakeConventional(SPACE)], arm="A6")


def test_fusion_accepts_learned_inputs():
    reject_conventional([FakeLearned(SPACE)], arm="A6")


def test_meta_learner_refuses_in_fold_inputs():
    in_fold = PredictionSet(
        record_ids=["a"],
        probs=np.full((1, len(SPACE)), 0.25),
        provenance=Provenance(
            model_id="m",
            model_version="1",
            label_space_id=SPACE.id,
            label_space_hash=SPACE.hash,
            stage=Stage.DEV,
        ),
    )
    with pytest.raises(PipelineError, match="only train on out-of-fold"):
        require_oof([in_fold], consumer="P6_1")


def test_meta_learner_accepts_oof_inputs():
    oof = PredictionSet(
        record_ids=["a"],
        probs=np.full((1, len(SPACE)), 0.25),
        provenance=Provenance(
            model_id="m",
            model_version="1",
            label_space_id=SPACE.id,
            label_space_hash=SPACE.hash,
            stage=Stage.OOF,
            fold_id="f1",
        ),
    )
    require_oof([oof], consumer="P6_1")


def test_requires_oof_inputs_only_valid_for_meta_learners():
    with pytest.raises(ValueError, match="only means something for a meta-learner"):
        Capabilities(
            trains=True,
            is_conventional=False,
            consumes=frozenset({STRUCTURED}),
            requires_oof_inputs=True,
        )
    Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({PREDICTIONS}),
        requires_oof_inputs=True,
    )


def test_a_trained_arm_without_labels_is_refused():
    """`trains=True` is a claim the harness acts on: it is why P3-P7 need folds and P1/P2
    do not. An arm that declares it must be handed labels."""

    class Trained(Pipeline):
        id = "P_trained"
        version = "1.0.0"
        capabilities = Capabilities(
            trains=True, is_conventional=False, consumes=frozenset({STRUCTURED})
        )

        def predict(self, data, *, stage, fold_id=None):  # pragma: no cover - not reached
            raise AssertionError("predict should not be reached")

    with pytest.raises(PipelineError, match="given no labels"):
        Trained(SPACE).fit(RECORDS)


def test_a_trained_arm_must_implement_fit():
    class Incomplete(Pipeline):
        id = "P_incomplete"
        version = "1.0.0"
        capabilities = Capabilities(
            trains=True, is_conventional=False, consumes=frozenset({STRUCTURED})
        )

        def predict(self, data, *, stage, fold_id=None):  # pragma: no cover - not reached
            raise AssertionError("predict should not be reached")

    with pytest.raises(NotImplementedError, match="has no _fit"):
        Incomplete(SPACE).fit(RECORDS, ["Malaria"] * len(RECORDS))
