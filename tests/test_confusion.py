"""Confusion matrices: counts by true cause and assigned cause (va.metrics.confusion)."""

from __future__ import annotations

import numpy as np
import pytest

from va.contract import PredictionSet, Provenance, Stage
from va.labels import LabelSpace
from va.metrics.confusion import confusion_counts

SPACE = LabelSpace(id="tiny", version="1", causes=("A", "B", "C"), verified=True, source="test")


def predictions(probs):
    probs = np.asarray(probs, dtype=np.float64)
    return PredictionSet(
        record_ids=tuple(f"r{i}" for i in range(len(probs))),
        probs=probs,
        provenance=Provenance(
            model_id="test",
            model_version="1.0.0",
            label_space_id=SPACE.id,
            label_space_hash=SPACE.hash,
            stage=Stage.DEV,
        ),
    )


# r0: A assigned A; r1: A assigned B; r2: B assigned B; r3: C assigned A.
PROBS = [[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1], [0.5, 0.2, 0.3]]
TRUTH = {"r0": "A", "r1": "A", "r2": "B", "r3": "C"}


def test_rows_are_the_true_cause_and_columns_the_assigned_cause():
    assert confusion_counts(predictions(PROBS), TRUTH, SPACE, ["A", "B", "C"]) == [
        [1, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
    ]


def test_the_order_given_orders_both_rows_and_columns():
    assert confusion_counts(predictions(PROBS), TRUTH, SPACE, ["C", "A", "B"]) == [
        [0, 1, 0],
        [0, 1, 1],
        [0, 0, 1],
    ]


def test_the_diagonal_over_the_deaths_is_the_agreement_of_the_top_cause():
    counts = confusion_counts(predictions(PROBS), TRUTH, SPACE, ["A", "B", "C"])
    assert sum(counts[i][i] for i in range(3)) / sum(map(sum, counts)) == 0.5


def test_a_tie_goes_to_the_lower_index_as_the_top_cause_does():
    tied = predictions([[0.4, 0.4, 0.2]])
    assert confusion_counts(tied, {"r0": "B"}, SPACE, ["A", "B", "C"])[1] == [1, 0, 0]


@pytest.mark.parametrize("order", [["A", "B"], ["A", "B", "B"], ["A", "B", "D"]])
def test_an_order_that_is_not_the_label_space_is_refused(order):
    with pytest.raises(ValueError, match="exactly once"):
        confusion_counts(predictions(PROBS), TRUTH, SPACE, order)


def test_a_death_without_a_reference_cause_is_an_error_not_a_skipped_row():
    with pytest.raises(ValueError, match="r3"):
        confusion_counts(predictions(PROBS), {"r0": "A", "r1": "A", "r2": "B"}, SPACE, "ABC")
