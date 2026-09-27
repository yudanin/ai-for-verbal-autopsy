"""The coded responses as indicators, and the two numbers that explain a fit."""

from __future__ import annotations

import numpy as np
import pytest

from twin_fixture import QUESTIONS, rows, write_data_file
from va.explain import GroupImportance, mcfadden_r2, permutation_importance, top_groups
from va.features import STATES, encode_answers, informative_columns
from va.ingest import load_dataset
from va.labels import get_label_space

SPACE = get_label_space("rakai_study34")


@pytest.fixture
def dataset(tmp_path):
    return load_dataset(write_data_file(tmp_path / "data.csv"), SPACE)


def test_each_question_becomes_three_indicators_and_empty_is_all_three_zero(tmp_path):
    records = rows()
    records[0][QUESTIONS[0]] = "yes"
    records[1][QUESTIONS[0]] = "dk"
    records[2][QUESTIONS[0]] = ""
    records[3][QUESTIONS[0]] = "ref"
    data = load_dataset(write_data_file(tmp_path / "data.csv", records), SPACE)
    matrix = encode_answers(data)
    columns = matrix.groups[QUESTIONS[0]]
    assert len(columns) == len(STATES) == 3
    assert [matrix.columns[c] for c in columns] == [f"{QUESTIONS[0]}={s}" for s in STATES]
    assert list(matrix.values[0, columns]) == [1.0, 0.0, 0.0]  # yes
    assert list(matrix.values[1, columns]) == [0.0, 0.0, 1.0]  # dk is asked-but-unknown
    assert list(matrix.values[2, columns]) == [0.0, 0.0, 0.0]  # empty says nothing
    assert list(matrix.values[3, columns]) == [0.0, 0.0, 1.0]  # ref, likewise


def test_sex_and_age_are_columns_but_not_questions(dataset):
    matrix = encode_answers(dataset)
    assert "sex" in matrix.groups and "age" in matrix.groups
    assert [matrix.columns[c] for c in matrix.groups["sex"]] == ["sex=female", "sex=male"]
    assert [matrix.columns[c] for c in matrix.groups["age"]] == [
        "age=15-29",
        "age=30-49",
        "age=50+",
    ]
    # A record that only has sex and age has answered nothing.
    assert set(matrix.question_columns).isdisjoint(matrix.groups["sex"] + matrix.groups["age"])
    assert len(matrix.question_columns) == len(dataset.questions) * len(STATES)
    assert "site" not in matrix.groups and "year" not in matrix.groups


def test_a_column_that_never_varies_is_not_informative():
    values = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    assert list(informative_columns(values)) == [False, True, True]


def test_permuting_moves_a_group_together_and_finds_the_group_a_model_uses():
    # Two groups of two columns; the model reads only the first.
    values = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]] * 6)
    groups = {"used": (0, 1), "ignored": (2, 3)}

    def predict(matrix: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(matrix), 2))
        probs[:, 0] = matrix[:, 0]
        probs[:, 1] = matrix[:, 1]
        return probs + 0.01

    truth = np.argmax(predict(values), axis=1)

    def score(probs: np.ndarray) -> float:
        return float((np.argmax(probs, axis=1) == truth).mean())

    baseline, importances = permutation_importance(values, groups, predict, score, repeats=3)
    by_group = {item.group: item for item in importances}
    assert baseline == 1.0
    assert by_group["used"].mean > 0.1
    assert by_group["ignored"].mean == 0.0
    assert len(by_group["used"].drops) == 3


def test_a_shuffled_group_keeps_only_states_that_could_occur():
    values = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    seen: list[np.ndarray] = []

    def predict(matrix: np.ndarray) -> np.ndarray:
        seen.append(matrix.copy())
        return np.tile([0.5, 0.5], (len(matrix), 1))

    permutation_importance(values, {"pair": (0, 1)}, predict, lambda p: 0.0, repeats=4)
    rows_seen = {tuple(row) for matrix in seen for row in matrix}
    assert rows_seen <= {(1.0, 0.0), (0.0, 1.0)}  # never (1, 1) or (0, 0)


def test_top_groups_puts_the_largest_mean_first():
    items = [
        GroupImportance("small", (0.01, 0.01)),
        GroupImportance("large", (0.30, 0.20)),
        GroupImportance("middle", (0.10, 0.10)),
    ]
    assert [item.group for item in top_groups(items, limit=2)] == ["large", "middle"]
    assert top_groups(items)[0].spread == pytest.approx(0.05)


def test_pseudo_r2_is_zero_at_the_prior_high_when_perfect_and_negative_when_worse():
    prior = np.array([0.5, 0.5])
    truth = [0, 1, 0, 1]
    at_prior = np.tile(prior, (4, 1))
    assert mcfadden_r2(at_prior, truth, prior).value == pytest.approx(0.0)
    perfect = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    assert mcfadden_r2(perfect, truth, prior).value > 0.99  # smoothing keeps it just under 1
    backwards = np.array([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9], [0.9, 0.1]])
    assert mcfadden_r2(backwards, truth, prior).value < 0.0


def test_a_hard_zero_no_longer_decides_the_pseudo_r2():
    """At the old 1e-12 floor one impossible record cost -27.6 of log-likelihood and set the
    score. Smoothing both sides bounds that cost and reports how often it was needed."""
    prior = np.full(34, 1 / 34)
    truth = [0] * 20
    good = np.zeros((20, 34))
    good[:, 0] = 1.0
    with_one_zero = good.copy()
    with_one_zero[0] = 0.0
    with_one_zero[0, 1] = 1.0  # that record's true cause gets exactly 0
    whole = mcfadden_r2(good, truth, prior)
    holed = mcfadden_r2(with_one_zero, truth, prior)
    assert whole.records_without_probability == 0
    assert holed.records_without_probability == 1
    # One impossible record in twenty costs some of the score, but does not decide it.
    assert holed.value > 0.5
    assert whole.value - holed.value < 0.35


def test_a_cause_missing_from_the_training_fold_is_counted_not_floored():
    prior = np.array([0.5, 0.5, 0.0])  # the third cause never appears in training
    truth = [2, 0]
    probabilities = np.array([[0.1, 0.1, 0.8], [0.9, 0.05, 0.05]])
    result = mcfadden_r2(probabilities, truth, prior)
    assert result.records_missing_from_prior == 1
    assert np.isfinite(result.value)
    assert result.as_dict()["pseudo_r2_smoothing"] == result.smoothing


def test_pseudo_r2_needs_a_record():
    with pytest.raises(ValueError, match="at least one record"):
        mcfadden_r2(np.zeros((0, 2)), [], [0.5, 0.5])
