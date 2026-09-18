"""The shared selector: candidates drawn once, selection only on the folds it is given."""

from __future__ import annotations

import numpy as np
import pytest

import va.classifiers as classifiers
from va.classifiers import (
    FAMILIES,
    N_CANDIDATES,
    Candidate,
    SelectionError,
    draw_candidates,
    fit_model,
    fit_seed,
    select,
)

CAUSES = ("A", "B", "C", "D", "E")


class FakeEstimator:
    """Reads the cause from feature 0 (its label-space position) when ``quality`` is "good";
    predicts the same flat vector when it is "bad"; raises when it is "broken". Feature 1 is the
    row number, so tests can see which rows each fit used."""

    log: list = []

    def __init__(self, quality: str) -> None:
        self.quality = quality

    def fit(self, features, codes):
        if self.quality == "broken":
            raise RuntimeError("this candidate cannot fit")
        self.classes_ = np.unique(codes)
        self.code_of = {int(f): int(c) for f, c in zip(features[:, 0], codes, strict=True)}
        FakeEstimator.log.append(("fit", set(features[:, 1].astype(int))))
        return self

    def predict_proba(self, features):
        FakeEstimator.log.append(("score", set(features[:, 1].astype(int))))
        out = np.full((len(features), len(self.classes_)), 1.0 / len(self.classes_))
        if self.quality == "good":
            for i, f in enumerate(features[:, 0].astype(int)):
                if f in self.code_of:
                    out[i] = 0.0
                    out[i, list(self.classes_).index(self.code_of[f])] = 1.0
        return out


@pytest.fixture(autouse=True)
def fake_estimators(monkeypatch):
    FakeEstimator.log.clear()
    monkeypatch.setattr(
        classifiers, "build_estimator", lambda c, seed: FakeEstimator(c.settings()["quality"])
    )


def _candidate(family: str, quality: str, index: int = 0) -> Candidate:
    return Candidate(family, index, (("quality", quality),))


def _toy(n_per_cause: int = 6, causes=CAUSES[:3]):
    labels = [c for c in causes for _ in range(n_per_cause)]
    ids = tuple(f"r{i:02d}" for i in range(len(labels)))
    features = np.array([[CAUSES.index(c), i] for i, c in enumerate(labels)], dtype=float)
    folds = tuple(
        (
            tuple(r for k, r in enumerate(ids) if k % 3 != j),
            tuple(r for k, r in enumerate(ids) if k % 3 == j),
        )
        for j in range(3)
    )
    return features, labels, ids, folds


def test_candidates_are_drawn_once_from_the_search_seed():
    drawn = draw_candidates()
    assert drawn == draw_candidates()
    assert len(drawn) == len(FAMILIES) * N_CANDIDATES == 80
    assert [c.family for c in drawn[::N_CANDIDATES]] == list(FAMILIES)
    assert len({c.name for c in drawn}) == 80
    assert draw_candidates(seed=1) != drawn


def test_drawn_settings_stay_inside_their_ranges():
    for c in draw_candidates():
        s = c.settings()
        if c.family == "logistic":
            assert set(s) == {"C", "l1_ratio"}
            assert 1e-3 <= s["C"] <= 1e2 and 0.0 <= s["l1_ratio"] <= 1.0
        elif c.family == "random_forest":
            assert 200 <= s["n_estimators"] <= 1000 and 1 <= s["min_samples_leaf"] <= 10
            assert s["max_features"] in ("sqrt", "log2", 0.1, 0.3)
            assert s["max_depth"] in (None, 10, 20)
        elif c.family == "xgboost":
            assert 100 <= s["n_estimators"] <= 800 and 2 <= s["max_depth"] <= 8
            assert 0.01 <= s["learning_rate"] <= 0.3 and 0.5 <= s["min_child_weight"] <= 10
            assert 0.5 <= s["subsample"] <= 1 and 0.3 <= s["colsample_bytree"] <= 1
            assert 0.01 <= s["reg_lambda"] <= 10
        else:
            assert s["hidden_layer_sizes"] in ((64,), (128,), (256,), (128, 64))
            assert 1e-5 <= s["alpha"] <= 1e-1 and 1e-4 <= s["learning_rate_init"] <= 1e-2


def test_fit_seeds_depend_on_the_candidate_and_the_fold_only():
    a, b = draw_candidates()[:2]
    assert fit_seed(0, a, "fold-0") == fit_seed(0, a, "fold-0")
    assert len({fit_seed(0, a, "fold-0"), fit_seed(0, a, "fold-1"), fit_seed(0, b, "fold-0")}) == 3
    assert fit_seed(1, a, "fold-0") != fit_seed(0, a, "fold-0")


def test_the_candidate_with_the_highest_pooled_agreement_is_chosen():
    features, labels, ids, folds = _toy()
    bad, good = _candidate("logistic", "bad"), _candidate("random_forest", "good")
    selection = select(features, labels, ids, folds, CAUSES, candidates=[bad, good])
    assert selection.chosen == good
    assert selection.scores[good.name] == 1.0
    assert selection.scores[bad.name] < 1.0


def test_a_tie_goes_to_the_candidate_listed_first():
    features, labels, ids, folds = _toy()
    first, second = _candidate("xgboost", "good"), _candidate("logistic", "good")
    assert select(features, labels, ids, folds, CAUSES, candidates=[first, second]).chosen == first


def test_no_fit_sees_the_records_it_is_scored_on():
    features, labels, ids, folds = _toy()
    select(features, labels, ids, folds, CAUSES, candidates=[_candidate("logistic", "good")])
    fits = [rows for kind, rows in FakeEstimator.log if kind == "fit"]
    scores = [rows for kind, rows in FakeEstimator.log if kind == "score"]
    assert len(fits) == len(scores) == len(folds)
    for fitted, scored in zip(fits, scores, strict=True):
        assert not fitted & scored


def test_out_of_fold_probabilities_cover_every_record_on_the_label_space():
    features, labels, ids, folds = _toy()
    selection = select(features, labels, ids, folds, CAUSES, candidates=[_candidate("mlp", "good")])
    assert selection.oof.shape == (len(ids), len(CAUSES))
    assert np.allclose(selection.oof.sum(axis=1), 1.0)
    assert [CAUSES[i] for i in selection.oof.argmax(axis=1)] == labels
    assert np.all(selection.oof[:, CAUSES.index("D")] == 0.0)  # absent from every fit


class LuckyEstimator(FakeEstimator):
    """ "lucky" reads the cause only for rows whose number is a multiple of 3, which are exactly
    fold 0's score rows in ``_toy``; everywhere else it predicts the flat vector."""

    def predict_proba(self, features):
        out = np.full((len(features), len(self.classes_)), 1.0 / len(self.classes_))
        if self.quality == "lucky":
            for i, (f, row) in enumerate(features[:, :2].astype(int)):
                if row % 3 == 0 and f in self.code_of:
                    out[i] = 0.0
                    out[i, list(self.classes_).index(self.code_of[f])] = 1.0
        return out


def test_the_nested_out_of_fold_set_leaves_a_records_own_fold_out_of_the_choice(monkeypatch):
    monkeypatch.setattr(
        classifiers, "build_estimator", lambda c, seed: LuckyEstimator(c.settings()["quality"])
    )
    features, labels, ids, folds = _toy()
    flat, lucky = _candidate("logistic", "bad"), _candidate("random_forest", "lucky")
    selection = select(
        features, labels, ids, folds, CAUSES, candidates=[flat, lucky], nested_oof=True
    )
    fold_0 = [k for k in range(len(ids)) if k % 3 == 0]
    # Pooled over all folds, the candidate that is right only on fold 0 wins, and its
    # out-of-fold rows for fold 0 are perfect: the optimism.
    assert selection.chosen == lucky
    assert [CAUSES[i] for i in selection.oof[fold_0].argmax(axis=1)] == [labels[k] for k in fold_0]
    # Chosen without fold 0, the two candidates tie on the other folds and the first listed wins,
    # so fold 0 is scored by the flat candidate. Folds 1 and 2 still choose the lucky one.
    assert selection.oof_nested_choices == (flat.name, lucky.name, lucky.name)
    assert selection.oof_nested[fold_0][:, :3] == pytest.approx(1 / 3)
    assert np.allclose(selection.oof_nested.sum(axis=1), 1.0)


def test_the_nested_out_of_fold_set_costs_no_extra_fit():
    features, labels, ids, folds = _toy()
    candidates = [_candidate("logistic", "bad"), _candidate("random_forest", "good")]
    select(features, labels, ids, folds, CAUSES, candidates=candidates)
    plain = len(FakeEstimator.log)
    FakeEstimator.log.clear()
    select(features, labels, ids, folds, CAUSES, candidates=candidates, nested_oof=True)
    assert len(FakeEstimator.log) == plain == 2 * len(candidates) * len(folds)


def test_the_nested_out_of_fold_set_is_off_by_default_and_needs_two_folds():
    features, labels, ids, folds = _toy()
    candidate = _candidate("mlp", "good")
    plain = select(features, labels, ids, folds, CAUSES, candidates=[candidate])
    assert plain.oof_nested is None and plain.oof_nested_choices == ()
    one_fold = ((), tuple(ids))  # one fold that scores every record
    with pytest.raises(SelectionError, match="at least two selection folds"):
        select(features, labels, ids, (one_fold,), CAUSES, candidates=[candidate], nested_oof=True)


def test_a_failing_candidate_is_left_out_and_recorded():
    features, labels, ids, folds = _toy()
    broken, good = _candidate("logistic", "broken"), _candidate("mlp", "good")
    selection = select(features, labels, ids, folds, CAUSES, candidates=[broken, good])
    assert selection.chosen == good
    assert broken.name not in selection.scores
    assert "cannot fit" in selection.failures[broken.name]
    with pytest.raises(SelectionError, match="every candidate failed"):
        select(features, labels, ids, folds, CAUSES, candidates=[broken])


def _scored_twice(folds):
    """Fold 0 also scores fold 1's first score record, and no longer fits on it."""
    extra = folds[1][1][0]
    fit, score = folds[0]
    return ((tuple(r for r in fit if r != extra), (*score, extra)), *folds[1:])


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda folds: folds[:2], "exactly once"),
        (_scored_twice, "exactly once"),
        (lambda folds: ((folds[0][0] + folds[0][1][:1], folds[0][1]), *folds[1:]), "also fits on"),
        (lambda folds: ((("x",), folds[0][1]), *folds[1:]), "not given"),
    ],
    ids=["a record never scored", "a record scored twice", "fit and score overlap", "unknown id"],
)
def test_selection_folds_must_score_every_record_exactly_once(change, message):
    features, labels, ids, folds = _toy()
    with pytest.raises(SelectionError, match=message):
        select(features, labels, ids, change(folds), CAUSES, candidates=[_candidate("mlp", "good")])


def test_xgboost_is_refused_where_torch_is_loaded(monkeypatch):
    """XGBoost crashes beside torch, so the selector refuses it loudly instead of dying mid-run."""
    import sys
    import types

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    features, labels, ids, folds = _toy()
    xgboost, mlp = _candidate("xgboost", "good"), _candidate("mlp", "good")
    with pytest.raises(SelectionError, match="torch"):
        select(features, labels, ids, folds, CAUSES, candidates=[mlp, xgboost])
    with pytest.raises(SelectionError, match="torch"):
        fit_model(xgboost, features, labels, CAUSES, seed=0)
    assert select(features, labels, ids, folds, CAUSES, candidates=[mlp]).chosen == mlp


def test_a_fit_on_one_cause_always_predicts_it():
    model = fit_model(_candidate("logistic", "good"), np.zeros((3, 2)), ["B"] * 3, CAUSES, seed=0)
    probs = model.predict_proba(np.zeros((2, 2)))
    assert np.array_equal(probs, np.tile([0.0, 1.0, 0.0, 0.0, 0.0], (2, 1)))


@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_fits_and_predicts_over_the_label_space(monkeypatch, family):
    """With the real libraries: every family's first drawn candidate fits, and its probabilities
    are over the whole label space, 0 for causes the fit never saw."""
    pytest.importorskip("sklearn")
    if family == "xgboost":
        pytest.importorskip("xgboost")
    monkeypatch.undo()
    rng = np.random.default_rng(0)
    labels = ["A", "B", "C"] * 20
    features = rng.normal(size=(60, 6)) + np.repeat(np.eye(3), 20, axis=0).repeat(2, axis=1)
    candidate = next(c for c in draw_candidates() if c.family == family)
    model = fit_model(candidate, features, labels, CAUSES, seed=0)
    probs = model.predict_proba(features[:10])
    assert probs.shape == (10, len(CAUSES))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all(probs[:, 3:] == 0.0)
