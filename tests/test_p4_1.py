"""P4.1 through the harness: selection on the runner's folds, its own out-of-fold set, and the
training cause frequencies for records with no narrative."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

import va.classifiers as classifiers
from twin_fixture import CAUSES, rows, write_data_file
from va.classifiers import Candidate
from va.cv import pool_outer, run_arm
from va.embeddings import EmbedderSpec, EmbeddingCache
from va.folds import FoldConfig, build_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.pipelines.base import FitContext, PipelineError
from va.pipelines.p4_1_embedding import FrozenEmbeddingClassifier
from va.policy import ANSWER_ALWAYS

SPACE = get_label_space("rakai_study34")

#: A candidate that reads the cause from the embedding, listed after one that cannot.
CANDIDATES = (
    Candidate("logistic", 0, (("quality", "bad"),)),
    Candidate("random_forest", 0, (("quality", "good"),)),
)


class KeywordEmbedder:
    """A stand-in for e5: marks which of the fixture's causes a narrative names."""

    spec = EmbedderSpec(revision="test-keywords", dimension=len(CAUSES))

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def encode(self, texts):
        self.embedded.extend(texts)
        vectors = np.zeros((len(texts), len(CAUSES)), dtype=np.float32)
        for i, text in enumerate(texts):
            for j, cause in enumerate(CAUSES):
                if cause in text:
                    vectors[i, j] = 1.0
        return vectors


class OneHotEstimator:
    """A stand-in for a classifier family: "good" predicts the cause whose feature is set, "bad"
    predicts the same flat vector for every record."""

    fits = 0

    def __init__(self, candidate: Candidate) -> None:
        self.good = candidate.settings()["quality"] == "good"

    def fit(self, features, codes):
        OneHotEstimator.fits += 1
        self.classes_ = np.unique(codes)
        self.code_of = {int(f): int(c) for f, c in zip(features.argmax(axis=1), codes, strict=True)}
        return self

    def predict_proba(self, features):
        out = np.full((len(features), len(self.classes_)), 1.0 / len(self.classes_))
        if self.good:
            for i, feature in enumerate(features.argmax(axis=1)):
                if int(feature) in self.code_of:
                    out[i] = 0.0
                    out[i, list(self.classes_).index(self.code_of[int(feature)])] = 1.0
        return out


@pytest.fixture(autouse=True)
def fake_families(monkeypatch):
    OneHotEstimator.fits = 0
    monkeypatch.setattr(classifiers, "build_estimator", lambda c, seed: OneHotEstimator(c))


@pytest.fixture
def dataset(tmp_path):
    records = rows()
    for record in records:
        if record["narrative"] and record["physician_cause"] in CAUSES:
            record["narrative"] = f"the family said the death was from {record['physician_cause']}"
    return load_dataset(write_data_file(tmp_path / "data.csv", records), SPACE)


@pytest.fixture
def assignment(dataset):
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    return build_folds(ids, [dataset.truth[r] for r in ids], config=config)


def _maker(tmp_path, embedder=None, made=None, **kwargs):
    embedder = embedder or KeywordEmbedder()
    cache = EmbeddingCache(tmp_path / "cache")

    def make():
        arm = FrozenEmbeddingClassifier(
            SPACE, embedder=embedder, cache=cache, candidates=CANDIDATES, **kwargs
        )
        if made is not None:
            made.append(arm)
        return arm

    return make


def _frequencies(dataset, ids):
    counts = Counter(dataset.truth[r] for r in ids)
    return np.array([counts.get(c, 0) for c in SPACE.causes], dtype=float) / len(ids)


def _without_narrative(dataset, ids):
    return {r for r, n in zip(ids, dataset.subset(ids).narratives(), strict=True) if n is None}


def test_p4_1_selects_inside_each_fit_and_offers_its_own_out_of_fold_set(
    tmp_path, dataset, assignment
):
    made: list = []
    run = run_arm(_maker(tmp_path, made=made), dataset, assignment)
    n_outer = assignment.config.n_outer
    assert len(made) == n_outer + 1  # nothing is refit for the out-of-fold sets
    assert [arm.fold_id for arm in made] == [f"outer-{k}" for k in range(n_outer)] + [
        "holdout-model"
    ]
    assert all(arm.selection_summary()["chosen"]["name"] == "random_forest-00" for arm in made)
    summary = made[0].selection_summary()
    assert set(summary["seconds"]) == {"selection", "refit"}
    assert summary["selection_fits"] == len(made[0].candidates) * assignment.config.n_inner
    assert made[-1].selection_summary()["selection_fits"] == (
        len(made[-1].candidates) * assignment.config.n_outer
    )

    pooled = ANSWER_ALWAYS.apply(pool_outer(run.outer, SPACE))
    silent = _without_narrative(dataset, pooled.record_ids)
    predicted = dict(zip(pooled.record_ids, pooled.top_cause(SPACE), strict=True))
    narrated = [r for r in pooled.record_ids if r not in silent]
    assert narrated and all(predicted[r] == dataset.truth[r] for r in narrated)


def test_a_record_without_a_narrative_gets_its_fits_training_cause_frequencies(
    tmp_path, dataset, assignment
):
    run = run_arm(_maker(tmp_path), dataset, assignment)
    checked = 0
    for k, outer in enumerate(run.outer):
        expected = _frequencies(dataset, assignment.outer_train(k))
        silent = _without_narrative(dataset, outer.record_ids)
        for i, r in enumerate(outer.record_ids):
            if r in silent:
                assert np.allclose(outer.probs[i], expected)
                checked += 1
    assert checked


def test_in_the_out_of_fold_set_it_gets_the_frequencies_of_the_fold_that_scored_it(
    tmp_path, dataset, assignment
):
    run = run_arm(_maker(tmp_path), dataset, assignment)
    checked = 0
    for k, oof in enumerate(run.oof):
        row = {r: i for i, r in enumerate(oof.record_ids)}
        for j in range(assignment.config.n_inner):
            expected = _frequencies(dataset, assignment.inner_train(k, j))
            for r in _without_narrative(dataset, assignment.inner_test(k, j)):
                assert np.allclose(oof.probs[row[r]], expected)
                checked += 1
    assert checked


def test_each_distinct_narrative_is_embedded_once_across_every_fit(tmp_path, dataset, assignment):
    embedder = KeywordEmbedder()
    run_arm(_maker(tmp_path, embedder=embedder), dataset, assignment)
    assert sorted(embedder.embedded) == sorted(
        {n for n in dataset.subset(dataset.labelled_ids).narratives() if n}
    )


def test_the_fit_needs_selection_folds(tmp_path, dataset):
    arm = _maker(tmp_path)()
    ids = dataset.labelled_ids[:10]
    with pytest.raises(PipelineError, match="selection folds"):
        arm.fit(dataset.subset(ids), [dataset.truth[r] for r in ids], context=FitContext("outer-0"))


def test_the_config_hash_covers_the_candidates_and_the_embedder(tmp_path):
    cache = EmbeddingCache(tmp_path / "cache")

    class OtherRevision(KeywordEmbedder):
        spec = EmbedderSpec(revision="another-revision", dimension=len(CAUSES))

    def arm(embedder, candidates):
        return FrozenEmbeddingClassifier(
            SPACE, embedder=embedder, cache=cache, candidates=candidates
        )

    base = arm(KeywordEmbedder(), CANDIDATES)
    assert base.config_hash == arm(KeywordEmbedder(), CANDIDATES).config_hash
    assert base.config_hash != arm(KeywordEmbedder(), CANDIDATES[:1]).config_hash
    assert base.config_hash != arm(OtherRevision(), CANDIDATES).config_hash
    default = FrozenEmbeddingClassifier(SPACE, embedder=KeywordEmbedder(), cache=cache)
    assert len(default.config()["candidates"]) == 80
    assert default.config()["no_narrative"] == "training-cause-frequencies"


def test_va_run_p4_1_stores_the_run_and_each_fits_pick(tmp_path, monkeypatch, capsys):
    import json

    import va.embeddings
    import va.pipelines.p4_1_embedding as p4_1
    from va.cli import main

    monkeypatch.setattr(va.embeddings, "E5Embedder", KeywordEmbedder)
    monkeypatch.setattr(p4_1, "draw_candidates", lambda seed=0: CANDIDATES)
    records = rows()
    for record in records:
        if record["narrative"] and record["physician_cause"] in CAUSES:
            record["narrative"] = f"the family said the death was from {record['physician_cause']}"
    data = write_data_file(tmp_path / "data.csv", records)
    folds = tmp_path / "folds" / "folds_v1.csv"
    build = ["folds", "build", "--data", str(data), "--label-space", SPACE.id, "--out", str(folds)]
    assert main(build) == 0
    capsys.readouterr()
    labelled = [r for r in records if r["narrative"] and r["physician_cause"] in CAUSES]
    EmbeddingCache(tmp_path / "cache").vectors(
        [r["narrative"] for r in labelled], KeywordEmbedder()
    )
    common = ["--data", str(data), "--label-space", SPACE.id, "--folds", str(folds)]
    results = ["--results", str(tmp_path / "results")]
    assert main(["run", "p4.1", *common, *results, "--cache", str(tmp_path / "cache")]) == 0
    printed = capsys.readouterr().out
    assert "outer-0: chose random_forest-00" in printed
    assert "holdout-model: chose random_forest-00" in printed
    [log_path] = (tmp_path / "results").glob("P4.1/*/*/selection.json")
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert [fit["fold_id"] for fit in log["fits"]] == [f"outer-{k}" for k in range(5)] + [
        "holdout-model"
    ]
    assert log["config"]["no_narrative"] == "training-cause-frequencies"
    first = log["fits"][0]
    assert set(first["scores"]) == {"logistic-00", "random_forest-00"}
    assert {f: b["name"] for f, b in first["best_by_family"].items()} == {
        "logistic": "logistic-00",
        "random_forest": "random_forest-00",
    }
    assert first["best_by_family"]["random_forest"]["agreement"] == first["chosen_agreement"]
    assert main(["score", *common, *results]) == 0
    assert "P4.1 [outer] policy=answer-always" in capsys.readouterr().out


def _labelled_twin(tmp_path):
    records = rows()
    for record in records:
        if record["narrative"] and record["physician_cause"] in CAUSES:
            record["narrative"] = f"the family said the death was from {record['physician_cause']}"
    data = write_data_file(tmp_path / "data.csv", records)
    labelled = [r for r in records if r["narrative"] and r["physician_cause"] in CAUSES]
    return data, [r["narrative"] for r in labelled]


def test_va_embed_narratives_fills_the_cache(tmp_path, monkeypatch, capsys):
    import va.embeddings
    from va.cli import main

    monkeypatch.setattr(va.embeddings, "E5Embedder", KeywordEmbedder)
    data, narratives = _labelled_twin(tmp_path)
    cache = tmp_path / "cache"
    args = ["embed", "narratives", "--data", str(data), "--label-space", SPACE.id]
    assert main([*args, "--cache", str(cache)]) == 0
    assert EmbeddingCache(cache).missing(narratives, KeywordEmbedder.spec) == []
    assert "embedded 3 new narratives" in capsys.readouterr().out


def test_va_run_p4_1_embeds_missing_narratives_in_a_separate_process(tmp_path, monkeypatch, capsys):
    import subprocess

    import va.cli
    import va.embeddings
    import va.pipelines.p4_1_embedding as p4_1

    monkeypatch.setattr(va.embeddings, "E5Embedder", KeywordEmbedder)
    monkeypatch.setattr(p4_1, "draw_candidates", lambda seed=0: CANDIDATES)
    data, narratives = _labelled_twin(tmp_path)
    calls = []

    def child(command, **kwargs):
        calls.append(command)
        cache = va.embeddings.EmbeddingCache(command[command.index("--cache") + 1])
        cache.vectors(narratives, KeywordEmbedder())
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(va.cli.subprocess, "run", child)
    folds = tmp_path / "folds" / "folds_v1.csv"
    common = ["--data", str(data), "--label-space", SPACE.id]
    assert va.cli.main(["folds", "build", *common, "--out", str(folds)]) == 0
    run = ["run", "p4.1", *common, "--folds", str(folds), "--results", str(tmp_path / "results")]
    assert va.cli.main([*run, "--cache", str(tmp_path / "cache")]) == 0
    assert len(calls) == 1
    assert calls[0][1:5] == ["-m", "va.cli", "embed", "narratives"]
