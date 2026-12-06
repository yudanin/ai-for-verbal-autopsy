"""Saved P3 inference: no refitting, no holdout leakage, and an exact feature schema."""

from __future__ import annotations

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from twin_fixture import HEADER, rows, write_data_file
from va.classifiers import Candidate
from va.cli import main
from va.contract import Stage
from va.deployment import ArtifactError, export_p3, fit_p3, load_p3, predict_p3
from va.folds import FoldConfig, build_folds, write_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.paths import REPO_ROOT
from va.pipelines.base import SELECTION_FOLDS, FitContext
from va.pipelines.p3_structured import StructuredSupervised

pytest.importorskip("skops")
SPACE = get_label_space("rakai_study34")
CANDIDATES = (Candidate("random_forest", 0, (("n_estimators", 5),)),)


@pytest.fixture
def fitted(tmp_path):
    data = write_data_file(tmp_path / "training.csv")
    dataset = load_dataset(data, SPACE)
    ids = dataset.labelled_ids
    assignment = build_folds(
        ids,
        [dataset.truth[r] for r in ids],
        config=FoldConfig(
            n_outer=3,
            n_inner=2,
            holdout_fraction=0.2,
            label_space=SPACE.id,
        ),
    )
    train = tuple(r.record_id for r in assignment.rows if not r.holdout)
    context = FitContext(
        fold_id="deployment-fit",
        extras={
            SELECTION_FOLDS: tuple(
                (assignment.outer_train(k), assignment.outer_test(k)) for k in range(3)
            )
        },
    )
    arm = StructuredSupervised(SPACE, candidates=CANDIDATES)
    arm.fit(dataset.subset(train), [dataset.truth[r] for r in train], context=context)
    out = export_p3(arm, dataset.questions, tmp_path / "model")
    return arm, out, dataset, data, assignment


def test_round_trip_preserves_probabilities_feature_mask_and_no_training_rows(fitted):
    arm, out, dataset, *_ = fitted
    restored, metadata = load_p3(out)
    original = arm.predict(dataset, stage=Stage.PREDICT)
    reread = restored.predict(dataset, stage=Stage.PREDICT)
    assert np.allclose(original.probs, reread.probs)
    assert np.array_equal(restored.keep, arm.keep)
    assert restored._oof is None
    content = (out / "model.json").read_text()
    for rid in dataset.record_ids:
        assert rid not in content
    assert "narrative for record" not in content
    assert metadata["label_space_hash"] == SPACE.hash


def test_predict_accepts_unlabelled_input_and_never_calls_fit(fitted, tmp_path, monkeypatch):
    arm, model, dataset, *_ = fitted
    records = rows(n_per_cause=2, n_undetermined=0, n_unreviewed=0)
    header = tuple(c for c in HEADER if c not in ("physician_cause", "physician_reviewed"))
    data = write_data_file(tmp_path / "unlabelled.csv", records=records, header=header)

    def forbidden(*a, **kw):
        raise AssertionError("prediction must not refit")

    monkeypatch.setattr(StructuredSupervised, "fit", forbidden)
    output = predict_p3(model, data, tmp_path / "predicted", explain=True)
    with (output / "predictions.csv").open() as handle:
        predictions = list(csv.DictReader(handle))
    assert len(predictions) == 6
    assert "output_summary" in predictions[0]
    assert predictions[0]["predicted_cause"] in SPACE.causes
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["refitted"] is False
    assert manifest["policy"] == "anchor-0.4"
    assert manifest["label_space_verified"] == SPACE.verified


def test_inference_ignores_supplied_reference_labels(fitted, tmp_path):
    _, model, _, _, _ = fitted
    records = rows(n_per_cause=1, n_undetermined=0, n_unreviewed=0)
    for row in records:
        row["physician_cause"] = "NOT A VALID REFERENCE LABEL"
        row["physician_reviewed"] = "anything"
    data = write_data_file(tmp_path / "input.csv", records=records)
    dataset = load_dataset(data, SPACE, for_inference=True)
    assert not dataset.truth
    assert len(dataset.unreviewed_ids) == 3
    predict_p3(model, data, tmp_path / "predictions")
    with pytest.raises(ValueError):
        load_dataset(data, SPACE)  # training validation was not weakened


def test_schema_change_extra_column_or_reordering_is_rejected(fitted, tmp_path):
    _, model, *_ = fitted
    header = list(HEADER)
    i, j = header.index("3E100"), header.index("3E200")
    header[i], header[j] = header[j], header[i]
    data = write_data_file(tmp_path / "changed.csv", header=tuple(header))
    with pytest.raises(ArtifactError, match="question columns/order"):
        predict_p3(model, data, tmp_path / "predictions")
    assert not (tmp_path / "predictions").exists()


def test_model_modification_and_version_mismatch_are_rejected(fitted):
    _, model, *_ = fitted
    path = model / "estimator.skops"
    original = path.read_bytes()
    path.write_bytes(original + b"modified")
    with pytest.raises(ArtifactError, match="hash mismatch"):
        load_p3(model)
    path.write_bytes(original)
    meta = json.loads((model / "model.json").read_text())
    meta["versions"]["scikit-learn"] = "0.0"
    (model / "model.json").write_text(json.dumps(meta))
    with pytest.raises(ArtifactError, match="dependency versions"):
        load_p3(model)


def test_load_rejects_untrusted_types_even_with_correct_file_hash(fitted, monkeypatch):
    import skops.io as sio

    _, model, *_ = fitted
    monkeypatch.setattr(sio, "get_untrusted_types", lambda **kwargs: ["arbitrary.Code"])
    with pytest.raises(ArtifactError, match="untrusted estimator types"):
        load_p3(model)


def test_no_answer_input_uses_stored_training_prior(fitted):
    _, model, dataset, *_ = fitted
    arm, _ = load_p3(model)
    record = replace(dataset.records[0], answers=tuple("" for _ in dataset.questions))
    no_answers = replace(dataset, records=(record,))
    probs = arm.predict(no_answers, stage=Stage.PREDICT).probs
    assert probs[0] == pytest.approx(arm.prior)


def test_fit_export_excludes_holdout_and_cli_predicts(fitted, tmp_path, monkeypatch):
    import va.pipelines.p3_structured as p3

    _, _, dataset, data, assignment = fitted
    monkeypatch.setattr(p3, "draw_candidates", lambda **kw: CANDIDATES)
    folds = tmp_path / "folds_v1.csv"
    write_folds(assignment, folds)
    output = fit_p3(data, SPACE.id, folds, tmp_path / "fitted")
    metadata = json.loads((output / "model.json").read_text())
    assert metadata["training"]["holdout_excluded"] is True
    assert metadata["training"]["training_records"] == (
        len(dataset.labelled_ids) - len(assignment.holdout_ids)
    )
    assert (
        main(
            [
                "predict",
                "--model",
                str(output),
                "--data",
                str(data),
                "--out",
                str(tmp_path / "output"),
            ]
        )
        == 0
    )


def test_record_level_output_inside_repository_is_rejected(fitted, tmp_path):
    _, model, _, data, _ = fitted
    with pytest.raises(ValueError, match="inside the repository"):
        predict_p3(model, data, REPO_ROOT / "private-predictions")


def test_existing_output_is_not_overwritten(fitted, tmp_path):
    _, model, _, data, _ = fitted
    out = tmp_path / "output"
    predict_p3(model, data, out)
    original = (out / "predictions.csv").read_bytes()
    with pytest.raises(ArtifactError, match="already exists"):
        predict_p3(model, data, out)
    assert (out / "predictions.csv").read_bytes() == original


def test_saved_model_runs_in_a_fresh_python_process(fitted, tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    _, model, _, data, _ = fitted
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    output = tmp_path / "fresh-process"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "va.cli",
            "predict",
            "--model",
            str(model),
            "--data",
            str(data),
            "--out",
            str(output),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert (output / "predictions.csv").exists()


def test_no_answer_batch_abstains_under_shared_policy(fitted, tmp_path):
    _, model, *_ = fitted
    records = rows(n_per_cause=1, n_undetermined=0, n_unreviewed=0)
    for record in records:
        for question in ("3E100", "3E200", "3E300"):
            record[question] = ""
    data = write_data_file(tmp_path / "no-answers.csv", records=records)
    output = predict_p3(model, data, tmp_path / "abstentions")
    with (output / "predictions.csv").open() as handle:
        predictions = list(csv.DictReader(handle))
    assert all(p["abstain"] == "1" and p["predicted_cause"] == "Undetermined" for p in predictions)
