"""Prediction sets on disk: outside the repository, written once, read back exactly."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from twin_fixture import write_data_file
from va.contract import ContractError
from va.cv import run_arm
from va.folds import FoldConfig, build_folds
from va.ingest import load_dataset
from va.labels import LabelSpace, get_label_space
from va.paths import REPO_ROOT, InsideRepositoryError
from va.pipelines.null import NullRandom
from va.store import StoreError, find_arm_runs, load_arm_run, save_arm_run

SPACE = get_label_space("rakai_study34")


@pytest.fixture
def run(tmp_path):
    dataset = load_dataset(write_data_file(tmp_path / "data.csv"), SPACE)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    assignment = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
    return run_arm(lambda: NullRandom(SPACE, seed=3), dataset, assignment)


def test_an_arm_run_reads_back_exactly(run, tmp_path):
    directory = save_arm_run(run, tmp_path / "results")
    back = load_arm_run(directory, SPACE)
    assert (back.model_id, back.fold_scheme_hash) == (run.model_id, run.fold_scheme_hash)
    for saved, loaded in zip(run.sets(), back.sets(), strict=True):
        assert saved.record_ids == loaded.record_ids
        assert np.array_equal(saved.probs, loaded.probs)
        assert np.array_equal(saved.abstain, loaded.abstain)
        assert saved.provenance == loaded.provenance


def test_stored_runs_are_found_by_fold_scheme(run, tmp_path):
    directory = save_arm_run(run, tmp_path / "results")
    assert find_arm_runs(tmp_path / "results", run.fold_scheme_hash) == {run.model_id: directory}
    assert find_arm_runs(tmp_path / "results", "another-scheme") == {}


def test_the_store_refuses_a_folder_inside_the_repository(run):
    target = REPO_ROOT / "results" / "test-store-must-not-write-here"
    with pytest.raises(InsideRepositoryError):
        save_arm_run(run, target)
    assert not target.exists()


def test_a_stored_run_is_not_overwritten_unless_asked(run, tmp_path):
    save_arm_run(run, tmp_path / "results")
    with pytest.raises(StoreError, match="already"):
        save_arm_run(run, tmp_path / "results")
    save_arm_run(run, tmp_path / "results", overwrite=True)


def test_reading_under_another_cause_order_is_refused(run, tmp_path):
    directory = save_arm_run(run, tmp_path / "results")
    reordered = LabelSpace(
        id=SPACE.id,
        version="reordered",
        causes=tuple(reversed(SPACE.causes)),
        verified=False,
        source="test",
    )
    with pytest.raises(ContractError, match="hash mismatch"):
        load_arm_run(directory, reordered)


def test_a_model_id_that_is_not_a_safe_folder_name_is_refused(run, tmp_path):
    with pytest.raises(StoreError, match="path segment"):
        save_arm_run(replace(run, model_id="../escape"), tmp_path / "results")
