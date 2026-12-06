"""The ``classifier`` adapter (P3 in a model package): shared helpers and the cases.

pytest does not collect this file by itself. ``tests/test_adapter_classifier.py`` imports the
helpers and runs the XGBoost cases in the main process. It runs this file in a child process for
the families stored through skops, because importing skops loads torch wherever torch is
installed, and no XGBoost fit may follow in that process (``va/classifiers.py``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from twin_fixture import HEADER, write_data_file
from va.adapters import classifier
from va.classifiers import Candidate
from va.contract import Stage
from va.folds import FoldConfig, build_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.package import Column, InputFile, load_package, write_package
from va.pipelines.base import SELECTION_FOLDS, FitContext
from va.pipelines.p3_structured import StructuredSupervised

SPACE = get_label_space("rakai_study34")
XGBOOST = Candidate("xgboost", 0, (("n_estimators", 5),))
FOREST = Candidate("random_forest", 0, (("n_estimators", 5),))


def main_input(header=HEADER) -> InputFile:
    types = {"sid": "id", "physician_reviewed": "label", "physician_cause": "label"}
    return InputFile(
        id="main",
        template="main_template.csv",
        description="twin layout",
        columns=tuple(Column(name, types.get(name, "text")) for name in header),
    )


def fit(tmp: Path, candidate: Candidate):
    data = write_data_file(tmp / "training.csv")
    dataset = load_dataset(data, SPACE)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    folds = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
    train = tuple(r.record_id for r in folds.rows if not r.holdout)
    selection = tuple((folds.outer_train(k), folds.outer_test(k)) for k in range(3))
    arm = StructuredSupervised(SPACE, candidates=(candidate,))
    context = FitContext(fold_id="final", extras={SELECTION_FOLDS: selection})
    arm.fit(dataset.subset(train), [dataset.truth[r] for r in train], context=context)
    return arm, dataset, data


def package_of(arm, dataset, folder: Path, *, header=HEADER):
    folder.mkdir(parents=True)
    component = classifier.write_p3(arm, dataset.questions, folder, "p3")
    return write_package(
        folder,
        name="p3-test",
        pipeline="P3",
        label_space=SPACE,
        inputs=(main_input(header),),
        components=(component,),
        final="p3",
        abstention={"rule": "anchor-0.4", "threshold": 0.4},
        card={},
        requirements={"internet": False, "gpu": False},
        provenance={"run": "test"},
    )


def test_a_forest_saved_through_skops_predicts_what_the_fitted_arm_predicts(tmp_path):
    arm, dataset, data = fit(tmp_path, FOREST)
    package_of(arm, dataset, tmp_path / "package")
    package = load_package(tmp_path / "package")
    component = package.component("p3")
    assert component.settings["estimator_kind"] == "skops"
    unlabelled = load_dataset(data, SPACE, for_inference=True)
    got = classifier.predict(package, component, unlabelled)
    want = arm.predict(unlabelled, stage=Stage.PREDICT)
    assert got.record_ids == want.record_ids
    assert np.array_equal(got.probs, want.probs)


def test_a_skops_file_with_an_untrusted_type_is_refused(tmp_path, monkeypatch):
    import skops.io as sio

    arm, dataset, data = fit(tmp_path, FOREST)
    package = package_of(arm, dataset, tmp_path / "package")
    monkeypatch.setattr(sio, "get_untrusted_types", lambda **_: ["builtins.eval"])
    with pytest.raises(Exception, match="not trusted"):
        classifier.predict(package, package.component("p3"), load_dataset(data, SPACE))
