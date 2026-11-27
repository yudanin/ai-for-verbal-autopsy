"""The ``classifier`` adapter: P3 saved in a model package, checked on load, used without refitting.

XGBoost cases run here. The skops cases (``tests/classifier_cases.py``) run in a child process,
because importing skops loads torch wherever torch is installed (see that file).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

from classifier_cases import HEADER, SPACE, XGBOOST, fit, package_of
from twin_fixture import rows, write_data_file
from va.adapters import classifier
from va.contract import Stage
from va.ingest import load_dataset
from va.package import MANIFEST, PackageError, load_package
from va.paths import REPO_ROOT
from va.pipelines.p3_structured import StructuredSupervised


@pytest.fixture
def saved(tmp_path):
    arm, dataset, data = fit(tmp_path, XGBOOST)
    package = package_of(arm, dataset, tmp_path / "package")
    return arm, package, data


def _edit_settings(folder, change):
    path = folder / MANIFEST
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw["components"][0]["settings"])
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def test_a_saved_xgboost_p3_predicts_exactly_what_the_fitted_arm_predicts(saved):
    arm, package, data = saved
    component = package.component("p3")
    assert component.settings["estimator_kind"] == "xgboost-json"
    assert set(component.files) == {"p3/estimator.json"}
    assert (package.folder / "p3" / "estimator.json").stat().st_mode & 0o777 == 0o600
    unlabelled = load_dataset(data, SPACE, for_inference=True)
    got = classifier.predict(package, component, unlabelled)
    want = arm.predict(unlabelled, stage=Stage.PREDICT)
    assert got.record_ids == want.record_ids
    assert np.array_equal(got.probs, want.probs)


def test_prediction_never_refits(saved, monkeypatch):
    _, package, data = saved

    def refuse(*_args, **_kwargs):
        raise AssertionError("a package must never be refitted")

    monkeypatch.setattr(StructuredSupervised, "_fit", refuse)
    classifier.predict(package, package.component("p3"), load_dataset(data, SPACE))


def test_records_that_answered_nothing_get_the_stored_cause_frequencies(saved, tmp_path):
    _, package, _ = saved
    records = rows(n_per_cause=1, n_undetermined=0, n_unreviewed=0)
    for record in records:
        for question in ("3E100", "3E200", "3E300"):
            record[question] = ""
    data = write_data_file(tmp_path / "no-answers.csv", records=records)
    got = classifier.predict(package, package.component("p3"), load_dataset(data, SPACE))
    prior = np.asarray(package.component("p3").settings["prior"])
    assert np.allclose(got.probs, prior)


def test_the_saved_settings_hold_no_record_level_data(saved):
    _, package, data = saved
    settings = yaml.safe_dump(dict(package.component("p3").settings))
    dataset = load_dataset(data, SPACE)
    assert not any(record_id in settings for record_id in dataset.record_ids)


def test_records_with_other_questions_are_refused(saved, tmp_path):
    _, package, _ = saved
    header = (*HEADER[:-2], "3E999", HEADER[-1])
    records = rows(n_per_cause=1, n_undetermined=0, n_unreviewed=0)
    for record in records:
        record["3E999"] = record.pop("3E300")
    data = write_data_file(tmp_path / "other.csv", records=records, header=header)
    with pytest.raises(PackageError, match="questions differ"):
        classifier.predict(package, package.component("p3"), load_dataset(data, SPACE))


def test_a_package_whose_input_header_has_other_questions_is_refused(tmp_path):
    arm, dataset, _ = fit(tmp_path, XGBOOST)
    header = (*HEADER[:-4], HEADER[-2], HEADER[-3], HEADER[-4], HEADER[-1])  # questions reversed
    with pytest.raises(PackageError, match="question columns"):
        package_of(arm, dataset, tmp_path / "package", header=header)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s.update({"adapter_version": 99}), "adapter version"),
        (lambda s: s.update({"pipeline_version": "9.9.9"}), "this tool has P3"),
        (lambda s: s["versions"].update({"xgboost": "0.0.1"}), "library versions"),
        (lambda s: s.update({"python": "2.7"}), "Python"),
        (lambda s: s.update({"prior": [1.0] * len(SPACE)}), "distribution"),
        (lambda s: s.update({"present": ["Not a cause"]}), "distinct causes"),
        (lambda s: s.update({"keep": [False] * len(s["keep"])}), "feature mask"),
        (lambda s: s.update({"estimator_kind": "skops"}), "differ"),
        (lambda s: s.update({"features": "pixels"}), "features 'pixels'"),
        (lambda s: s.update({"features": "embedding"}), "lack \\['dimension'\\]"),
        (lambda s: s.update({"extra": 1}), "unknown keys"),
    ],
)
def test_the_adapter_refuses_inconsistent_settings_on_load(saved, change, message):
    _, package, _ = saved
    _edit_settings(package.folder, change)
    with pytest.raises(PackageError, match=message):
        load_package(package.folder)


def test_the_package_check_command_accepts_a_p3_package(saved, capsys):
    from va.cli import main

    _, package, _ = saved
    assert main(["package", "check", str(package.folder)]) == 0
    assert "p3 (classifier), 1 files" in capsys.readouterr().out


def _child(*args: str, timeout: int) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(REPO_ROOT / "src"), str(REPO_ROOT / "tests"), os.environ.get("PYTHONPATH", "")]
        ),
    }
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


_XGBOOST_PACKAGE_WITHOUT_TORCH = """
import sys, tempfile
from pathlib import Path
from classifier_cases import SPACE, XGBOOST, fit, package_of
from va.adapters import classifier
from va.ingest import load_dataset
from va.package import load_package
tmp = Path(tempfile.mkdtemp())
arm, dataset, data = fit(tmp, XGBOOST)
package_of(arm, dataset, tmp / "package")
package = load_package(tmp / "package")
classifier.predict(package, package.component("p3"), load_dataset(data, SPACE))
print("torch loaded:", "torch" in sys.modules)
"""


def test_an_xgboost_p3_package_is_written_loaded_and_used_without_importing_torch():
    result = _child("-c", _XGBOOST_PACKAGE_WITHOUT_TORCH, timeout=300)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "torch loaded: False" in result.stdout


@pytest.mark.skipif(importlib.util.find_spec("skops") is None, reason="needs the deploy extra")
def test_the_skops_cases_pass_in_their_own_process():
    cases = REPO_ROOT / "tests" / "classifier_cases.py"
    result = _child("-m", "pytest", "-q", "-p", "no:cacheprovider", str(cases), timeout=600)
    assert result.returncode == 0, result.stdout[-8000:] + result.stderr[-4000:]
