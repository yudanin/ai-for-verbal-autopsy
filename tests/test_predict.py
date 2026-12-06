"""va predict: a package on new records, from the checks to predictions.csv and the manifest."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from classifier_cases import XGBOOST, fit, package_of
from test_adapters_fusion import hosted_package  # noqa: F401  (a fixture)
from twin_fixture import write_data_file
from va.adapters import classifier
from va.cli import main
from va.ingest import load_dataset
from va.labels import get_label_space
from va.policy import ThresholdPolicy
from va.predict import PredictError, predict_run, write_predictions

TWIN = get_label_space("rakai_study34")


@pytest.fixture
def p3(tmp_path):
    arm, dataset, data = fit(tmp_path, XGBOOST)
    return package_of(arm, dataset, tmp_path / "package"), data


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_a_run_writes_the_check_report_the_predictions_and_the_manifest(p3, tmp_path):
    package, data = p3
    manifest = predict_run(package.folder, {"main": data}, tmp_path / "run")
    rows = _rows(tmp_path / "run" / "predictions.csv")
    direct = classifier.predict(
        package, package.component("p3"), load_dataset(data, TWIN, for_inference=True)
    )
    assert [r["sid"] for r in rows] == list(direct.record_ids)
    assert np.allclose(
        [float(r["p::Malaria"]) for r in rows], direct.probs[:, TWIN.index("Malaria")]
    )
    assert {r["status"] for r in rows} <= {"assigned", "undetermined"}
    assert (tmp_path / "run" / "check_report.json").exists()
    assert manifest["records"]["predicted"] + manifest["records"]["undetermined"] == len(rows)
    assert manifest["sent_to_hosted_service"] is False
    assert json.loads((tmp_path / "run" / "manifest.json").read_text())["package"] == "p3-test"


def test_undetermined_follows_the_shared_threshold_rule(p3, tmp_path):
    package, _ = p3
    probs = np.array([[0.39] + [0.61 / (len(TWIN) - 1)] * (len(TWIN) - 1), [0.4] + [0.0] * 33])
    probs[1, 1] = 0.6
    rows = write_predictions(tmp_path / "p.csv", package, ["a", "b"], probs, {})
    from va.contract import PredictionSet, Provenance, Stage

    flags = ThresholdPolicy().decide(
        PredictionSet(("a", "b"), probs, Provenance("x", "y", "z", "w", Stage.PREDICT, None, "a"))
    )
    assert [r["status"] == "undetermined" for r in rows] == list(flags)


def test_a_record_without_a_result_keeps_its_error(p3, tmp_path):
    package, _ = p3
    probs = np.full((1, len(TWIN)), np.nan)
    rows = write_predictions(tmp_path / "p.csv", package, ["a"], probs, {"a": "(400): refused"})
    assert rows[0]["status"] == "no result" and rows[0]["error"] == "(400): refused"


def test_a_refused_input_stops_before_anything_runs(p3, tmp_path):
    package, _ = p3
    bad = write_data_file(
        tmp_path / "bad.csv", header=("sid", "narrative"), records=[{"sid": "x", "narrative": "y"}]
    )
    with pytest.raises(PredictError, match="refused"):
        predict_run(package.folder, {"main": bad}, tmp_path / "run")
    assert not (tmp_path / "run" / "work").exists()


def test_a_run_folder_is_never_reused(p3, tmp_path):
    package, data = p3
    predict_run(package.folder, {"main": data}, tmp_path / "run")
    with pytest.raises(PredictError, match="not empty"):
        predict_run(package.folder, {"main": data}, tmp_path / "run")


def _hosted_files(tmp_path):
    main_file = tmp_path / "main.csv"
    main_file.write_text("sid,site,sex,age_years,narrative\nr1,Dar,male,40,fever\n", "utf-8")
    raw_file = tmp_path / "raw.csv"
    raw_file.write_text("sid,a2_01,a2_02\nr1,7,Yes\n", "utf-8")
    return {"main": main_file, "raw": raw_file}


def test_nothing_is_sent_without_the_users_confirmation_and_key(hosted_package, tmp_path):  # noqa: F811
    files = _hosted_files(tmp_path)
    with pytest.raises(PredictError, match="confirm"):
        predict_run(hosted_package.folder, files, tmp_path / "r1", api_key="k")
    with pytest.raises(PredictError, match="key"):
        predict_run(hosted_package.folder, files, tmp_path / "r2", confirm_sending=True)
    assert not (tmp_path / "r1" / "work").exists() and not (tmp_path / "r2" / "work").exists()


def test_the_command_runs_a_package(p3, tmp_path, capsys):
    package, data = p3
    code = main(
        [
            "predict",
            "--package",
            str(package.folder),
            f"main={data}",
            "--out",
            str(tmp_path / "run"),
        ]
    )
    assert code == 0
    assert "Results:" in capsys.readouterr().out
