"""va model export: a stored run's final model, refitted, checked against its stored holdout set."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

import va.export as export
from twin_fixture import HEADER, QUESTIONS, write_data_file
from va.adapters import classifier
from va.classifiers import Candidate
from va.cv import run_arm
from va.folds import FoldConfig, build_folds, write_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.package import load_package
from va.paths import REPO_ROOT, InsideRepositoryError
from va.pipelines.p3_structured import StructuredSupervised
from va.store import save_arm_run

SPACE = get_label_space("rakai_study34")
CANDIDATES = (
    Candidate("xgboost", 0, (("n_estimators", 5), ("max_depth", 2))),
    Candidate("xgboost", 1, (("n_estimators", 8), ("max_depth", 3))),
)


def _codebook(path):
    rows = []
    for name in HEADER:
        if name == "sid":
            entry = ("sid", "sid", "")
        elif name in ("study", "module"):
            constants = {"study": "format-twin", "module": "adult"}
            entry = ("categorical", "categorical", constants[name])
        elif name in ("year", "age_years"):
            entry = (name, "numeric", "")
        elif name == "sex":
            entry = (name, "categorical", "male female")
        elif name in QUESTIONS:
            entry = (name, "categorical", "yes no dk ref")
        elif name == "narrative":
            entry = (name, "text", "")
        else:
            entry = (name, "categorical", "")
        rows.append(
            {"variable": name, "question": f"About {name}", "type": entry[1], "coding": entry[2]}
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variable", "question", "type", "coding"])
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def stored(tmp_path):
    data = write_data_file(tmp_path / "training.csv")
    codebook = _codebook(tmp_path / "codebook.csv")
    dataset = load_dataset(data, SPACE, codebook=codebook)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    assignment = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
    folds, _ = write_folds(assignment, tmp_path / "folds_v1.csv")
    made = []

    def make():
        made.append(StructuredSupervised(SPACE, candidates=CANDIDATES))
        return made[-1]

    run = run_arm(make, dataset, assignment)
    results = tmp_path / "results"
    directory = save_arm_run(run, results)
    # As `va run p3` writes it (va/cli.py): the config and every fit's selection summary.
    log = {"config": made[0].config(), "fits": [arm.selection_summary() for arm in made]}
    (directory / "selection.json").write_text(json.dumps(log), encoding="utf-8")
    return {
        "results": results,
        "data": data,
        "codebook": codebook,
        "folds": folds,
        "run": run,
        "dataset": dataset,
    }


def _export(stored, out, **overrides):
    arguments = {
        "results": stored["results"],
        "data": stored["data"],
        "codebook": stored["codebook"],
        "folds": stored["folds"],
        "label_space": SPACE.id,
        "out": out,
        "name": "P3-test",
        "progress": lambda line: None,
        "candidates": CANDIDATES,
    }
    arguments.update(overrides)
    return export.export_p3(**arguments)


def test_the_export_reproduces_the_stored_holdout_predictions_exactly(stored, tmp_path):
    package = _export(stored, tmp_path / "package")
    check = package.provenance["holdout_check"]
    assert check["top_cause_identical"] and check["largest_difference"] <= export.TOLERANCE
    holdout = stored["run"].holdout
    reloaded = load_package(tmp_path / "package")
    got = classifier.predict(
        reloaded,
        reloaded.component("p3"),
        stored["dataset"].subset(holdout.record_ids).blind(),
    )
    assert got.record_ids == holdout.record_ids
    assert np.allclose(got.probs, holdout.probs, rtol=0, atol=export.TOLERANCE)


def test_the_package_records_where_it_came_from(stored, tmp_path):
    package = _export(stored, tmp_path / "package")
    p = package.provenance
    assert p["fold_scheme_hash"] == stored["run"].fold_scheme_hash
    assert p["training_records"] == sum(1 for r in stored["dataset"].labelled_ids) - len(
        stored["run"].holdout.record_ids
    )
    assert len(p["data_sha256"]) == 64 and "commit" in p["code"]
    assert package.card["candidate"] in {c.name for c in CANDIDATES}


def test_a_refit_that_does_not_reproduce_the_run_writes_nothing(stored, tmp_path, monkeypatch):
    monkeypatch.setattr(export, "TOLERANCE", -1.0)
    with pytest.raises(export.ExportError, match="does not reproduce"):
        _export(stored, tmp_path / "package")
    assert not (tmp_path / "package").exists()


def test_the_main_input_is_the_training_layout_with_the_values_seen_in_training(stored, tmp_path):
    package = _export(stored, tmp_path / "package")
    main = package.input("main")
    assert main.header == HEADER
    by_name = {c.name: c for c in main.columns}
    assert by_name["sid"].type == "id" and not by_name["sid"].read
    assert not by_name["study"].read and by_name["sex"].read and by_name["3E100"].read
    assert by_name["physician_cause"].type == "label" and not by_name["physician_cause"].read
    assert by_name["site"].type == "text" and not by_name["site"].read
    assert by_name["narrative"].type == "text" and not by_name["narrative"].read  # P3 ignores it
    assert by_name["study"].type == "constant" and by_name["study"].allowed == ("format-twin",)
    assert by_name["age_years"].range[0] == 15.0
    # The fixture answers only yes and no: dk and ref were never seen, so they are not allowed.
    assert set(by_name["3E100"].allowed) <= {"yes", "no"}
    assert by_name["3E100"].question == "About 3E100"


def test_no_stored_run_for_this_configuration_is_an_error(stored, tmp_path):
    other = (Candidate("xgboost", 7, (("n_estimators", 3),)),)
    with pytest.raises(export.ExportError, match="no stored P3 run"):
        _export(stored, tmp_path / "package", candidates=other)


def test_an_existing_folder_or_one_inside_the_repository_is_refused(stored, tmp_path):
    (tmp_path / "taken").mkdir()
    with pytest.raises(export.ExportError, match="exists"):
        _export(stored, tmp_path / "taken")
    with pytest.raises(InsideRepositoryError):
        _export(stored, REPO_ROOT / "never-a-package")
    assert not (REPO_ROOT / "never-a-package").exists()


def test_the_command_writes_a_package(stored, tmp_path, monkeypatch, capsys):
    original = export.export_p3
    monkeypatch.setattr(
        export, "export_p3", lambda **kw: original(**{**kw, "candidates": CANDIDATES})
    )
    code = export.main(
        [
            "P3",
            "--results", str(stored["results"]),
            "--data", str(stored["data"]),
            "--codebook", str(stored["codebook"]),
            "--folds", str(stored["folds"]),
            "--label-space", SPACE.id,
            "--out", str(tmp_path / "package"),
        ]
    )  # fmt: skip
    assert code == 0
    assert "all checks passed" in capsys.readouterr().out
