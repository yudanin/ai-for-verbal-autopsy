"""Acceptance tests on the real PHMRC files and the released packages (design §10).

They run only where the data and the packages are: set ``VA_PHMRC_DIR`` to the PHMRC pack's
``harness_export/out`` folder and ``VA_PACKAGES`` to the folder holding the exported packages.
The PHMRC questionnaire file (GHDx) is found from there, at ``../../data/raw``. Each package
takes one file, in the questionnaire's layout (D18).
CI has neither, so CI skips them; the synthetic tests cover the same code there. Nothing here
calls a hosted model, and no score is computed on the holdout.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

from va.checks import check_inputs
from va.derive import UPLOAD_HEADER
from va.export import training_upload
from va.folds import read_folds
from va.package import load_package
from va.paths import REPO_ROOT
from va.predict import predict_run
from va.templates import write_templates

DATA = Path(os.environ.get("VA_PHMRC_DIR", "/nonexistent"))
PACKAGES = Path(os.environ.get("VA_PACKAGES", "/nonexistent"))
pytestmark = pytest.mark.skipif(
    not (DATA / "phmrc_harness.csv").exists() or not PACKAGES.is_dir(),
    reason="set VA_PHMRC_DIR and VA_PACKAGES to run the acceptance tests on real data",
)
QUESTIONNAIRE = DATA.parent.parent / "data" / "raw" / "IHME_PHMRC_VA_DATA_ADULT_Y2013M09D11_0.csv"
P3 = PACKAGES / "P3-phmrc_adult_gs34"
P612 = PACKAGES / "P6.1.2-phmrc_adult_gs34"
P613 = PACKAGES / "P6.1.3-phmrc_adult_gs34"
P616 = PACKAGES / "P6.1.6-phmrc_adult_gs34"
ALL = pytest.mark.parametrize(
    "folder", [P3, P612, P613, P616], ids=["P3", "P6.1.2", "P6.1.3", "P6.1.6"]
)
FUSIONS = pytest.mark.parametrize("folder", [P612, P613, P616], ids=["P6.1.2", "P6.1.3", "P6.1.6"])


def _header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


def _user_file(path: Path, records) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=UPLOAD_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return path


@ALL
def test_each_released_package_passes_every_check_and_records_its_release_check(folder):
    package = load_package(folder)
    holdout = package.provenance["holdout_check"]
    checks = [holdout] if "records" in holdout else list(holdout.values())
    assert all(c["largest_difference"] <= 1e-9 for c in checks)
    assert package.provenance["code"]["uncommitted_changes"] is False


@FUSIONS
def test_each_combined_package_passed_its_end_to_end_check(folder):
    check = load_package(folder).provenance["end_to_end_check"]
    assert check["top_cause_changed"] <= check["top_changes_allowed"]
    assert check["largest_difference"] <= check["tolerance"]


@FUSIONS
def test_each_combined_package_counts_content_words_as_training_did(folder):
    package = load_package(folder)
    narrative = {c.name: c for c in package.upload.columns}["narrative"]
    check = package.provenance["content_words_check"]
    assert narrative.min_content_words == check["minimum"] == 3
    assert check["records"] == 4519 and check["below_minimum"] == 0


@ALL
def test_each_package_rebuilds_its_training_files_exactly_from_the_one_file(folder):
    package = load_package(folder)
    assert package.upload is not None and package.upload.header == UPLOAD_HEADER
    check = package.provenance["derivation_check"]
    assert check["records"] == 5798
    assert {i.id for i in package.inputs} == set(check["files"])
    assert all(found["differing"] == 0 for found in check["files"].values())


@pytest.mark.parametrize(
    ("folder", "files"),
    [
        (P3, {"main": "phmrc_harness.csv"}),
        (P612, {"main": "phmrc_harness.csv", "raw": "phmrc_raw_questionnaire.csv"}),
        (P613, {"main": "phmrc_harness.csv", "raw": "phmrc_raw_questionnaire.csv"}),
        (P616, {"main": "phmrc_harness.csv"}),
    ],
    ids=["P3", "P6.1.2", "P6.1.3", "P6.1.6"],
)
def test_the_template_is_the_questionnaire_layout_and_the_inputs_the_training_files(
    folder, files, tmp_path
):
    package = load_package(folder)
    write_templates(package, tmp_path / "templates")
    assert _header(tmp_path / "templates" / "main_template.csv") == list(UPLOAD_HEADER)
    assert set(UPLOAD_HEADER) - {"sid", "narrative"} <= set(_header(QUESTIONNAIRE))
    for input_id, training in files.items():
        assert list(package.input(input_id).header) == _header(DATA / training)


@ALL
def test_every_training_record_passes_the_input_checks(folder, tmp_path):
    package = load_package(folder)
    rows = training_upload(QUESTIONNAIRE, DATA / "phmrc_harness.csv")
    report = check_inputs(package, {"main": _user_file(tmp_path / "all.csv", rows)})
    assignment = read_folds(REPO_ROOT / "data" / "folds" / "folds_v1.csv")
    training = {row.record_id for row in assignment.rows if not row.holdout}
    assert not report.refused
    assert not training & set(report.excluded)


@ALL
def test_each_card_gives_the_models_cross_validation_figures(folder):
    metrics = load_package(folder).card["metrics"]
    assert metrics["deaths"] == 4519
    # The final report's figures (Table 3), to three decimals.
    expected = {"P3": (0.487, 0.650), "P6.1.2": (0.584, 0.720), "P6.1.3": (0.588, 0.717),
                "P6.1.6": (0.516, 0.652)}[load_package(folder).pipeline]  # fmt: skip
    assert (round(metrics["correctness"], 3), round(metrics["csmf_accuracy"], 3)) == expected


def test_p3_runs_end_to_end_on_real_records(tmp_path):
    rows = training_upload(QUESTIONNAIRE, DATA / "phmrc_harness.csv")[:30]
    sample = _user_file(tmp_path / "sample.csv", rows)
    manifest = predict_run(P3, {"main": sample}, tmp_path / "run")
    counts = manifest["records"]
    assert counts["predicted"] + counts["undetermined"] + counts["excluded"] == 30
    assert (tmp_path / "run" / "report.html").exists()
