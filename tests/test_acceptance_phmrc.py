"""Acceptance tests on the real PHMRC files and the released packages (design §10).

They run only where the data and the packages are: set ``VA_PHMRC_DIR`` to the PHMRC pack's
``harness_export/out`` folder and ``VA_PACKAGES`` to the folder holding the exported packages.
CI has neither, so CI skips them; the synthetic tests cover the same code there. Nothing here
calls a hosted model, and no score is computed on the holdout.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

from va.checks import check_inputs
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
P3 = PACKAGES / "P3-phmrc_adult_gs34"
P613 = PACKAGES / "P6.1.3-phmrc_adult_gs34"


def _header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle))


@pytest.mark.parametrize("folder", [P3, P613], ids=["P3", "P6.1.3"])
def test_each_released_package_passes_every_check_and_records_its_release_check(folder):
    package = load_package(folder)
    holdout = package.provenance["holdout_check"]
    checks = [holdout] if "records" in holdout else list(holdout.values())
    assert all(c["largest_difference"] <= 1e-9 for c in checks)
    assert package.provenance["code"]["uncommitted_changes"] is False


def test_the_p6_1_3_package_passed_its_end_to_end_check():
    check = load_package(P613).provenance["end_to_end_check"]
    assert check["top_cause_changed"] <= check["top_changes_allowed"]
    assert check["largest_difference"] <= check["tolerance"]


@pytest.mark.parametrize(
    ("folder", "files"),
    [
        (P3, {"main_template.csv": "phmrc_harness.csv"}),
        (
            P613,
            {
                "main_template.csv": "phmrc_harness.csv",
                "raw_template.csv": "phmrc_raw_questionnaire.csv",
            },
        ),
    ],
    ids=["P3", "P6.1.3"],
)
def test_each_template_is_the_training_files_header(folder, files, tmp_path):
    write_templates(load_package(folder), tmp_path / "templates")
    for template, training in files.items():
        assert _header(tmp_path / "templates" / template) == _header(DATA / training)


@pytest.mark.parametrize("folder", [P3, P613], ids=["P3", "P6.1.3"])
def test_every_training_record_passes_the_input_checks(folder):
    package = load_package(folder)
    files = {"main": DATA / "phmrc_harness.csv"}
    if len(package.inputs) == 2:
        files["raw"] = DATA / "phmrc_raw_questionnaire.csv"
    report = check_inputs(package, files)
    assignment = read_folds(REPO_ROOT / "data" / "folds" / "folds_v1.csv")
    training = {row.record_id for row in assignment.rows if not row.holdout}
    assert not report.refused
    assert not training & set(report.excluded)


def test_p3_runs_end_to_end_on_real_records(tmp_path):
    with (DATA / "phmrc_harness.csv").open(encoding="utf-8", newline="") as handle:
        lines = handle.readlines()[:31]
    sample = tmp_path / "sample.csv"
    sample.write_text("".join(lines), encoding="utf-8")
    manifest = predict_run(P3, {"main": sample}, tmp_path / "run")
    counts = manifest["records"]
    assert counts["predicted"] + counts["undetermined"] + counts["excluded"] == 30
    assert (tmp_path / "run" / "report.html").exists()
