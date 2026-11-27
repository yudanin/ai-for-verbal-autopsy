"""Stage 5 of the format twin: files outside the repository, every check, and a manifest."""

from __future__ import annotations

import csv

import pytest
import yaml

from va.synth.build import (
    CODEBOOK_FILE,
    CONTEXT_COLUMNS,
    DATA_FILE,
    INDICATOR_FILE,
    MANIFEST_FILE,
    NARRATIVE_COLUMN,
    TRUTH_FILE,
    TRUTH_FILES,
    TRUTH_INDICATOR_FILE,
    VISIBLE_FILES,
    BuildConfig,
    BuildError,
    build_format_twin,
)
from va.synth.inputs import InputError
from va.synth.provenance import REPO_ROOT

QUESTIONS = 248


@pytest.fixture(scope="module")
def built(tmp_path_factory, real_question_map):  # skips when inputs are not cached
    out = tmp_path_factory.mktemp("twin")
    return out, build_format_twin(out, BuildConfig(), download=False)


def _header(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return next(csv.reader(fh))


def test_the_build_passes_every_check(built):
    _, manifest = built
    failed = [c for c in manifest.checks if not c.passed]
    assert not failed, failed
    assert len(manifest.checks) >= 22


def test_every_file_has_one_row_per_record(built):
    out, manifest = built
    assert {o.file: o.rows for o in manifest.outputs} == {
        DATA_FILE: 1564,
        CODEBOOK_FILE: len(CONTEXT_COLUMNS) + QUESTIONS + 1,
        INDICATOR_FILE: 1564,
        TRUTH_FILE: 1564,
        TRUTH_INDICATOR_FILE: 1564,
    }
    header = _header(out / INDICATOR_FILE)
    assert header[0] == "ID" and len(header) == 246 and header[-1] == "SCOSTS"


def test_the_data_file_is_laid_out_like_the_gold_standard_file(built):
    out, _ = built
    header = _header(out / DATA_FILE)
    assert header[: len(CONTEXT_COLUMNS)] == list(CONTEXT_COLUMNS)
    assert header[-1] == NARRATIVE_COLUMN
    assert len(header) == len(CONTEXT_COLUMNS) + QUESTIONS + 1
    assert _header(out / CODEBOOK_FILE)[:4] == ["variable", "question", "module", "type"]
    with (out / DATA_FILE).open(encoding="utf-8", newline="") as fh:
        first = next(csv.DictReader(fh))
    assert (first["study"], first["module"]) == ("format-twin", "adult")
    assert {first[q] for q in header[len(CONTEXT_COLUMNS) : -1]} <= {"yes", "no", "dk", ""}


def test_the_manifest_records_inputs_and_is_readable(built):
    out, _ = built
    data = yaml.safe_load((out / "manifest.yaml").read_text(encoding="utf-8"))
    sources = " ".join(i["source"] for i in data["inputs"])
    assert "4de267ace80eb2a8abd99b29fd2b7f72ef6bc741" in sources
    assert "2012WHO_mock_data_1.csv" in sources
    assert "study_shape.yaml" in sources and "crosswalk_interva4.yaml" in sources
    assert data["all_checks_passed"] is True
    assert not set(TRUTH_FILES) & set(VISIBLE_FILES)


def test_the_same_config_rebuilds_identical_files(built, tmp_path):
    _, first = built
    second = build_format_twin(tmp_path / "again", BuildConfig(), download=False)
    assert {o.file: o.sha256 for o in first.outputs} == {o.file: o.sha256 for o in second.outputs}


def test_writing_inside_the_repository_is_refused(tmp_path):
    with pytest.raises(BuildError, match="inside the repository"):
        build_format_twin(REPO_ROOT / "results" / "twin", BuildConfig(), download=False)


def test_an_overwrite_removes_what_the_previous_build_wrote(tmp_path, real_question_map):
    """Writing over the files is not enough: a file an older version produced survives beside a
    manifest that does not list it, and a reader cannot tell it is stale."""
    build_format_twin(tmp_path / "twin", BuildConfig(), download=False)
    out = tmp_path / "twin"
    stale = out / "from_an_older_version.csv"
    stale.write_text("sid\n", encoding="utf-8")
    manifest = yaml.safe_load((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    manifest["outputs"].append({"file": stale.name, "rows": 0, "sha256": "0" * 64})
    (out / MANIFEST_FILE).write_text(yaml.safe_dump(manifest), encoding="utf-8")

    build_format_twin(out, BuildConfig(), download=False, overwrite=True)
    assert not stale.exists()
    assert (out / DATA_FILE).is_file()


def test_an_overwrite_will_not_delete_files_no_manifest_accounts_for(tmp_path):
    (tmp_path / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(BuildError, match="not an earlier build"):
        build_format_twin(tmp_path, BuildConfig(), download=False, overwrite=True)
    assert (tmp_path / "notes.txt").is_file()

    (tmp_path / MANIFEST_FILE).write_text(yaml.safe_dump({"outputs": []}), encoding="utf-8")
    with pytest.raises(BuildError, match="does not account for: notes.txt"):
        build_format_twin(tmp_path, BuildConfig(), download=False, overwrite=True)
    assert (tmp_path / "notes.txt").is_file()


def test_a_folder_with_files_is_not_overwritten(tmp_path):
    (tmp_path / "keep.txt").write_text("existing")
    with pytest.raises(BuildError, match="already has files"):
        build_format_twin(tmp_path, BuildConfig(), download=False)


def test_missing_inputs_are_refused_when_downloads_are_off(tmp_path):
    with pytest.raises(InputError, match="not cached"):
        build_format_twin(
            tmp_path / "out", BuildConfig(), cache_dir=tmp_path / "empty", download=False
        )
