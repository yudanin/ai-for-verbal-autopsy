"""Pinned openVA inputs: verified before use, parsed the way InterVA-4's R code reads them."""

from __future__ import annotations

import dataclasses

import pytest

from va.synth.inputs import (
    PROBBASE3,
    WHO2012_MAPPING,
    InputError,
    PinnedArtifact,
    ensure_artifact,
    grade_probability,
)
from va.synth.provenance import sha256_bytes


@pytest.mark.parametrize(
    "grade, p",
    [("I", 1.0), ("A+", 0.8), ("B -", 0.02), ("C", 0.005), ("E", 0.00001), ("N", 0.0), ("", 0.0)],
)
def test_grades_convert_as_interva_does(grade, p):
    assert grade_probability(grade) == p


def test_an_unknown_grade_is_refused():
    with pytest.raises(InputError, match="unknown InterVA-4 grade"):
        grade_probability("Z")


def test_pinned_artifacts_name_their_commit_in_the_cache_filename():
    assert PROBBASE3.filename == "InterVA4-4de267a-probbase3.rda"
    assert WHO2012_MAPPING.filename == "pyCrossVA-63f5afc-2012WHO_to_InterVA4.csv"
    assert PROBBASE3.url.endswith("/4de267ace80eb2a8abd99b29fd2b7f72ef6bc741/data/probbase3.rda")


def _artifact_for(content: bytes) -> PinnedArtifact:
    return dataclasses.replace(PROBBASE3, sha256=sha256_bytes(content), size=len(content))


def test_a_cached_file_with_the_pinned_checksum_is_returned(tmp_path):
    artifact = _artifact_for(b"pinned bytes")
    artifact.cached_path(tmp_path).write_bytes(b"pinned bytes")
    assert ensure_artifact(artifact, tmp_path, download=False) == artifact.cached_path(tmp_path)


def test_an_altered_cached_file_is_refused(tmp_path):
    artifact = _artifact_for(b"pinned bytes")
    artifact.cached_path(tmp_path).write_bytes(b"edited bytes")
    with pytest.raises(InputError, match="SHA-256"):
        ensure_artifact(artifact, tmp_path, download=False)


def test_a_missing_file_is_refused_when_downloads_are_off(tmp_path):
    with pytest.raises(InputError, match="not cached"):
        ensure_artifact(PROBBASE3, tmp_path, download=False)


# -- the real table, where it is cached --------------------------------------------


def test_the_table_has_245_indicators_and_60_causes(real_probbase):
    assert len(real_probbase.indicators) == 245
    assert len(real_probbase.cause_codes) == 60
    assert real_probbase.cause_codes[0] == "B_SEPSIS"
    assert real_probbase.cause_codes[-1] == "B_MAT_OU"


def test_indicators_line_up_with_the_who_2012_mapping(real_probbase):
    first = real_probbase.indicators[0]
    assert (first.position, first.name, first.probbase_name) == (1, "ELDER", "elder")
    skin = next(i for i in real_probbase.indicators if i.probbase_name == "sk_les")
    assert skin.name == "SKIN_LES"  # the one spelling that differs
    assert real_probbase.indicators[-1].name == "SCOSTS"


def test_skip_rules_are_read(real_probbase):
    by_name = {i.probbase_name: i for i in real_probbase.indicators}
    assert "male" in by_name["female"].dont_ask
    assert by_name["ac_fever"].ask_if == "fever"
    assert "adult" in by_name["born_early"].dont_ask


def test_hiv_and_malaria_settings_override_three_priors(real_probbase):
    assert real_probbase.prior("B_HIVAIDS", hiv="h") == 0.05
    assert real_probbase.prior("B_HIVAIDS", hiv="l") == 0.005
    assert real_probbase.prior("B_MALAR", malaria="v") == 0.00001
    assert real_probbase.prior("B_TB_PUL") == 0.02  # grade B-, untouched
    with pytest.raises(InputError, match="must each be"):
        real_probbase.prior("B_TB_PUL", hiv="x")
