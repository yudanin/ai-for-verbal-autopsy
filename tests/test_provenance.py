"""Build manifests: the checkable record of how a generated dataset was made."""

from __future__ import annotations

import yaml

from va.synth.provenance import (
    Check,
    InputArtifact,
    Manifest,
    OutputFile,
    sha256_bytes,
    sha256_file,
)


def test_sha256_of_known_bytes():
    assert sha256_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_sha256_file_matches_bytes(tmp_path):
    path = tmp_path / "f.txt"
    path.write_bytes(b"format twin")
    assert sha256_file(path) == sha256_bytes(b"format twin")


def test_manifest_round_trips_and_reports_failed_checks(tmp_path):
    manifest = Manifest(
        generator="format-twin",
        generator_version="0.1.0",
        seed=42,
        parameters={"undetermined": 236},
        inputs=[InputArtifact("shape", "paper", "v1", "0" * 64, "n/a")],
        outputs=[OutputFile("records.csv", 1564, "1" * 64)],
        checks=[Check("sizes", True), Check("leakage", False, "cause name found")],
    )
    assert manifest.all_checks_passed is False
    data = yaml.safe_load(manifest.write(tmp_path / "manifest.yaml").read_text())
    assert data["seed"] == 42
    assert data["all_checks_passed"] is False
    assert data["outputs"][0]["rows"] == 1564
    assert "numpy" in data["environment"] and "git" in data["environment"]
