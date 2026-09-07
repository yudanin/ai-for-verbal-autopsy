"""The CLI is thin, but `va selfcheck` is the one command that must work on a fresh clone."""

from __future__ import annotations

import pytest

from va.cli import main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "va 0.1.0" in capsys.readouterr().out


def test_selfcheck_runs_both_null_arms(capsys):
    assert main(["selfcheck"]) == 0
    out = capsys.readouterr().out
    assert "P0_null_uniform" in out
    assert "P0_null_random" in out
    assert out.count("contract=ok") == 2


def test_labels_list_flags_unverified(capsys):
    assert main(["labels", "list"]) == 0
    out = capsys.readouterr().out
    assert "phmrc_adult_gs34" in out
    assert "UNVERIFIED" in out


def test_labels_show(capsys):
    assert main(["labels", "show", "phmrc_adult_gs34"]) == 0
    out = capsys.readouterr().out
    assert "Malaria" in out
    assert "hash=" in out


def test_labels_verify_reports_mismatch(tmp_path, capsys):
    csv_path = tmp_path / "tiny.csv"
    csv_path.write_text("id,gs_reporting\n1,Malaria\n2,Not A Real Cause\n", encoding="utf-8")
    code = main(
        [
            "labels",
            "verify",
            "phmrc_adult_gs34",
            "--data",
            str(csv_path),
            "--column",
            "gs_reporting",
        ]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert "observed but not declared" in out
    assert "Not A Real Cause" in out


def test_labels_verify_missing_column(tmp_path, capsys):
    csv_path = tmp_path / "tiny.csv"
    csv_path.write_text("id,other\n1,x\n", encoding="utf-8")
    code = main(
        [
            "labels",
            "verify",
            "phmrc_adult_gs34",
            "--data",
            str(csv_path),
            "--column",
            "gs_reporting",
        ]
    )
    assert code == 2
    assert "not in" in capsys.readouterr().err


def test_folds_show_prints_the_hash_and_coverage(tmp_path, capsys):
    from va.cli import main
    from va.folds import FoldConfig, build_folds, write_folds

    ids = [f"r{i:03d}" for i in range(120)]
    strata = ["AIDS", "Malaria", "TB"] * 40
    assignment = build_folds(ids, strata, config=FoldConfig(public_strata=True))
    csv_path, _ = write_folds(assignment, tmp_path / "folds_v1.csv")

    assert main(["folds", "show", str(csv_path)]) == 0
    out = capsys.readouterr().out
    assert assignment.hash in out
    assert "AIDS" in out


def test_folds_show_reports_a_tampered_file(tmp_path, capsys):
    from va.cli import main
    from va.folds import build_folds, write_folds

    ids = [f"r{i:03d}" for i in range(60)]
    csv_path, _ = write_folds(build_folds(ids, ["AIDS", "TB"] * 30), tmp_path / "folds_v1.csv")
    lines = csv_path.read_text().splitlines()
    fields = lines[1].split(",")
    fields[4] = "0" if fields[4] != "0" else "1"
    lines[1] = ",".join(fields)
    csv_path.write_text("\n".join(lines) + "\n")

    assert main(["folds", "show", str(csv_path)]) == 1
    assert "no longer comparable" in capsys.readouterr().err
