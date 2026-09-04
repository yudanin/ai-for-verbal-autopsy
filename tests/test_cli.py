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
