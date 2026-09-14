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
    config = FoldConfig(public_strata=True, label_space="phmrc_adult_gs34")
    assignment = build_folds(ids, strata, config=config)
    csv_path, _ = write_folds(assignment, tmp_path / "folds_v1.csv")

    assert main(["folds", "show", str(csv_path)]) == 0
    out = capsys.readouterr().out
    assert assignment.hash in out
    assert "AIDS" in out
    # The help text promises the configuration, so all of it is printed.
    for key, value in config.as_dict().items():
        assert f"{key}={value}" in out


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


def test_labels_verify_handles_a_utf8_bom(tmp_path, capsys):
    """Excel exports carry a BOM. Read as latin-1 it corrupts the first header, and the
    command that gates every confirmatory run would report a present column as missing."""
    from va.cli import main

    data = tmp_path / "bom.csv"
    data.write_bytes("﻿gs_reporting\nAIDS\nTB\n".encode())
    assert (
        main(
            [
                "labels",
                "verify",
                "phmrc_adult_gs34",
                "--data",
                str(data),
                "--column",
                "gs_reporting",
            ]
        )
        == 1
    )  # mismatch, but the column was found
    out = capsys.readouterr().out
    assert "distinct values in gs_reporting: 2" in out


def test_labels_verify_lists_the_columns_it_found(tmp_path, capsys):
    from va.cli import main

    data = tmp_path / "other.csv"
    data.write_text("a,b\n1,2\n")
    assert (
        main(
            [
                "labels",
                "verify",
                "phmrc_adult_gs34",
                "--data",
                str(data),
                "--column",
                "gs_reporting",
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert "columns found (2)" in err and "'a'" in err


def test_labels_verify_reports_an_unreadable_file(tmp_path, capsys):
    from va.cli import main

    assert (
        main(
            [
                "labels",
                "verify",
                "phmrc_adult_gs34",
                "--data",
                str(tmp_path / "nope.csv"),
                "--column",
                "x",
            ]
        )
        == 2
    )
    assert "cannot read" in capsys.readouterr().err


def test_labels_verify_accepts_an_encoding_flag(tmp_path, capsys):
    from va.cli import main

    data = tmp_path / "utf8.csv"
    data.write_text("gs_reporting\nAIDS\n", encoding="utf-8")
    assert (
        main(
            [
                "labels",
                "verify",
                "phmrc_adult_gs34",
                "--data",
                str(data),
                "--column",
                "gs_reporting",
                "--encoding",
                "utf-8",
            ]
        )
        == 1
    )
    assert "distinct values" in capsys.readouterr().out


def _verify(data, *extra):
    return main(
        ["labels", "verify", "phmrc_adult_gs34", "--data", str(data), "--column", "gs_reporting"]
        + list(extra)
    )


def test_labels_show_reports_an_unknown_label_space_without_a_traceback(capsys):
    assert main(["labels", "show", "no_such_space"]) == 2
    assert "no label space 'no_such_space'" in capsys.readouterr().err


def test_labels_verify_reports_a_file_in_the_wrong_encoding(tmp_path, capsys):
    data = tmp_path / "utf16.csv"
    data.write_text("gs_reporting\nAIDS\n", encoding="utf-16")
    assert _verify(data, "--encoding", "utf-8") == 2
    assert "Pass --encoding" in capsys.readouterr().err


def test_labels_commands_report_a_malformed_label_space_without_a_traceback(
    tmp_path, monkeypatch, capsys
):
    from va import labels

    (tmp_path / "broken.yaml").write_text("id: broken\ncauses: [unclosed\n")
    (tmp_path / "empty.yaml").write_text("")
    (tmp_path / "numbers.yaml").write_text("id: numbers\nversion: 1\ncauses: [1, 2]\n")
    monkeypatch.setattr(labels, "LABEL_SPACE_DIR", tmp_path)
    labels.get_label_space.cache_clear()
    try:
        assert main(["labels", "list"]) == 1
        out = capsys.readouterr().out
        for name in ("broken", "empty", "numbers"):
            assert f"{name}  UNREADABLE" in out
        assert main(["labels", "show", "broken"]) == 2
        assert "cannot read the label space" in capsys.readouterr().err
    finally:
        labels.get_label_space.cache_clear()


def test_labels_verify_reports_a_malformed_csv_without_a_traceback(tmp_path, capsys):
    data = tmp_path / "huge_field.csv"
    data.write_text("gs_reporting\n" + "x" * 200_000 + "\n", encoding="utf-8")
    assert _verify(data, "--encoding", "utf-8") == 2
    assert "cannot read" in capsys.readouterr().err


def test_labels_verify_reports_an_unknown_encoding(tmp_path, capsys):
    data = tmp_path / "tiny.csv"
    data.write_text("gs_reporting\nAIDS\n", encoding="utf-8")
    assert _verify(data, "--encoding", "no-such-codec") == 2
    assert "unknown encoding" in capsys.readouterr().err


def test_folds_show_reports_a_damaged_meta_file_without_a_traceback(tmp_path, capsys):
    from va.folds import build_folds, write_folds

    ids = [f"r{i:03d}" for i in range(60)]
    csv_path, meta_path = write_folds(
        build_folds(ids, ["AIDS", "TB"] * 30), tmp_path / "folds_v1.csv"
    )
    meta_path.write_text("config: [unclosed\n")
    assert main(["folds", "show", str(csv_path)]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_synth_format_twin_is_reachable_from_the_cli(capsys):
    import pytest

    from va.cli import main

    with pytest.raises(SystemExit) as exc:
        main(["synth", "format-twin", "--help"])
    assert exc.value.code == 0
    assert "--out" in capsys.readouterr().out


def test_synth_without_a_generator_explains_itself(capsys):
    from va.cli import main

    assert main(["synth"]) == 2
    assert "format-twin" in capsys.readouterr().out
