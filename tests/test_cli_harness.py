"""The harness commands: build the fold file from the data file, and score stored arm runs."""

from __future__ import annotations

from twin_fixture import write_data_file
from va.cli import main
from va.cv import run_arm
from va.folds import read_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.paths import REPO_ROOT
from va.pipelines.null import NullUniform
from va.store import save_arm_run

SPACE = get_label_space("rakai_study34")


def _build(tmp_path):
    data = write_data_file(tmp_path / "data.csv")
    out = tmp_path / "folds" / "folds_v1.csv"
    code = main(
        ["folds", "build", "--data", str(data), "--label-space", SPACE.id, "--out", str(out)]
    )
    return data, out, code


def test_folds_build_cuts_the_labelled_records_with_the_pre_registered_folds(tmp_path, capsys):
    data, out, code = _build(tmp_path)
    assert code == 0
    assignment = read_folds(out)
    dataset = load_dataset(data, SPACE)
    assert {row.record_id for row in assignment.rows} == set(dataset.labelled_ids)
    config = assignment.config
    assert (config.label_space, config.n_outer, config.n_inner, config.holdout_fraction) == (
        SPACE.id,
        5,
        5,
        0.2,
    )
    printed = capsys.readouterr().out
    for text in (assignment.hash, "60 labelled", "4 Undetermined", "6 not reviewed"):
        assert text in printed


def test_folds_build_refuses_a_private_fold_file_inside_the_repository(tmp_path, capsys):
    data = write_data_file(tmp_path / "data.csv")
    out = REPO_ROOT / "data" / "folds" / "folds_test_must_not_be_written.csv"
    args = ["folds", "build", "--data", str(data), "--label-space", SPACE.id, "--out", str(out)]
    assert main(args) == 2
    assert "inside the repository" in capsys.readouterr().err
    assert not out.exists()


def test_labels_verify_can_leave_undetermined_out(tmp_path, capsys):
    data = write_data_file(tmp_path / "data.csv")
    args = ["labels", "verify", SPACE.id, "--data", str(data), "--column", "physician_cause"]
    main(args)
    assert "+ Undetermined" in capsys.readouterr().out
    main([*args, "--ignore", "Undetermined"])
    printed = capsys.readouterr().out
    assert "+ Undetermined" not in printed
    assert "left out as not causes: Undetermined" in printed


def test_score_reports_each_stored_arm_in_both_runs_and_the_decisions(tmp_path, capsys):
    data, out, _ = _build(tmp_path)
    run = run_arm(lambda: NullUniform(SPACE), load_dataset(data, SPACE), read_folds(out))
    save_arm_run(run, tmp_path / "results")
    capsys.readouterr()
    args = [
        "score",
        "--data",
        str(data),
        "--label-space",
        SPACE.id,
        "--folds",
        str(out),
        "--results",
        str(tmp_path / "results"),
    ]
    assert main(args) == 0
    printed = capsys.readouterr().out
    for text in (
        "P0_null_uniform [outer]",
        "[holdout]",
        "policy=answer-always",
        "policy=anchor-0.4",
    ):
        assert text in printed

    model = "P0_null_uniform"
    decisions = [
        *args,
        "--family",
        f"P6.1={model}",
        "--family",
        f"P6.2={model}",
        "--comparator",
        model,
    ]
    assert main(decisions) == 0
    printed = capsys.readouterr().out
    for text in ("comparator picks by outer fold", "H1 P6.1", "H5 P6.2"):
        assert text in printed
