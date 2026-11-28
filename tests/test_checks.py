"""Input checks F1-F5 and R1-R3: the user's files against the package's exact training layout."""

from __future__ import annotations

import json

import pytest

import va.checks as checks
from test_package import MAIN, RAW, _fake_check, _write
from va import package as pkg
from va.checks import check_inputs, write_accepted
from va.cli import main
from va.package import Column, Component, InputFile
from va.paths import REPO_ROOT, InsideRepositoryError

HEADER = ",".join(MAIN.header)  # sid,study,sex,age_years,a2_01,physician_cause,narrative


def _row(sid, *, study="phmrc", sex="male", age="40", a2="yes", cause="", text="fever"):
    return f"{sid},{study},{sex},{age},{a2},{cause},{text}"


GOOD = [_row(f"r{i}") for i in range(6)]


@pytest.fixture(autouse=True)
def fake_kind():
    pkg.register_adapter("fake", _fake_check)
    yield
    pkg.ADAPTERS.pop("fake", None)


@pytest.fixture
def one_input(tmp_path):
    components = (Component("a", "fake", files={"a.bin": ""}, reads=("main",)),)
    return _write(tmp_path / "package", components=components, final="a")


@pytest.fixture
def two_inputs(tmp_path):
    components = (
        Component("a", "fake", files={"a.bin": ""}, reads=("main",)),
        Component("r", "fake", files={"r.bin": ""}, reads=("main", "raw")),
        Component("b", "fake", files={"b.bin": ""}, uses=("a", "r")),
    )
    return _write(tmp_path / "package", components=components, inputs=(MAIN, RAW))


def _file(tmp_path, name, lines, *, encoding="utf-8", header=HEADER):
    path = tmp_path / name
    path.write_bytes(("\n".join([header, *lines]) + "\n").encode(encoding))
    return path


def _check(package, tmp_path, lines, **kwargs):
    return check_inputs(package, {"main": _file(tmp_path, "main.csv", lines, **kwargs)})


def _refusals(report):
    return " | ".join(r for f in report.files for r in f.refused)


def test_a_file_in_the_template_layout_passes_with_every_record(one_input, tmp_path):
    report = _check(one_input, tmp_path, GOOD)
    assert not report.refused
    assert report.accepted == [f"r{i}" for i in range(6)] and not report.excluded


def test_the_byte_order_mark_excel_writes_is_accepted(one_input, tmp_path):
    report = _check(one_input, tmp_path, GOOD, encoding="utf-8-sig")
    assert not report.refused and len(report.accepted) == 6


# F1: the file itself


def test_a_file_that_is_not_utf_8_is_refused(one_input, tmp_path):
    report = _check(one_input, tmp_path, [_row("r1", text="fièvre")], encoding="latin-1")
    assert "F1: the file is not UTF-8" in _refusals(report)


def test_semicolons_are_refused_with_how_to_save_it(one_input, tmp_path):
    report = _check(one_input, tmp_path, [], header=HEADER.replace(",", ";"))
    assert "semicolons" in _refusals(report) and "CSV UTF-8" in _refusals(report)


def test_an_empty_file_or_a_header_without_records_is_refused(one_input, tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    assert "F1: the file is empty" in _refusals(check_inputs(one_input, {"main": empty}))
    assert "no records" in _refusals(_check(one_input, tmp_path, []))


def test_rows_with_the_wrong_number_of_cells_are_refused_with_their_lines(one_input, tmp_path):
    report = _check(one_input, tmp_path, [*GOOD[:2], "r9,phmrc,male"])
    assert "F1: 1 lines do not have 7 cells (lines 4)" in _refusals(report)


def test_a_column_name_twice_is_refused(one_input, tmp_path):
    report = _check(one_input, tmp_path, GOOD, header=HEADER.replace("narrative", "sex"))
    assert "F1: column names appear twice: sex" in _refusals(report)


# F2: the header


@pytest.mark.parametrize(
    ("header", "words"),
    [
        (HEADER.replace(",narrative", ""), "F2: columns missing: narrative"),
        (HEADER + ",extra", "F2: columns not in the template: extra"),
        (HEADER.replace("a2_01", "a2_1"), "columns missing: a2_01"),
        (HEADER.replace("sex,age_years", "age_years,sex"), "another order"),
    ],
)
def test_a_header_other_than_the_templates_is_refused(one_input, tmp_path, header, words):
    lines = [",".join(["r1"] * header.count(",")) + ",x"]
    assert words in _refusals(_check(one_input, tmp_path, lines, header=header))


# F3, F4: ids and constants


def test_blank_or_repeated_ids_are_refused(one_input, tmp_path):
    report = _check(one_input, tmp_path, [*GOOD, _row(""), _row("r1")])
    assert "F3: 1 records have no id" in _refusals(report)
    assert "F3: 1 ids appear more than once in sid: r1" in _refusals(report)


def test_files_holding_different_deaths_are_refused(two_inputs, tmp_path):
    main_file = _file(tmp_path, "main.csv", GOOD)
    raw = _file(tmp_path, "raw.csv", ["r0,3", "r1,4", "x9,5"], header="sid,a2_02")
    report = check_inputs(two_inputs, {"main": main_file, "raw": raw})
    assert "F3: the files hold different deaths: 4 ids only in main, 1 only in raw" in _refusals(
        report
    )


def test_a_constant_column_must_hold_its_value_in_every_row(one_input, tmp_path):
    report = _check(one_input, tmp_path, [*GOOD, _row("r9", study="other")])
    assert "F4: 1 records do not have phmrc in study" in _refusals(report)


# R1, R2: records


def test_a_value_not_seen_in_training_excludes_that_record_only(one_input, tmp_path):
    report = _check(one_input, tmp_path, [*GOOD, _row("r9", a2="maybe")])
    assert not report.refused and len(report.accepted) == 6
    assert report.excluded == {"r9": ["R1: a2_01: a value not seen in training"]}
    assert report.files[0].column_failures == {"a2_01": 1}


def test_values_are_case_sensitive_as_in_training(one_input, tmp_path):
    report = _check(one_input, tmp_path, [*GOOD, _row("r9", a2="Yes")])
    assert "r9" in report.excluded


def test_ages_outside_the_training_range_unknown_or_under_15(one_input, tmp_path):
    lines = [*GOOD, _row("old", age="130"), _row("child", age="9"), _row("unk", age="")]
    report = _check(one_input, tmp_path, lines)
    assert report.excluded == {
        "old": ["R1: age_years: not a number from 15 to 120"],
        "child": ["R2: under 15 (age_years)"],
        "unk": ["R2: age unknown (age_years)"],
    }


def test_a_reference_cause_or_text_is_never_a_reason_to_exclude(one_input, tmp_path):
    report = _check(
        one_input, tmp_path, [_row(f"r{i}", cause="Malaria", text="") for i in range(6)]
    )
    assert len(report.accepted) == 6


def test_every_reason_is_listed_for_a_record(one_input, tmp_path):
    report = _check(one_input, tmp_path, [*GOOD, _row("r9", sex="x", a2="maybe")])
    assert report.excluded["r9"] == [
        "R1: sex: a value not seen in training",
        "R1: a2_01: a value not seen in training",
    ]


# F5


def test_a_column_no_record_fits_refuses_the_file(one_input, tmp_path):
    report = _check(one_input, tmp_path, [_row(f"r{i}", a2="1") for i in range(6)])
    assert "F5: no record has an allowed value in a2_01" in _refusals(report)


def test_in_a_small_file_each_record_gets_its_own_reason_instead(one_input, tmp_path):
    report = _check(one_input, tmp_path, [_row("r1", a2="1")])
    assert not report.refused and report.excluded == {
        "r1": ["R1: a2_01: a value not seen in training"]
    }


# R3


@pytest.fixture
def narrative_input(tmp_path):
    columns = (Column("sid", "id"), Column("narrative", "text", min_content_words=3))
    item = InputFile("main", "main_template.csv", "", columns)
    components = (Component("a", "fake", files={"a.bin": ""}, reads=("main",)),)
    return _write(tmp_path / "package", components=components, inputs=(item,), final="a")


def test_r3_excludes_a_narrative_with_too_few_content_words(narrative_input, tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "CONTENT_WORDS", lambda text: len(text.split()))
    lines = ["a,fever cough and pain", "b,fever", "c,one two three", "d,x y z w", "e,a b c"]
    report = _check(narrative_input, tmp_path, lines, header="sid,narrative")
    assert report.excluded == {"b": ["R3: fewer than 3 content words in narrative"]}


def test_r3_with_the_training_rule_counts_as_training_did(narrative_input, tmp_path):
    pytest.importorskip("nltk")
    lines = ["a,He had fever and cough for two weeks", "b,The interviewer thanked the family"]
    report = _check(narrative_input, tmp_path, lines, header="sid,narrative")
    assert report.excluded == {"b": ["R3: fewer than 3 content words in narrative"]}


def test_r3_without_a_counter_is_an_error_not_a_guess(narrative_input, tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "CONTENT_WORDS", None)
    with pytest.raises(ValueError, match="no counter"):
        _check(narrative_input, tmp_path, ["a,fever cough pain"], header="sid,narrative")


# The report, the accepted records, the command


def test_the_report_never_repeats_a_cell_value(one_input, tmp_path):
    report = _check(one_input, tmp_path, [*GOOD, _row("r9", a2="ZZZ-private-value")])
    text = report.summary() + json.dumps(report.as_dict())
    assert "ZZZ-private-value" not in text and "r9" in text


def test_only_the_accepted_records_are_written_for_prediction(one_input, tmp_path):
    source = _file(tmp_path, "main.csv", [*GOOD, _row("r9", a2="maybe")], encoding="utf-8-sig")
    report = check_inputs(one_input, {"main": source})
    written = write_accepted(one_input, {"main": source}, report, tmp_path / "run")
    lines = written["main"].read_text(encoding="utf-8").splitlines()
    assert lines[0] == HEADER and len(lines) == 7 and not any("r9" in line for line in lines)
    assert not written["main"].read_bytes().startswith(b"\xef\xbb\xbf")


def test_accepted_records_are_never_written_inside_the_repository(one_input, tmp_path):
    source = _file(tmp_path, "main.csv", GOOD)
    report = check_inputs(one_input, {"main": source})
    with pytest.raises(InsideRepositoryError):
        write_accepted(one_input, {"main": source}, report, REPO_ROOT / "never-a-run")
    assert not (REPO_ROOT / "never-a-run").exists()


def test_the_command_reports_and_exits_by_outcome(one_input, tmp_path, capsys):
    good = _file(tmp_path, "good.csv", [*GOOD, _row("r9", a2="maybe")])
    report_path = tmp_path / "report.json"
    code = main(
        [
            "package",
            "check-input",
            str(one_input.folder),
            f"main={good}",
            "--report",
            str(report_path),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "6 records will be predicted, 1 excluded" in out
    assert json.loads(report_path.read_text())["excluded_records"] == {
        "r9": ["R1: a2_01: a value not seen in training"]
    }
    bad = _file(tmp_path, "bad.csv", [], header=HEADER + ",extra")
    assert main(["package", "check-input", str(one_input.folder), f"main={bad}"]) == 1
    assert "Nothing will run" in capsys.readouterr().out
    assert main(["package", "check-input", str(one_input.folder), f"raw={good}"]) == 2
