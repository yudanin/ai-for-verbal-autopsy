"""Input templates: written from the package, so they always match the model."""

from __future__ import annotations

import csv

import pytest

from test_package import MAIN, RAW, _fake_check, _write
from va import package as pkg
from va.cli import main
from va.package import Column, Component
from va.templates import HOW_TO, dictionary_name, what_to_enter, write_templates


@pytest.fixture
def two_inputs(tmp_path):
    pkg.register_adapter("fake", _fake_check)
    components = (
        Component("a", "fake", files={"a.bin": ""}, reads=("main",)),
        Component("r", "fake", files={"r.bin": ""}, reads=("main", "raw")),
        Component("b", "fake", files={"b.bin": ""}, uses=("a", "r")),
    )
    yield _write(tmp_path / "package", components=components, inputs=(MAIN, RAW))
    pkg.ADAPTERS.pop("fake", None)


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def test_each_template_is_the_header_only_in_the_packages_exact_order(two_inputs, tmp_path):
    written = write_templates(two_inputs, tmp_path / "templates")
    assert {p.name for p in written} == {
        "main_template.csv",
        "main_template_dictionary.csv",
        "raw_template.csv",
        "raw_template_dictionary.csv",
        HOW_TO,
    }
    for item in two_inputs.inputs:
        rows = _read(tmp_path / "templates" / item.template)
        assert rows == [list(item.header)]  # the header, and nothing else


def test_the_csv_files_open_in_excel_as_utf_8(two_inputs, tmp_path):
    write_templates(two_inputs, tmp_path / "templates")
    raw = (tmp_path / "templates" / "main_template.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # the byte-order mark Excel needs


def test_the_dictionary_has_one_row_per_column_in_order(two_inputs, tmp_path):
    write_templates(two_inputs, tmp_path / "templates")
    item = two_inputs.input("main")
    rows = _read(tmp_path / "templates" / dictionary_name(item))
    assert rows[0] == [
        "position",
        "column",
        "question",
        "what_to_enter",
        "may_be_blank",
        "read_by_the_model",
    ]
    assert [r[1] for r in rows[1:]] == list(item.header)
    assert [r[0] for r in rows[1:]] == [str(i) for i in range(1, len(item.header) + 1)]
    by_name = {r[1]: r for r in rows[1:]}
    assert by_name["a2_01"][2] == "Fever?"
    assert by_name["physician_cause"][5] == "no"
    assert by_name["sid"][4] == "no"


@pytest.mark.parametrize(
    ("column", "words"),
    [
        (Column("sid", "id"), "each id only once"),
        (Column("study", "constant", allowed=("phmrc",)), "Always phmrc."),
        (Column("q", "category", allowed=("dk", "no", "yes")), "One of: dk, no, yes. Or leave"),
        (Column("q", "category", allowed=("no", "yes"), blank=False), "One of: no, yes."),
        (Column("age", "number", range=(15.0, 99.0), blank=False, unit="years"), "15 to 99 years."),
        (Column("cause", "label"), "Leave blank"),
        (Column("site", "text", read=False), "does not read this column"),
        (Column("narrative", "text"), "Free text."),
    ],
)
def test_what_to_enter_says_it_in_plain_words(column, words):
    assert words in what_to_enter(column)


def test_the_guide_names_every_file_and_the_shared_ids_rule(two_inputs, tmp_path):
    write_templates(two_inputs, tmp_path / "templates")
    text = (tmp_path / "templates" / HOW_TO).read_text(encoding="utf-8")
    assert "main_template.csv" in text and "raw_template.csv" in text
    assert "the same ids" in text and "CSV UTF-8 (Comma delimited)" in text


def test_existing_files_are_never_overwritten(two_inputs, tmp_path):
    write_templates(two_inputs, tmp_path / "templates")
    with pytest.raises(FileExistsError):
        write_templates(two_inputs, tmp_path / "templates")


def test_the_command_writes_the_templates_or_says_why_not(two_inputs, tmp_path, capsys):
    out = tmp_path / "templates"
    assert main(["package", "template", str(two_inputs.folder), "--out", str(out)]) == 0
    assert "main_template.csv" in capsys.readouterr().out
    assert main(["package", "template", str(two_inputs.folder), "--out", str(out)]) == 2
    assert "Templates not written" in capsys.readouterr().err
