"""The one file the user fills in (D18): openVA's PHMRC rules, the derived layouts, the checks."""

from __future__ import annotations

import csv

import pytest

from test_package import MAIN, RAW, _fake_check, _write
from va import package as pkg
from va.checks import check_inputs, write_accepted
from va.derive import (
    ANSWERS,
    PHMRC_ADULT,
    UPLOAD_HEADER,
    _raw_value,
    derivation_check,
    deriver,
    openva_symptoms,
    upload_input,
)
from va.package import Column, Component, InputFile, PackageError, Upload, load_package, summary
from va.templates import write_templates

NUMBERS = {"a2_01": "days", "a2_02": "days", "a4_03": "", "a4_04": ""}
CODEBOOK = [
    {
        "variable": name,
        "question": f"Question {name}?",
        "type": "number" if name in NUMBERS else "yes/no",
        "unit": NUMBERS.get(name, ""),
    }
    for name in ANSWERS
]


def _record(sid="r0", **values):
    record = dict.fromkeys(UPLOAD_HEADER, "No")
    record.update(
        sid=sid, site="AP", g1_05="Male", g1_06y="2009", g1_07a="40", g5_04a="40",
        a2_01="10", a2_02="3", a4_03="0", a4_04="0", narrative="fever and cough",
    )  # fmt: skip
    record.update(values)
    return record


TRAINING = [
    _record("t0"),
    _record("t1", g1_05="Female", a2_01="600", g5_04a="Don't Know", a1_01_1="Yes"),
    _record("t2", a1_01_1="Don't Know", a2_02="30", g1_06y=""),
]


@pytest.fixture(autouse=True)
def fake_kind():
    pkg.register_adapter("fake", _fake_check)
    yield
    pkg.ADAPTERS.pop("fake", None)


def _upload(inputs=(MAIN,), read=("main",)):
    spec = upload_input(
        method=PHMRC_ADULT,
        training=TRAINING,
        raw_codebook=CODEBOOK,
        inputs=inputs,
        read_inputs=set(read),
    )
    return Upload(
        id=spec.id,
        template=spec.template,
        description=spec.description,
        columns=spec.columns,
        derive=PHMRC_ADULT,
    )


@pytest.fixture
def package(tmp_path):
    components = (Component("a", "fake", files={"a.bin": ""}, reads=("main",)),)
    return _write(tmp_path / "package", components=components, final="a", upload=_upload())


def _file(tmp_path, records, name="deaths.csv"):
    path = tmp_path / name
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=UPLOAD_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return path


# openVA 1.2.0's rules


def test_plain_answers_follow_openvas_coding():
    symptoms = openva_symptoms(_record(a1_01_1="Yes", a1_01_2="Don't Know", a1_01_3=""))
    assert symptoms["a1_01_1"] == "Y" and symptoms["a1_01_2"] == "." and symptoms["a1_01_3"] == "."
    assert symptoms["a2_02"] == ""  # "No"


def test_durations_are_cut_at_openvas_default_cut_offs():
    assert openva_symptoms(_record(a2_01="529"))["a2_01"] == "Y"
    assert openva_symptoms(_record(a2_01="528"))["a2_01"] == ""
    assert openva_symptoms(_record(a2_01="Don't Know"))["a2_01"] == "."
    assert openva_symptoms(_record(g1_07a="68"))["g1_07a"] == "Y"


def test_a4_04_is_coded_from_a4_03_as_openva_does():
    assert openva_symptoms(_record(a4_03="5", a4_04="0"))["a4_04"] == "Y"
    assert openva_symptoms(_record(a4_03="0", a4_04="20"))["a4_04"] == ""


def test_groupings_and_pairs():
    symptoms = openva_symptoms(_record(a2_09_1a="Face", a2_09_2a="Trunk", g1_05="Female"))
    assert symptoms["a2_09_1a"] == "Y" and symptoms["a2_09_1a_s1"] == "Y"
    assert symptoms["a2_09_1a_s2"] == "" and symptoms["g1_05"] == "Y"
    assert symptoms["g1_05_s1"] == ""
    assert "a2_09_2a" not in symptoms and "a3_11" not in symptoms
    assert len(symptoms) == 168


def test_an_answer_no_rule_names_keeps_its_text():
    assert openva_symptoms(_record(a2_04="Very severe"))["a2_04"] == "Very severe"


def test_raw_answers_are_written_as_the_raw_training_file_has_them():
    assert _raw_value("a2_54", "7") == "7.0"
    assert _raw_value("a2_01", "7.0") == "7"
    assert _raw_value("a2_46b", "None") == ""
    assert _raw_value("a2_46b", "LEFT CHEST") == "LEFT CHEST"


# The upload's specification


def test_the_upload_is_the_questionnaire_layout_and_read_flags_follow_the_models():
    upload = _upload()
    assert upload.header == UPLOAD_HEADER
    columns = {c.name: c for c in upload.columns}
    assert columns["a2_01"].read and columns["g1_05"].read and columns["g5_04a"].read
    assert not columns["a2_02"].read  # only the raw file, which this package does not read
    assert not columns["site"].read
    assert columns["g1_05"].allowed == ("Female", "Male")
    # Read by no model of this package: any value.
    assert columns["a1_01_1"].type == "text" and not columns["a1_01_1"].read
    assert columns["a2_01"].range == (10.0, 600.0)
    assert columns["g5_04a"].allowed == ("Don't Know",) and columns["g5_04a"].range is None
    assert columns["g1_06y"].blank and not columns["g1_05"].blank


def test_a_package_with_an_upload_asks_the_user_for_that_one_file(package, tmp_path):
    loaded = load_package(package.folder)
    assert loaded.upload is not None and loaded.user_files == (loaded.upload,)
    assert summary(loaded)["inputs"] == [
        {
            "id": "main",
            "template": "main_template.csv",
            "columns": len(UPLOAD_HEADER),
            "description": loaded.upload.description,
        }
    ]
    written = write_templates(loaded, tmp_path / "templates")
    assert sorted(p.name for p in written) == [
        "how_to_fill_in.md",
        "main_template.csv",
        "main_template_dictionary.csv",
    ]
    header = (tmp_path / "templates" / "main_template.csv").read_text("utf-8-sig").strip()
    assert header.split(",") == list(UPLOAD_HEADER)


def test_a_package_refuses_an_input_the_derivation_cannot_build(tmp_path):
    odd = InputFile("main", "m.csv", "", (Column("sid", "id"), Column("zzz", "text")))
    components = (Component("a", "fake", files={"a.bin": ""}, reads=("main",)),)
    with pytest.raises(PackageError, match="cannot build"):
        _write(tmp_path / "p", components=components, final="a", inputs=(odd,), upload=_upload())


def test_a_package_refuses_an_unknown_derivation(tmp_path):
    upload = _upload()
    components = (Component("a", "fake", files={"a.bin": ""}, reads=("main",)),)
    with pytest.raises(PackageError, match="no derivation"):
        _write(
            tmp_path / "p",
            components=components,
            final="a",
            upload=Upload(upload.id, upload.template, "", upload.columns, derive="other"),
        )


# Checks and derivation


def test_a_good_file_passes_and_is_derived_into_the_training_layout(package, tmp_path):
    records = [_record("r1"), _record("r2", a2_01="600", g1_05="Female")]
    path = _file(tmp_path, records)
    report = check_inputs(package, {"main": path})
    assert not report.refused and report.accepted == ["r1", "r2"]
    written = write_accepted(package, {"main": path}, report, tmp_path / "checked")
    with written["main"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(MAIN.header)
    assert rows[0]["sex"] == "male" and rows[0]["a2_01"] == "no" and rows[0]["age_years"] == "40"
    assert rows[1]["sex"] == "female" and rows[1]["a2_01"] == "yes"
    assert rows[0]["study"] == "phmrc"


def test_a_value_not_seen_in_training_excludes_the_record_under_the_users_column(package, tmp_path):
    records = [_record("r1"), _record("r2", g1_05="Other"), _record("r3", a2_01="9000")]
    report = check_inputs(package, {"main": _file(tmp_path, records)})
    assert report.accepted == ["r1"]
    assert report.excluded["r2"] == ["R1: g1_05: a value not seen in training"]
    assert report.excluded["r3"] == ["R1: a2_01: not a number from 10 to 600"]


def test_a_column_no_model_reads_accepts_any_value(package, tmp_path):
    report = check_inputs(package, {"main": _file(tmp_path, [_record("r1", a1_01_1="Maybe")])})
    assert report.accepted == ["r1"]


def test_the_adult_rule_applies_to_the_derived_age_and_names_the_users_column(package, tmp_path):
    records = [_record("r1", g5_04a="12"), _record("r2", g5_04a="Don't Know")]
    report = check_inputs(package, {"main": _file(tmp_path, records)})
    assert report.excluded == {
        "r1": ["R2: under 15 (g5_04a)"],
        "r2": ["R2: age unknown (g5_04a)"],
    }


def test_the_raw_training_layout_is_checked_too(tmp_path):
    components = (
        Component("a", "fake", files={"a.bin": ""}, reads=("main",)),
        Component("r", "fake", files={"r.bin": ""}, reads=("main", "raw")),
        Component("b", "fake", files={"b.bin": ""}, uses=("a", "r")),
    )
    package = _write(
        tmp_path / "package",
        components=components,
        inputs=(MAIN, RAW),
        upload=_upload((MAIN, RAW), ("main", "raw")),
    )
    path = _file(tmp_path, [_record("r1", a2_02="30")])
    report = check_inputs(package, {"main": path})
    assert report.accepted == ["r1"]
    written = write_accepted(package, {"main": path}, report, tmp_path / "checked")
    assert written["raw"].read_text("utf-8").splitlines() == ["sid,a2_02", "r1,30"]


def test_a_header_other_than_the_questionnaire_layout_is_refused(package, tmp_path):
    path = tmp_path / "wrong.csv"
    path.write_text("sid,study,sex\nr1,phmrc,male\n", encoding="utf-8")
    report = check_inputs(package, {"main": path})
    assert report.refused and "F2: columns missing" in report.files[0].refused[0]


def test_the_derivation_check_counts_differing_cells():
    derived = deriver(PHMRC_ADULT).derive(TRAINING, (MAIN,))["main"]
    same = derivation_check(PHMRC_ADULT, TRAINING, (MAIN,), {"main": derived})
    assert same["files"]["main"]["differing"] == 0
    changed = [dict(derived[0], sex="female"), *derived[1:]]
    found = derivation_check(PHMRC_ADULT, TRAINING, (MAIN,), {"main": changed})
    assert found["files"]["main"]["differing"] == 1
    assert found["files"]["main"]["first_differences"] == ["t0:sex"]


def test_the_narrative_rule_applies_to_the_users_narrative(tmp_path):
    pytest.importorskip("nltk")
    from dataclasses import replace

    columns = tuple(
        replace(c, min_content_words=3) if c.name == "narrative" else c for c in MAIN.columns
    )
    main = replace(MAIN, columns=columns)
    components = (Component("a", "fake", files={"a.bin": ""}, reads=("main",)),)
    package = _write(
        tmp_path / "package", components=components, final="a", inputs=(main,),
        upload=_upload((main,)),
    )  # fmt: skip
    assert {c.name: c for c in package.upload.columns}["narrative"].min_content_words == 3
    records = [
        _record("r1", narrative="Fever, cough and chest pain for two weeks"),
        _record("r2", narrative="Thank you for the visit"),
    ]
    report = check_inputs(package, {"main": _file(tmp_path, records)})
    assert report.accepted == ["r1"]
    assert report.excluded == {"r2": ["R3: fewer than 3 content words in narrative"]}
