"""WHO 2012 answers to WHO 2016 indicators, following pyCrossVA's rules (src/va/convert/who2016.py).

Most tests use a small synthetic mapping, so CI needs no GPL input. The tests at the end read the
real pinned mapping and InterVA-5 order where they are cached.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from twin_fixture import QUESTIONS, write_data_file
from va.cli import main
from va.convert import who2016
from va.convert.who2016 import (
    ConvertError,
    build_mapping,
    check_interva5_shape,
    convert_answers,
    convert_dataset,
    meta_path_for,
    read_rules,
    write_who2016,
)
from va.ingest import load_dataset
from va.labels import get_label_space
from va.paths import REPO_ROOT, InsideRepositoryError

SPACE = get_label_space("rakai_study34")

MAPPING_HEADER = (
    "New Column Name",
    "New Column Documentation",
    "Source Column ID",
    "Source Column Documentation",
    "Relationship",
    "Condition",
    "Prerequisite",
    "Notes/Epistemic Status",
)

#: Mapping order, deliberately not InterVA-5 order. Each tuple: indicator, question, prerequisite.
RULES = (
    ("i459o", "Q_LAST", ""),
    ("i019b", "Q_FEMALE", ""),
    ("i022l", "Q_AGE", "i019b"),
    ("i197b", "Q_PAIN", ""),
    ("i197b", "", ""),  # a second, unsourced row for a sourced indicator
    ("i200o", "Q_A", ""),
    ("i200o", "Q_B", ""),  # two sources: combined as "any"
    ("i183o", "Q_X", ""),  # pyCrossVA's name; InterVA-5 calls it i183a
    ("i104o", "", ""),  # no WHO 2012 source
)
ORDER = ("i019b", "i022l", "i104o", "i183a", "i197b", "i200o", "i459o")
ALL_NO = {
    "Q_LAST": "no",
    "Q_FEMALE": "no",
    "Q_AGE": "no",
    "Q_PAIN": "no",
    "Q_A": "no",
    "Q_B": "no",
    "Q_X": "no",
}


def _write_mapping(path: Path, rules=RULES, relationship="eq", condition="yes") -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(MAPPING_HEADER)
        for indicator, question, prerequisite in rules:
            sourced = bool(question)
            writer.writerow(
                (
                    indicator,
                    f"doc {indicator}",
                    question,
                    f"doc {question}" if sourced else "",
                    relationship if sourced else "",
                    condition if sourced else "",
                    prerequisite,
                    "" if sourced else "not found in 2012 questionnaire",
                )
            )
    return path


@pytest.fixture
def mapping(tmp_path):
    return build_mapping(read_rules(_write_mapping(tmp_path / "mapping.csv")), ORDER)


def _codes(mapping, **answers) -> dict[str, str]:
    return dict(zip(ORDER, convert_answers({**ALL_NO, **answers}, mapping), strict=True))


# -- one rule --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer, code", [("yes", "y"), ("no", "n"), ("dk", "."), ("ref", "."), ("", ".")]
)
def test_an_answer_becomes_present_absent_or_missing(mapping, answer, code):
    assert _codes(mapping, Q_LAST=answer)["i459o"] == code


def test_a_value_outside_who_2012_coding_is_refused(mapping):
    with pytest.raises(ConvertError, match="not WHO 2012 export coding"):
        convert_answers({**ALL_NO, "Q_LAST": "Yes"}, mapping)


def test_a_missing_question_is_refused(mapping):
    answers = dict(ALL_NO)
    del answers["Q_PAIN"]
    with pytest.raises(ConvertError, match="no answer for Q_PAIN"):
        convert_answers(answers, mapping)


# -- prerequisites, as pyCrossVA applies them -------------------------------------------


@pytest.mark.parametrize(
    "female, age, code",
    [
        ("yes", "yes", "y"),
        ("yes", "no", "n"),
        ("no", "yes", "n"),  # prerequisite absent: absent, whatever the answer
        ("dk", "yes", "."),  # prerequisite missing and answer yes: missing
        ("dk", "no", "n"),  # answer no: absent, even with the prerequisite missing
        ("yes", "dk", "."),
        ("no", "dk", "n"),
    ],
)
def test_a_prerequisite_gates_its_indicator(mapping, female, age, code):
    assert _codes(mapping, Q_FEMALE=female, Q_AGE=age)["i022l"] == code


# -- several rules for one indicator ----------------------------------------------------


@pytest.mark.parametrize(
    "a, b, code",
    [
        ("yes", "no", "y"),
        ("dk", "yes", "y"),
        ("no", "no", "n"),
        ("no", "dk", "n"),  # a known absence beats a missing answer
        ("dk", "", "."),  # missing only when every source is missing
    ],
)
def test_several_rules_for_one_indicator_combine_as_any(mapping, a, b, code):
    assert _codes(mapping, Q_A=a, Q_B=b)["i200o"] == code


def test_an_unsourced_row_does_not_change_a_sourced_indicator(mapping):
    assert _codes(mapping, Q_PAIN="no")["i197b"] == "n"
    assert _codes(mapping, Q_PAIN="yes")["i197b"] == "y"


# -- missing, never absent; InterVA-5's names and order ---------------------------------


def test_an_indicator_with_no_source_is_always_missing_never_absent(mapping):
    for answer in ("yes", "no", "dk", ""):
        answers = {question: answer for question in ALL_NO}
        assert _codes(mapping, **answers)["i104o"] == "."
    assert mapping.unsourced == ("i104o",)


def test_columns_follow_interva5_order_and_names(mapping):
    assert mapping.order == ORDER
    assert "i183o" not in mapping.order
    assert _codes(mapping, Q_X="yes")["i183a"] == "y"
    assert mapping.questions == ("Q_A", "Q_AGE", "Q_B", "Q_FEMALE", "Q_LAST", "Q_PAIN", "Q_X")


# -- refusing what cannot be followed ---------------------------------------------------


def test_a_who2012_mapping_may_only_compare_answers_it_has(tmp_path):
    """A WHO 2012 export answers in words, so its rules can ask for yes or no and nothing else.
    A numeric comparison in such a mapping means the file is not what this format reads."""
    with pytest.raises(ConvertError, match="use \\['eq'\\], not 'ge'"):
        read_rules(_write_mapping(tmp_path / "m.csv", relationship="ge", condition="3"))
    with pytest.raises(ConvertError, match="not a WHO 2012 condition"):
        read_rules(_write_mapping(tmp_path / "m2.csv", condition="maybe"))


def test_a_who2012_rule_may_ask_for_no(tmp_path):
    """`eq no` is a rule this format can follow: present exactly when the answer is no. The
    shipped mapping never uses it, but reading it wrongly would be worse than reading it."""
    mapping = build_mapping(
        read_rules(_write_mapping(tmp_path / "m.csv", condition="no")), ORDER
    )
    codes = dict(zip(ORDER, convert_answers({**ALL_NO}, mapping), strict=True))
    assert codes["i197b"] == "y"  # every answer is "no", so a `eq no` rule is present


def test_a_prerequisite_defined_later_is_refused(tmp_path):
    rules = (("i022l", "Q_AGE", "i019b"), ("i019b", "Q_FEMALE", ""))
    with pytest.raises(ConvertError, match="not an earlier indicator"):
        read_rules(_write_mapping(tmp_path / "m.csv", rules=rules))


def test_an_unsourced_row_with_a_condition_is_refused(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text(",".join(MAPPING_HEADER) + "\ni104o,doc,,,eq,yes,,\n", encoding="utf-8")
    with pytest.raises(ConvertError, match="has no source question but has"):
        read_rules(path)


def test_a_mapping_without_the_expected_columns_is_refused(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("New Column Name,Source Column ID\ni104o,\n", encoding="utf-8")
    with pytest.raises(ConvertError, match="lacks column"):
        read_rules(path)


def test_the_mapping_and_interva5_must_name_the_same_indicators(tmp_path):
    rules = read_rules(_write_mapping(tmp_path / "m.csv"))
    with pytest.raises(ConvertError, match="disagree on the indicators"):
        build_mapping(rules, (*ORDER[:-1], "i999o"))
    with pytest.raises(ConvertError, match="repeats"):
        build_mapping(rules, (*ORDER, "i019b"))


def test_interva5s_own_input_checks_are_applied_before_writing(mapping):
    with pytest.raises(ConvertError, match="reads 353 indicators"):
        check_interva5_shape(mapping)


# -- the data file ----------------------------------------------------------------------


def _fixture_mapping(tmp_path, questions=QUESTIONS):
    rules = tuple((f"i{100 + i}o", q, "") for i, q in enumerate(questions))
    order = tuple(f"i{100 + i}o" for i in range(len(questions)))
    return build_mapping(read_rules(_write_mapping(tmp_path / "m.csv", rules=rules)), order)


def test_every_record_of_the_data_file_is_converted(tmp_path):
    dataset = load_dataset(write_data_file(tmp_path / "data.csv"), SPACE)
    table = convert_dataset(dataset, _fixture_mapping(tmp_path))
    assert table.record_ids == dataset.record_ids
    first = dataset.records[0]
    expected = tuple("y" if a == "yes" else "n" for a in first.answers)
    assert table.rows[0] == expected


def test_a_data_file_without_a_question_the_rules_read_is_refused(tmp_path):
    dataset = load_dataset(write_data_file(tmp_path / "data.csv"), SPACE)
    with pytest.raises(ConvertError, match="lacks 1 WHO 2012 question"):
        convert_dataset(dataset, _fixture_mapping(tmp_path, (*QUESTIONS, "9Z999")))


# -- writing ----------------------------------------------------------------------------


def _write(tmp_path, **kwargs):
    data = write_data_file(tmp_path / "data.csv")
    mapping = _fixture_mapping(tmp_path)
    table = convert_dataset(load_dataset(data, SPACE), mapping)
    out = tmp_path / "out" / "who2016_indicators.csv"
    return data, table, write_who2016(table, out, mapping=mapping, source=data, **kwargs)


def test_the_file_is_id_then_the_indicators_with_lf_line_endings(tmp_path):
    _, table, (csv_path, _) = _write(tmp_path)
    raw = csv_path.read_bytes()
    assert b"\r\n" not in raw
    rows = list(csv.reader(raw.decode("utf-8").splitlines()))
    assert rows[0] == ["ID", *table.indicators]
    assert rows[1] == [table.record_ids[0], *table.rows[0]]
    assert len(rows) == 1 + len(table.rows)
    assert not any(cell == "" for row in rows[1:] for cell in row[1:])


def test_the_meta_file_records_hashes_and_aggregates_but_no_record_id(tmp_path):
    data, table, (csv_path, meta_path) = _write(tmp_path)
    assert meta_path == meta_path_for(csv_path)
    text = meta_path.read_text(encoding="utf-8")
    meta = yaml.safe_load(text)
    assert meta["verified"] is False
    assert meta["source"]["sha256"] == who2016.sha256_file(data)
    assert meta["output"]["sha256"] == who2016.sha256_file(csv_path)
    assert meta["records"]["converted"] == len(table.rows)
    assert meta["mapping"]["commit"] == who2016.WHO2012_TO_INTERVA5.commit
    assert sum(meta["value_counts"].values()) == len(table.rows) * len(table.indicators)
    assert not any(record_id in text for record_id in table.record_ids)


def test_an_existing_file_is_not_replaced_unless_asked(tmp_path):
    data, table, (csv_path, _) = _write(tmp_path)
    mapping = _fixture_mapping(tmp_path)
    with pytest.raises(ConvertError, match="already exists"):
        write_who2016(table, csv_path, mapping=mapping, source=data)
    write_who2016(table, csv_path, mapping=mapping, source=data, overwrite=True)


def test_the_file_is_never_written_inside_the_repository(tmp_path):
    data = write_data_file(tmp_path / "data.csv")
    mapping = _fixture_mapping(tmp_path)
    table = convert_dataset(load_dataset(data, SPACE), mapping)
    target = REPO_ROOT / "who2016_indicators.csv"
    with pytest.raises(InsideRepositoryError):
        write_who2016(table, target, mapping=mapping, source=data)
    assert not target.exists()


# -- the command ------------------------------------------------------------------------


def test_va_convert_who2016_writes_beside_the_data_file(tmp_path, monkeypatch, capsys):
    data = write_data_file(tmp_path / "data.csv")
    mapping = _fixture_mapping(tmp_path)
    monkeypatch.setattr(who2016, "load_mapping", lambda download=True, answers=None: mapping)
    args = ["convert", "who2016", "--data", str(data), "--label-space", SPACE.id]

    assert main(args) == 0
    out = capsys.readouterr().out
    assert (tmp_path / "who2016_indicators.csv").exists()
    assert (tmp_path / "who2016_indicators.meta.yaml").exists()
    assert "70 records converted" in out
    assert "UNVERIFIED" in out

    assert main(args) == 1
    assert "already exists" in capsys.readouterr().err
    assert main([*args, "--overwrite"]) == 0


def test_va_convert_who2016_refuses_an_output_inside_the_repository(tmp_path, capsys):
    data = write_data_file(tmp_path / "data.csv")
    code = main(
        [
            "convert",
            "who2016",
            "--data",
            str(data),
            "--label-space",
            SPACE.id,
            "--out",
            str(REPO_ROOT / "who2016_indicators.csv"),
        ]
    )
    assert code == 2
    assert "inside the repository" in capsys.readouterr().err


# -- the real pinned inputs, where they are cached --------------------------------------


@pytest.fixture(scope="module")
def real_mapping():
    pytest.importorskip("rdata")
    for artifact in (who2016.WHO2012_TO_INTERVA5, who2016.INTERVA5_SAMPLE):
        if not artifact.cached_path().exists():
            pytest.skip("pinned WHO 2016 inputs are not cached; run `va convert who2016` once")
    return who2016.load_mapping(download=False)


def test_the_real_mapping_covers_interva5s_353_indicators(real_mapping):
    assert len(real_mapping.order) == 353
    assert real_mapping.order[0] == "i004a"
    assert real_mapping.order[-1] == "i459o"
    assert "i183a" in real_mapping.order
    assert len(real_mapping.sourced) == 246
    assert len(real_mapping.unsourced) == 107
    assert len(real_mapping.questions) == 237


def test_the_real_prerequisites_are_sex_and_age(real_mapping):
    gated = {(r.indicator, r.prerequisite) for r in real_mapping.rules if r.prerequisite}
    assert gated == {
        ("i022h", "i022g"),
        ("i022i", "i022g"),
        ("i022j", "i022g"),
        ("i022k", "i022g"),
        ("i022l", "i019b"),
        ("i022m", "i019b"),
        ("i022n", "i019b"),
    }


def test_the_real_rules_read_only_questions_the_format_twin_writes(real_mapping):
    from va.synth.inputs import WHO2012_MOCK_EXPORT

    if not WHO2012_MOCK_EXPORT.cached_path().exists():
        pytest.skip("pyCrossVA's mock WHO 2012 export is not cached")
    with WHO2012_MOCK_EXPORT.cached_path().open(encoding="utf-8-sig", newline="") as fh:
        header = {cell.strip() for cell in next(csv.reader(fh))}
    assert set(real_mapping.questions) <= header
