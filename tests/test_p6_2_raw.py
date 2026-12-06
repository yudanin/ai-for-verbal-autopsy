"""P6.2.2: the raw questionnaire verbalised — the codebook-driven rules R1 and R3, the side
table, and the command."""

from __future__ import annotations

import csv
import json

import pytest

from test_p6_2 import TEXTS, QuestionnaireBackend, _cli_data
from twin_fixture import QUESTIONS, rows, write_data_file
from va.ingest import load_dataset
from va.labels import get_label_space
from va.verbalize import (
    RAW_FULL,
    RAW_POSITIVES,
    RawQuestion,
    RawVerbaliser,
    VerbaliseError,
    duration_text,
    read_raw_answers,
    read_raw_codebook,
    sample_raw_prompt,
)

SPACE = get_label_space("rakai_study34")
RAW_QUESTIONS = (
    RawQuestion("a1_01_10", "Did Decedent Have Hypertension?", "yes/no"),
    RawQuestion("a2_02", "Did [name] have a fever?", "yes/no"),
    RawQuestion("a2_03", "How many days did the fever last?", "number", "days"),
    RawQuestion("a2_05", "What was the pattern of fever?", "category"),
    RawQuestion("a2_09_1b", "Where was the rash located? [other, specified]", "text"),
    RawQuestion("a2_76", "For how long did the loss of consciousness last?", "number", "days"),
    RawQuestion("a4_04", "How many cigarettes did [name] smoke daily?", "number", "cigarettes"),
    RawQuestion("a5_01_8", "Decedent did not suffer any injuries", "yes/no"),
)
ROW = {
    "a1_01_10": "No",
    "a2_02": "Yes",
    "a2_03": "90",
    "a2_05": "On and Off",
    "a2_09_1b": "",
    "a2_76": ".0416667",
    "a4_04": "0",
    "a5_01_8": "Don't Know",
}


def test_durations_read_as_the_family_would_say_them():
    assert duration_text("90", "days") == "90 days (about 3 months)"
    assert duration_text("14", "days") == "14 days"
    assert duration_text("1", "days") == "1 day"
    assert duration_text(".0416667", "days") == "about 1 hour"
    assert duration_text(".125", "days") == "about 3 hours"
    assert duration_text(".0034722", "days") == "about 5 minutes"
    assert duration_text("20", "cigarettes") == "20 cigarettes"
    assert duration_text("5", "") == "5"
    assert duration_text("abc", "days") == "abc"


def test_r1_states_only_informative_answers_and_r3_states_everything():
    r1 = RawVerbaliser(RAW_POSITIVES, RAW_QUESTIONS, {"x": ROW})
    text = r1.questionnaire(ROW)
    lines = text.splitlines()
    assert lines[1] == "- Conditions diagnosed before the final illness: none."
    assert lines[2] == (
        "- Signs and symptoms of the final illness: Did the deceased have a fever; "
        "How many days did the fever last: 90 days (about 3 months); "
        "What was the pattern of fever: On and Off; "
        "For how long did the loss of consciousness last: about 1 hour."
    )
    assert "cigarettes" not in text and "Injuries and accidents: none." in text

    r3 = RawVerbaliser(RAW_FULL, RAW_QUESTIONS, {"x": ROW})
    full = r3.questionnaire(ROW)
    assert "Did Decedent Have Hypertension: no" in full
    assert "Where was the rash located? [other, specified]: not asked" in full
    assert "How many cigarettes did the deceased smoke daily: 0 cigarettes" in full
    assert "Decedent did not suffer any injuries: not known" in full
    assert r1.hash != r3.hash
    assert r1.hash == RawVerbaliser(RAW_POSITIVES, RAW_QUESTIONS, {}).hash  # answers not hashed
    other = (*RAW_QUESTIONS[:-1], RawQuestion("a5_01_8", "Other wording", "yes/no"))
    assert r1.hash != RawVerbaliser(RAW_POSITIVES, other, {}).hash


def test_the_side_table_must_cover_every_record_and_the_sample_is_fabricated():
    v = RawVerbaliser(RAW_POSITIVES, RAW_QUESTIONS, {"x": ROW})
    v.check_covers(["x"])
    with pytest.raises(VerbaliseError, match="no raw questionnaire row"):
        v.check_covers(["x", "y"])

    class R:
        record_id = "x"

    assert v.questionnaire_of(R()) == v.questionnaire(ROW)
    sample = sample_raw_prompt(RawVerbaliser(RAW_FULL, RAW_QUESTIONS, {}))
    assert sample.startswith("DEMOGRAPHICS: 58-year-old female, site Example.")
    assert "How many days did the fever last: 10 days" in sample
    with pytest.raises(VerbaliseError, match="unknown raw verbalisation rule"):
        RawVerbaliser("V1", RAW_QUESTIONS, {})


def _raw_export(tmp_path, data):
    """A raw side table and codebook for the twin: each question becomes a yes/no column with
    the harness answer, plus one duration column."""
    dataset = load_dataset(data, SPACE)
    codebook = tmp_path / "raw_codebook.csv"
    with codebook.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["variable", "question", "type", "unit"])
        for q in QUESTIONS:
            writer.writerow([q, TEXTS[q], "yes/no", ""])
        writer.writerow(["a2_01", "For how long was [name] ill?", "number", "days"])
    table = tmp_path / "raw_answers.csv"
    words = {"yes": "Yes", "no": "No", "dk": "Don't Know", "ref": "Refused to Answer", "": ""}
    with table.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sid", *QUESTIONS, "a2_01"])
        for record in dataset.records:
            writer.writerow([record.record_id, *(words[a] for a in record.answers), "30"])
    return table, codebook


def test_the_raw_readers_check_their_columns(tmp_path):
    data = write_data_file(tmp_path / "data.csv", rows())
    table, codebook = _raw_export(tmp_path, data)
    questions = read_raw_codebook(codebook)
    assert [q.variable for q in questions] == [*QUESTIONS, "a2_01"]
    assert questions[-1].kind == "number" and questions[-1].unit == "days"
    answers = read_raw_answers(table, questions)
    assert answers["RAK-00001"]["a2_01"] == "30"
    with pytest.raises(VerbaliseError, match="codebook column"):
        read_raw_answers(table, (*questions, RawQuestion("a9_99", "x", "yes/no")))
    bad = tmp_path / "bad.csv"
    bad.write_text("variable,question\na1,x\n", encoding="utf-8")
    with pytest.raises(VerbaliseError, match="not a raw codebook"):
        read_raw_codebook(bad)


def test_va_run_p6_2_2_stores_a_separate_run_from_the_raw_export(tmp_path, monkeypatch, capsys):
    import va.cli_llm as cli_llm
    from va.cli import main

    class RawBackend(QuestionnaireBackend):
        """Reads the cause off the raw questionnaire under R1 (the yes statements) or R3."""

        def chat(self, model, system, user, *, decoding, max_tokens=None, schema=None):
            full = "[Conditions diagnosed" in user
            marker = ": yes" if full else ""
            rewritten = user
            for q in QUESTIONS:
                # Make the raw wording look like the coded one the parent class parses.
                rewritten = rewritten.replace(
                    f"{TEXTS[q].rstrip('?')}{marker}", f"Was there sign {q}{marker}"
                )
            return super().chat(
                model, system, rewritten, decoding=decoding, max_tokens=max_tokens, schema=schema
            )

    backend = RawBackend()
    monkeypatch.setattr(cli_llm, "backend_from_env", lambda: backend)
    data, folds, _ = _cli_data(tmp_path)
    table, raw_codebook = _raw_export(tmp_path, data)
    prompt = tmp_path / "p6_2_t.txt"
    prompt.write_text(
        "[system]\n{cause_list}\n{redaction_tokens}\n"
        "[user]\n{demographics}\n{questionnaire}\nNARRATIVE:\n{narrative}\n",
        encoding="utf-8",
    )
    results = tmp_path / "results"
    capsys.readouterr()
    assert (
        main(
            [
                "run",
                "p6.2.2",
                "--data",
                str(data),
                "--label-space",
                SPACE.id,
                "--folds",
                str(folds),
                "--raw-answers",
                str(table),
                "--raw-codebook",
                str(raw_codebook),
                "--prompt",
                str(prompt),
                "--cache",
                str(tmp_path / "cache"),
                "--results",
                str(results),
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "stored P6.2.2-ministral3-14b in" in printed
    [record_path] = results.glob("P6.2.2-ministral3-14b/*/*/prompted.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["config"]["pipeline"] == "P6.2.2-ministral3-14b"
    assert record["config"]["verbalisation"]["source"].startswith("raw questionnaire")
    assert set(record["sample_prompts"]) == {"R1", "R3"}
    assert "ill: 14 days" in record["sample_prompts"]["R3"]
    assert all(f["chosen"] in ("R1", "R3") for f in record["fits"])
    # The smoke test under R3.
    assert (
        main(
            [
                "llm",
                "smoke",
                "--arm",
                "p6.2.2",
                "--rule",
                "R3",
                "--data",
                str(data),
                "--label-space",
                SPACE.id,
                "--folds",
                str(folds),
                "--raw-answers",
                str(table),
                "--raw-codebook",
                str(raw_codebook),
                "--prompt",
                str(prompt),
                "--cache",
                str(tmp_path / "cache"),
                "--n",
                "2",
            ]
        )
        == 0
    )
    assert "rule R3" in capsys.readouterr().out
