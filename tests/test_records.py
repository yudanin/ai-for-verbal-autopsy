"""The per-record table of a prompted arm's answers: public label spaces only, one row per scored
record, with the answer's status and the model's words from the cache."""

from __future__ import annotations

import json

import pytest

from test_p5 import FakeBackend
from twin_fixture import write_data_file
from va.cv import run_arm
from va.folds import FoldConfig, build_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.llm import AnswerCache, Reply, load_prompt
from va.pipelines.p5_prompted import PromptedLLM
from va.records import (
    ABSTAINED,
    ANSWERED,
    CUT_OFF,
    LISTED_MATCH,
    MISS,
    NO_NARRATIVE,
    RECORDS_FORMAT,
    TOP_MATCH,
    RecordsError,
    record_table,
    record_tables,
)
from va.store import save_arm_run

PHMRC = get_label_space("phmrc_adult_gs34")
CAUSES = ("Stroke", "AIDS", "Malaria")


class PhmrcBackend(FakeBackend):
    """The fake backend on PHMRC causes: the named cause at 0.8 and Stroke at 0.2; ``abstain``
    narratives get every probability 0, as the real model does on an empty narrative."""

    def __init__(self, *, abstain=(), **kwargs):
        super().__init__(**kwargs)
        self.abstain = set(abstain)

    def chat(self, model, system, user, *, decoding, max_tokens=None, schema=None):
        narrative = user.split("Narrative:\n", 1)[1]
        if narrative in self.broken:
            budget = max_tokens or 0
            return Reply('{"reasoning": "loop loop', "length", model, "fp", 30, budget, 0.0)
        named = next((c for c in CAUSES if c in narrative), "Stroke")
        if narrative in self.abstain:
            causes = [{"cause": named, "probability": 0.0}]
            words = {"reasoning": "nothing to read", "rationale": "administrative only"}
        else:
            causes = [{"cause": named, "probability": 0.8}]
            if named != "Stroke":
                causes.append({"cause": "Stroke", "probability": 0.2})
            words = {"reasoning": f"the family named {named}", "rationale": f"{named} fits"}
        return Reply(json.dumps({**words, "causes": causes}), "stop", model, "fp", 30, 20, 0.0)


def _records():
    out = []
    for i in range(1, 46):
        cause = CAUSES[i % 3]
        out.append(
            {
                "sid": f"{i}",
                "study": "phmrc",
                "site": "AP" if i % 2 else "UP",
                "module": "adult",
                "physician_reviewed": "1",
                "physician_cause": cause,
                "year": "2008",
                "sex": "female" if i % 2 else "male",
                "age_years": str(30 + i),
                "3E100": "yes",
                "3E200": "no",
                "3E300": "no",
                "narrative": "" if i == 7 else f"record {i}: the family said {cause}",
            }
        )
    return out


@pytest.fixture
def store(tmp_path):
    data = write_data_file(tmp_path / "data.csv", _records())
    dataset = load_dataset(data, PHMRC)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=PHMRC.id)
    assignment = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
    prompt_path = tmp_path / "p5_test.txt"
    prompt_path.write_text(
        "[system]\n{cause_list}\n{redaction_tokens}\n[user]\nNarrative:\n{narrative}\n",
        encoding="utf-8",
    )
    prompt = load_prompt(prompt_path, PHMRC.causes)
    cache = AnswerCache(tmp_path / "cache")
    backend = PhmrcBackend(
        broken={"record 3: the family said Stroke"}, abstain={"record 4: the family said AIDS"}
    )
    made = []

    def make():
        arm = PromptedLLM(PHMRC, backend=backend, prompt=prompt, cache=cache, concurrency=2)
        made.append(arm)
        return arm

    directory = save_arm_run(run_arm(make, dataset, assignment), tmp_path / "results")
    (directory / "p5.json").write_text(
        json.dumps({"config": made[0].config(), "fits": []}), encoding="utf-8"
    )
    return dataset, assignment, tmp_path / "results", directory, cache


def test_the_table_has_one_row_per_scored_record_with_status_match_and_the_models_words(store):
    dataset, assignment, _, directory, cache = store
    table = record_table(directory, dataset, assignment, cache=cache)
    rows = {row["record_id"]: row for row in table["rows"]}
    assert table["model_id"] == "P5-ministral3-14b" and table["label_space"] == PHMRC.id
    assert set(rows) == set(dataset.labelled_ids)
    holdout = set(assignment.holdout_ids)
    assert {rows[r]["fold"] for r in holdout} == {"holdout"}
    assert all(rows[r]["fold"].startswith("outer-") for r in rows if r not in holdout)

    ordinary = rows["1"]  # AIDS named at 0.8, Stroke listed at 0.2
    assert ordinary["physician_cause"] == "AIDS" and ordinary["model_cause"] == "AIDS"
    assert ordinary["top_probability"] == 0.8 and ordinary["match"] == TOP_MATCH
    assert ordinary["listed"] == [
        {"cause": "AIDS", "probability": 0.8},
        {"cause": "Stroke", "probability": 0.2},
    ]
    assert (ordinary["status"], ordinary["retried"]) == (ANSWERED, False)
    assert ordinary["rationale"] == "AIDS fits" and ordinary["reasoning"] == "the family named AIDS"
    assert ordinary["narrative"] == "record 1: the family said AIDS"
    assert ordinary["narrative_words"] == 6 and ordinary["sex"] == "female"
    assert ordinary["age_years"] == 31.0 and ordinary["site"] == "AP"

    looped = rows["3"]
    assert looped["status"] == CUT_OFF and looped["retried"] is True
    assert looped["model_cause"] is None and looped["listed"] == [] and looped["match"] == MISS
    assert looped["rationale"] is None and looped["reasoning"] is None

    abstained = rows["4"]
    assert abstained["status"] == ABSTAINED and abstained["model_cause"] is None
    assert abstained["rationale"] == "administrative only"

    silent = rows["7"]
    assert silent["status"] == NO_NARRATIVE and silent["narrative"] == ""
    assert silent["model_cause"] is None and silent["match"] == MISS

    # Stroke is listed second for every named record, so a Stroke record whose narrative names
    # Stroke matches on top; nothing here is only "listed" — make one by hand.
    assert all(r["match"] == TOP_MATCH for r in rows.values() if r["status"] == ANSWERED)
    assert LISTED_MATCH == "listed"


def test_the_tables_are_keyed_by_config_hash_and_carry_the_format(store):
    dataset, assignment, results, directory, cache = store
    tables = record_tables(results, dataset, assignment, cache=cache)
    assert tables["format"] == RECORDS_FORMAT
    [config_hash] = tables["runs"]
    assert config_hash == directory.parent.name
    assert len(tables["runs"][config_hash]["rows"]) == len(dataset.labelled_ids)


def test_an_answer_missing_from_the_cache_still_has_a_row_without_the_models_words(store):
    dataset, assignment, _, directory, cache = store
    other = AnswerCache(cache.directory.parent / "empty-cache")
    table = record_table(directory, dataset, assignment, cache=other)
    rows = {r["record_id"]: r for r in table["rows"]}
    assert rows["1"]["model_cause"] == "AIDS" and rows["1"]["status"] == ANSWERED
    assert rows["1"]["rationale"] is None
    assert rows["3"]["status"] == "not in cache" and rows["3"]["model_cause"] is None


def test_the_table_is_refused_for_a_label_space_that_is_not_public(tmp_path):
    rakai = get_label_space("rakai_study34")
    dataset = load_dataset(write_data_file(tmp_path / "data.csv"), rakai)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=rakai.id)
    assignment = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
    with pytest.raises(RecordsError, match="public label space"):
        record_tables(tmp_path / "results", dataset, assignment, cache=AnswerCache(tmp_path / "c"))
