"""P3.2: the coded questionnaire alone, verbalised, in one prompt; P6.2.1 without the narrative."""

from __future__ import annotations

import json
import re

import pytest

from test_p6_2 import TEXTS, QuestionnaireBackend, _cli_data
from twin_fixture import rows, write_data_file
from va.cv import run_arm
from va.folds import FoldConfig, build_folds, read_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.llm import AnswerCache, load_prompt
from va.paths import REPO_ROOT
from va.pipelines.base import NARRATIVE, STRUCTURED, PipelineError
from va.pipelines.null import NullUniform
from va.pipelines.p6_2_fusion import DataLevelFusion, StructuredPrompted
from va.select_a6 import COMPARATOR_ARMS, arm_runs_present, comparator_constraints
from va.store import save_arm_run
from va.verbalize import FULL, POSITIVES_ONLY, Verbaliser

SPACE = get_label_space("rakai_study34")


@pytest.fixture
def dataset(tmp_path):
    return load_dataset(write_data_file(tmp_path / "data.csv", rows()), SPACE)


@pytest.fixture
def assignment(dataset):
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    return build_folds(ids, [dataset.truth[r] for r in ids], config=config)


def _prompt(tmp_path, *, narrative: bool):
    user = "{demographics}\n{questionnaire}\n" + ("NARRATIVE:\n{narrative}\n" if narrative else "")
    path = tmp_path / ("p_with.txt" if narrative else "p_without.txt")
    path.write_text(f"[system]\n{{cause_list}}\n{{redaction_tokens}}\n[user]\n{user}", "utf-8")
    return load_prompt(path, SPACE.causes)


def _arm(tmp_path, dataset, backend, prompt, cls=StructuredPrompted):
    verbalisers = [
        Verbaliser(rule, tuple(dataset.questions), TEXTS) for rule in (POSITIVES_ONLY, FULL)
    ]
    return cls(
        SPACE,
        backend=backend,
        prompt=prompt,
        cache=AnswerCache(tmp_path / "cache"),
        verbalisers=verbalisers,
        concurrency=4,
    )


def test_p3_2_reads_the_questionnaire_alone_and_never_mentions_a_narrative(
    tmp_path, dataset, assignment
):
    backend = QuestionnaireBackend()
    made = []

    def make():
        arm = _arm(tmp_path, dataset, backend, _prompt(tmp_path, narrative=False))
        made.append(arm)
        return arm

    run = run_arm(make, dataset, assignment)
    arm = made[0]
    assert arm.id == "P3.2-ministral3-14b"
    assert arm.capabilities.consumes == frozenset({STRUCTURED})
    assert NARRATIVE not in arm.capabilities.consumes
    assert backend.calls and all(
        "NARRATIVE" not in user and "narrative" not in user.lower() for user in backend.calls
    )
    assert all(arm.chosen in (POSITIVES_ONLY, FULL) for arm in made)
    assert len(run.oof) == assignment.config.n_outer and run.holdout is not None
    assert all("NARRATIVE" not in text for text in arm.sample_prompts().values())
    assert arm.config()["inputs"].startswith("demographics (age, sex, site) and the coded")


def test_each_arm_refuses_the_other_arms_prompt(tmp_path, dataset):
    backend = QuestionnaireBackend()
    with pytest.raises(PipelineError, match="narrative field"):
        _arm(tmp_path, dataset, backend, _prompt(tmp_path, narrative=True))
    with pytest.raises(PipelineError, match=re.escape("{narrative}")):
        _arm(tmp_path, dataset, backend, _prompt(tmp_path, narrative=False), cls=DataLevelFusion)


def test_the_repository_prompt_is_v2_without_the_narrative():
    causes = get_label_space("phmrc_adult_gs34").causes
    p32 = load_prompt(REPO_ROOT / "prompts" / "p3_2_v1.txt", causes)
    p62 = load_prompt(REPO_ROOT / "prompts" / "p6_2_v2.txt", causes)
    assert p32.user_template == "{demographics}\n{questionnaire}"
    assert "narrative" not in p32.system.lower()
    assert p32.answer_fields == p62.answer_fields == ("rationale", "causes")

    def shared(system):
        lines = system.splitlines()
        start, end = lines.index("INPUTS"), lines.index("ANALYSIS FRAMEWORK")
        return [line for line in lines[:start] + lines[end:] if not line.startswith("NARRATIVE:")]

    # Everything but the INPUTS paragraph and the example's narrative line is v2's, word for word.
    assert shared(p32.system) == shared(p62.system)


def test_p3_2_and_p3_3_are_never_the_h1_comparator(tmp_path, dataset, assignment):
    # Store a P3.2 run and a P3.3-named run: neither may become a comparator candidate.
    run = run_arm(
        lambda: _arm(tmp_path, dataset, QuestionnaireBackend(), _prompt(tmp_path, narrative=False)),
        dataset,
        assignment,
    )
    results = tmp_path / "results"
    save_arm_run(run, results)

    class P33Stand(NullUniform):
        id = "P3.3"

    save_arm_run(run_arm(lambda: P33Stand(SPACE), dataset, assignment), results)
    assert COMPARATOR_ARMS == ("P1", "P2", "P3")
    assert arm_runs_present(results, assignment) == []
    assert comparator_constraints(results, dataset, assignment) == {}


def test_va_run_p3_2_stores_its_run_and_record(tmp_path, monkeypatch, capsys):
    import va.cli_llm as cli_llm
    from va.cli import main

    backend = QuestionnaireBackend()
    monkeypatch.setattr(cli_llm, "backend_from_env", lambda: backend)
    data, folds, codebook = _cli_data(tmp_path)
    results = tmp_path / "results"
    args = ["run", "p3.2", "--data", str(data), "--label-space", SPACE.id, "--folds", str(folds)]
    args += ["--codebook", str(codebook), "--cache", str(tmp_path / "cache")]
    assert main([*args, "--results", str(results)]) == 0
    assert "stored P3.2-ministral3-14b in" in capsys.readouterr().out
    [record_path] = results.glob("P3.2-ministral3-14b/*/*/prompted.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    # The repository's P3.2 prompt is the default, and its user template has no narrative.
    assert record["prompt_text"]["user"] == "{demographics}\n{questionnaire}"
    assert set(record["sample_prompts"]) == {"V1", "V3"}
    assert all("NARRATIVE" not in t for t in record["sample_prompts"].values())
    assert all("narrative for record" not in user for user in backend.calls)
    n_holdout = len(read_folds(folds).holdout_ids)
    n_dev = len(load_dataset(data, SPACE).labelled_ids) - n_holdout
    assert len(backend.calls) == 2 * n_dev + n_holdout


def test_p5_refuses_a_prompt_without_a_narrative_field(tmp_path):
    from va.pipelines.p5_prompted import PromptedLLM

    with pytest.raises(PipelineError, match=re.escape("{narrative}")):
        PromptedLLM(
            SPACE,
            backend=QuestionnaireBackend(),
            prompt=_prompt(tmp_path, narrative=False),
            cache=AnswerCache(tmp_path / "cache"),
        )


def test_the_records_table_shows_p3_2_and_counts_every_record_as_asked(tmp_path, monkeypatch):
    import va.cli_llm as cli_llm
    import va.records as records_module
    from va.cli import main
    from va.records import record_tables

    # The fixture's label space is not public; the public-data guard has its own tests.
    monkeypatch.setattr(records_module, "check_records_allowed", lambda dataset: None)

    backend = QuestionnaireBackend()
    monkeypatch.setattr(cli_llm, "backend_from_env", lambda: backend)
    data, folds, codebook = _cli_data(tmp_path)
    results = tmp_path / "results"
    args = ["run", "p3.2", "--data", str(data), "--label-space", SPACE.id, "--folds", str(folds)]
    args += ["--codebook", str(codebook), "--cache", str(tmp_path / "cache")]
    assert main([*args, "--results", str(results)]) == 0
    dataset = load_dataset(data, SPACE)
    tables = record_tables(
        results, dataset, read_folds(folds), cache=AnswerCache(tmp_path / "cache")
    )
    [table] = [t for t in tables["runs"].values() if str(t.get("model_id", "")).startswith("P3.2")]
    rows = table["rows"]
    assert table["model_id"].startswith("P3.2")
    # Records without a narrative were still asked: P3.2 never reads the narrative.
    assert rows and all(row["status"] != "no narrative" for row in rows)
    assert any(not row["narrative"] for row in rows)  # the fixture has records without one
