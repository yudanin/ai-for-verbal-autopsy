"""The saved hypothesis tests (va.hypotheses): what is written, when it is read, and what the
viewer shows."""

from __future__ import annotations

import json
from pathlib import Path

from va.hypotheses import HYPOTHESES_FILE, HYPOTHESES_FORMAT, describe, load, save

PAGE = Path(__file__).resolve().parents[1] / "src" / "va" / "site_page.html"


def _record(fold="abc", config="c1"):
    interval = {"estimate": 0.065, "low": 0.051, "high": 0.080, "level": 0.975}
    member = {
        "member": "P6.1",
        "model_id": "P6.1.4",
        "config_hash": config,
        "h1": {**interval, "p_value": 0.0001, "adjusted": 0.0002, "outcome": "superior"},
        "h5": {**interval, "non_inferior": True},
    }
    return {
        "format": HYPOTHESES_FORMAT,
        "created_at": "2026-10-26T00:00:00+00:00",
        "fold_scheme_hash": fold,
        "label_space": "phmrc_adult_gs34",
        "settings": {
            "h1_margin": 0.03,
            "h5_margin": 0.05,
            "level": 0.975,
            "h5_level": 0.975,
            "n_bootstrap": 10000,
            "seed": 0,
        },
        "comparator_pool": [{"model_id": "P3", "config_hash": "p3"}],
        "comparator_picks": ["P3"] * 5,
        "tests": [{"key": "H1", "label": "Pre-registered", "members": [member]}],
    }


def _store(tmp_path, *runs):
    """find_arm_runs' shape: <root>/<model>/<config>/<fold scheme>."""
    out = {}
    for model, config in runs:
        directory = tmp_path / model / config / "abc"
        directory.mkdir(parents=True)
        out[model] = directory
    return out


def test_a_saved_result_loads_for_its_fold_scheme_only_and_holds_aggregates(tmp_path):
    path = save(tmp_path, _record())
    assert path.name == HYPOTHESES_FILE
    stored = _store(tmp_path, ("P6.1.4", "c1"), ("P3", "p3"))
    loaded = load(tmp_path, "abc", stored)
    assert loaded["stale"] is False
    assert loaded["tests"][0]["members"][0]["h1"]["outcome"] == "superior"
    assert load(tmp_path, "other", stored) is None
    assert load(tmp_path / "missing", "abc", stored) is None
    text = json.dumps(loaded)
    assert "record_id" not in text and "holdout" not in text


def test_a_result_naming_a_replaced_run_is_marked_stale(tmp_path):
    save(tmp_path, _record(config="old"))
    stored = _store(tmp_path, ("P6.1.4", "new"), ("P3", "p3"))
    assert load(tmp_path, "abc", stored)["stale"] is True


def test_the_printed_lines_are_verdicts_and_never_a_record():
    lines = describe(_record())
    assert lines[0] == "comparator picks by outer fold: P3, P3, P3, P3, P3"
    assert "+6.5 (+5.1 to +8.0) superior" in lines[2] and "holds" in lines[2]


def test_the_page_shows_the_saved_tests_above_the_pipelines():
    page = PAGE.read_text(encoding="utf-8")
    assert 'return section("Hypothesis tests",' in page
    assert "if (!record) return null;" in page
    assert "const tests = hypothesisSection();" in page
    assert page.index("const tests = hypothesisSection();") < page.index(
        'parts.push(section("Pipelines",'
    )
    assert "Nothing was re-run for the tests; the holdout was not used." in page
    assert "run va hypotheses again before reporting them" in page


def _with_secondary(record, control_config="c0"):
    interval = {"estimate": 0.04, "low": 0.02, "high": 0.06, "level": 0.975}
    result = {
        **interval,
        "n": 2499,
        "p_value": 0.0001,
        "adjusted": 0.0003,
        "outcome": "supported",
        "clears_reference": False,
        "guards": {"tested": {"sensitivity": 0.5}},
    }
    return {
        **record,
        "secondary": {
            "label": "Secondary: H2–H4",
            "tested": {"model_id": "P6.1.4", "config_hash": "c1"},
            "control": {"model_id": "P6.1.0", "config_hash": control_config},
            "settings": {"margin": 0.0, "level": 0.975, "alpha": 0.025, "reference_margin": 0.03},
            "results": [{**result, "hypothesis": h} for h in ("H2", "H3", "H4")],
            "pairs": [
                {
                    "name": "fine-tuned",
                    "a": {"model_id": "P6.3", "config_hash": "c6"},
                    "b": {"model_id": "comparator", "config_hash": None},
                    **{h: {**interval, "n": 10} for h in ("H2", "H3", "H4")},
                }
            ],
        },
    }


def test_the_secondary_family_is_printed_and_its_runs_are_checked_for_staleness(tmp_path):
    record = _with_secondary(_record())
    lines = describe(record)
    h2 = "  H2 (2499 records): agreement +4.0 (+2.0 to +6.0) supported"
    assert any(line.startswith(h2) for line in lines)
    assert any("H4 (2499 records): ECE" in line for line in lines)
    assert any(line.startswith("  fine-tuned (P6.3 vs comparator): H2 +4.0") for line in lines)
    save(tmp_path, record)
    stored = _store(tmp_path, ("P6.1.4", "c1"), ("P3", "p3"), ("P6.1.0", "c0"), ("P6.3", "c6"))
    assert load(tmp_path, "abc", stored)["stale"] is False
    save(tmp_path, _with_secondary(_record(), control_config="old"))
    assert load(tmp_path, "abc", stored)["stale"] is True


def test_the_page_lists_h1_to_h5_with_the_best_open_pipeline_and_a_window_of_the_rest():
    page = PAGE.read_text(encoding="utf-8")
    # One row per hypothesis, in order; the headline is the highest lower bound among the
    # formally tested open-model pipelines; hosted ones only in the window.
    keys = [page.index(f'  {k}: {{ family: "') for k in ("H1", "H2", "H3", "H4", "H5")]
    assert keys == sorted(keys)
    assert "const formal = rows.filter((r) => r.tested);" in page
    assert 'add(claude, "Hosted, separate test", false);' in page
    assert 'table(["Hypothesis", "Verdict", "Best pipeline"' in page
    assert "Other pipelines… (${others})" in page and "dialog.showModal();" in page
    # The disclosure h2-h4-tests requires, and the Brier score explained.
    assert "Every run's ECE was visible in this viewer before H4 was fixed." in page
    assert '"Brier": "Brier score:' in page


def test_the_pipelines_table_keeps_p6_1_0_and_hides_the_control_h4_reads():
    page = PAGE.read_text(encoding="utf-8")
    hidden = page[page.index("const HIDDEN_FROM_TABLE") :].split("\n", 1)[0]
    assert '"P6.1.0-trained"' in hidden and '"P6.1.0"' not in hidden
