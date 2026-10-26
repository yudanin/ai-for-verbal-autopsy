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
