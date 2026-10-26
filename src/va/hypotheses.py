"""The hypothesis tests, run once on stored predictions and kept beside the runs they read.

``va hypotheses`` runs H1 and H5 (HARNESS.md §6) on the pooled outer folds, and, when asked, the
separate, labelled test of the hosted-model variants (docs/decisions.md,
``h1-claude-secondary-test``). With ``--save`` it writes the verdicts to
``<results>/hypothesis_tests.json``; the run viewer's summary carries that file (:mod:`va.report`).
The file holds aggregates only: differences, intervals, p-values and verdicts, with the model ids
and config hashes they were computed from. Nothing is re-run and the holdout is never read.

A saved result belongs to one fold scheme and to the runs it names. When a named run is no longer
in the store (a re-run gets a new config hash), the summary marks the result stale.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from va.cv import ArmRun, pool_outer
from va.labels import LabelSpace
from va.metrics.inference import (
    BOOTSTRAP_SEED,
    CLAUDE_FAMILY,
    H1_FAMILY,
    H1_LEVEL,
    H1_MARGIN,
    H5_CSMF_MARGIN,
    H5_LEVEL,
    N_BOOTSTRAP,
    H1Result,
    H5Result,
    Interval,
    h1_claude_decision,
    h1_decision,
    h5_claude_decision,
    h5_decision,
)
from va.policy import ANSWER_ALWAYS
from va.score import pick_comparators, pooled_comparator

#: Where a saved result lives, under the result store's root.
HYPOTHESES_FILE = "hypothesis_tests.json"
HYPOTHESES_FORMAT = "va-hypothesis-tests-1"


def run_tests(
    runs: Mapping[str, ArmRun],
    configs: Mapping[str, str],
    family: Mapping[str, str],
    comparators: list[str],
    truth: Mapping[str, str],
    label_space: LabelSpace,
    *,
    claude: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Pick each fold's comparator, run H1 and H5 for ``family`` and, when ``claude`` is given,
    the hosted-model test; return the record :func:`save` writes.

    ``runs`` maps every stored model id named in ``family``, ``claude`` and ``comparators`` to its
    run, and ``configs`` maps each to its config hash.
    """
    candidates = {model: runs[model] for model in comparators}
    picks = pick_comparators(candidates, truth, label_space)
    comparator = ANSWER_ALWAYS.apply(pooled_comparator(candidates, picks, label_space))

    def pooled(members: Mapping[str, str]):
        return {
            name: ANSWER_ALWAYS.apply(pool_outer(runs[model].outer, label_space))
            for name, model in members.items()
        }

    tests = [
        _test(
            "H1",
            "Pre-registered: open-weight models",
            family,
            H1_FAMILY,
            h1_decision(pooled(family), comparator, truth, label_space),
            h5_decision(pooled(family), comparator, truth, label_space),
            configs,
        )
    ]
    if claude:
        tests.append(
            _test(
                "Claude",
                "Hosted model: a separate test, added after the open-model results",
                claude,
                CLAUDE_FAMILY,
                h1_claude_decision(pooled(claude), comparator, truth, label_space),
                h5_claude_decision(pooled(claude), comparator, truth, label_space),
                configs,
            )
        )
    some_run = next(iter(runs.values()))
    return {
        "format": HYPOTHESES_FORMAT,
        "created_at": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
        "fold_scheme_hash": some_run.fold_scheme_hash,
        "label_space": label_space.id,
        "settings": {
            "h1_margin": H1_MARGIN,
            "h5_margin": H5_CSMF_MARGIN,
            "level": H1_LEVEL,
            "h5_level": H5_LEVEL,
            "n_bootstrap": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
        },
        "comparator_pool": [{"model_id": m, "config_hash": configs[m]} for m in comparators],
        "comparator_picks": list(picks),
        "tests": tests,
    }


def _test(
    key: str,
    label: str,
    members: Mapping[str, str],
    order: tuple[str, ...],
    h1: Mapping[str, H1Result],
    h5: Mapping[str, H5Result],
    configs: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "members": [
            {
                "member": name,
                "model_id": members[name],
                "config_hash": configs[members[name]],
                "h1": {
                    **_interval(h1[name].interval),
                    "p_value": h1[name].p_value,
                    "adjusted": h1[name].adjusted,
                    "outcome": str(h1[name].outcome),
                },
                "h5": {**_interval(h5[name].interval), "non_inferior": h5[name].non_inferior},
            }
            for name in order
        ],
    }


def _interval(interval: Interval) -> dict[str, float]:
    return {
        "estimate": interval.estimate,
        "low": interval.low,
        "high": interval.high,
        "level": interval.level,
    }


def save(results: str | Path, record: Mapping[str, Any]) -> Path:
    path = Path(results) / HYPOTHESES_FILE
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load(
    results: str | Path, fold_scheme_hash: str, stored: Mapping[str, Path]
) -> dict[str, Any] | None:
    """The saved result for this fold scheme, or ``None``. ``stored`` is the store's runs
    (:func:`va.store.find_arm_runs`); a result naming a run that is no longer there is marked
    ``stale``."""
    path = Path(results) / HYPOTHESES_FILE
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record.get("format") != HYPOTHESES_FORMAT
        or record.get("fold_scheme_hash") != fold_scheme_hash
    ):
        return None
    present = {
        (directory.parent.parent.name, directory.parent.name) for directory in stored.values()
    }
    named = [*record["comparator_pool"], *(m for t in record["tests"] for m in t["members"])]
    record["stale"] = any(
        (entry["model_id"].split("@", 1)[0], entry["config_hash"]) not in present for entry in named
    )
    return record


def describe(record: Mapping[str, Any]) -> list[str]:
    """The lines ``va hypotheses`` prints: the picks and each verdict, nothing per record."""
    lines = [f"comparator picks by outer fold: {', '.join(record['comparator_picks'])}"]
    for test in record["tests"]:
        lines.append(f"{test['key']}: {test['label']}")
        for m in test["members"]:
            h1, h5 = m["h1"], m["h5"]
            lines.append(
                f"  {m['member']} ({m['model_id']}): agreement {100 * h1['estimate']:+.1f} "
                f"({100 * h1['low']:+.1f} to {100 * h1['high']:+.1f}) {h1['outcome']}, "
                f"adjusted p {h1['adjusted']:.4f}; CSMF accuracy {100 * h5['estimate']:+.1f} "
                f"({100 * h5['low']:+.1f} to {100 * h5['high']:+.1f}) "
                f"{'holds' if h5['non_inferior'] else 'fails'}"
            )
    return lines
