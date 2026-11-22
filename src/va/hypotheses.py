"""The hypothesis tests, run once on stored predictions and kept beside the runs they read.

``va hypotheses`` runs H1 and H5 (HARNESS.md §6) on the pooled outer folds, and, when asked, the
separate, labelled test of the hosted-model variants (docs/decisions.md,
``h1-claude-secondary-test``) and the secondary family H2–H4 with its descriptive pairs
(``h2-h4-tests``, :mod:`va.metrics.secondary`). With ``--save`` it writes the verdicts to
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
from va.metrics.secondary import (
    GROUP_OF,
    GROUPING,
    REFERENCE_MARGIN,
    SECONDARY_LEVEL,
    SECONDARY_MARGIN,
    SECONDARY_ONE_SIDED_ALPHA,
    describe_pair,
    secondary_decision,
)
from va.policy import ANSWER_ALWAYS
from va.score import pick_comparators, pooled_comparator

#: What a descriptive pair names in place of a stored model: the pooled H1 comparator.
COMPARATOR = "comparator"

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
    secondary: Mapping[str, str] | None = None,
    pairs: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Pick each fold's comparator, run H1 and H5 for ``family`` and, when given, the
    hosted-model test (``claude``), the secondary family (``secondary``: ``tested`` and
    ``control`` model ids) and its descriptive ``pairs`` (name to two model ids, either of which
    may be :data:`COMPARATOR`); return the record :func:`save` writes.

    ``runs`` maps every stored model id named in ``family``, ``claude``, ``secondary``, ``pairs``
    and ``comparators`` to its run, and ``configs`` maps each to its config hash.
    """
    candidates = {model: runs[model] for model in comparators}
    picks = pick_comparators(candidates, truth, label_space)
    comparator = ANSWER_ALWAYS.apply(pooled_comparator(candidates, picks, label_space))

    def pooled_one(model: str):
        if model == COMPARATOR:
            return comparator
        return ANSWER_ALWAYS.apply(pool_outer(runs[model].outer, label_space))

    def pooled(members: Mapping[str, str]):
        return {name: pooled_one(model) for name, model in members.items()}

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
    record_secondary = None
    if secondary:
        results = secondary_decision(
            pooled_one(secondary["tested"]),
            comparator,
            pooled_one(secondary["control"]),
            truth,
            label_space,
        )
        record_secondary = {
            "label": "Secondary: H2–H4, fixed before the comparisons were computed",
            "tested": _named(secondary["tested"], configs),
            "control": _named(secondary["control"], configs),
            "settings": {
                "margin": SECONDARY_MARGIN,
                "level": SECONDARY_LEVEL,
                "alpha": SECONDARY_ONE_SIDED_ALPHA,
                "reference_margin": REFERENCE_MARGIN,
                "grouping": GROUPING.key,
                "groups": dict(GROUP_OF),
            },
            "results": [
                {
                    "hypothesis": r.name,
                    "n": r.n,
                    **_interval(r.interval),
                    "p_value": r.p_value,
                    "adjusted": r.adjusted,
                    "outcome": str(r.outcome),
                    "clears_reference": r.clears_reference,
                    "guards": r.guards,
                }
                for r in results.values()
            ],
            "pairs": [
                {
                    "name": name,
                    "a": _named(a, configs),
                    "b": _named(b, configs),
                    **describe_pair(pooled_one(a), pooled_one(b), truth, label_space),
                }
                for name, (a, b) in (pairs or {}).items()
            ],
        }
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
        **({"secondary": record_secondary} if record_secondary else {}),
    }


def _named(model: str, configs: Mapping[str, str]) -> dict[str, str | None]:
    return {"model_id": model, "config_hash": None if model == COMPARATOR else configs[model]}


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


#: The comparator on the confirmation set: P3, the comparator every outer fold picked.
CONFIRMATION_COMPARATOR = "P3"


def confirmation(
    runs: Mapping[str, ArmRun],
    family: Mapping[str, str],
    truth: Mapping[str, str],
    label_space: LabelSpace,
) -> dict[str, Any]:
    """H1's and H5's figures on the confirmation set (the holdout): each family member against P3,
    in agreement and in resampled CSMF accuracy, with the tests' levels, replicates and seed.

    Descriptive: the confirmation set decides nothing (docs/decisions.md,
    ``confirmation-set-reported-only``). It is read only after the interpretability plan is frozen,
    so the holdout is opened once (``interpretability-plan-frozen``).
    """
    from dataclasses import replace

    import numpy as np

    from va.interpret.data import require_freeze
    from va.metrics.inference import paired_bootstrap, paired_csmf_difference

    require_freeze()
    comparator = runs[CONFIRMATION_COMPARATOR].holdout
    if comparator is None:
        raise ValueError(f"{CONFIRMATION_COMPARATOR} has no holdout set")

    def sorted_set(predictions):
        order = np.argsort(np.array(predictions.record_ids))
        return replace(
            predictions,
            record_ids=tuple(predictions.record_ids[i] for i in order),
            probs=predictions.probs[order],
            abstain=predictions.abstain[order],
        )

    b = sorted_set(comparator)
    causes = label_space.causes
    hits_b = np.array(
        [causes[i] == truth[r] for i, r in zip(b.probs.argmax(axis=1), b.record_ids, strict=True)],
        dtype=float,
    )
    members = []
    for name, model in family.items():
        held = runs[model].holdout
        if held is None:
            raise ValueError(f"{model} has no holdout set")
        a = sorted_set(held)
        if a.record_ids != b.record_ids:
            raise ValueError(f"{model} and {CONFIRMATION_COMPARATOR} differ in holdout records")
        hits_a = np.array(
            [
                causes[i] == truth[r]
                for i, r in zip(a.probs.argmax(axis=1), a.record_ids, strict=True)
            ],
            dtype=float,
        )
        agreement = paired_bootstrap(
            hits_a, hits_b, level=H1_LEVEL, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
        )
        csmf = paired_csmf_difference(
            a, b, truth, label_space, level=H5_LEVEL, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
        )
        members.append(
            {
                "member": name,
                "model_id": model,
                "agreement": {**_interval(agreement), "pipeline": float(hits_a.mean()),
                              "comparator": float(hits_b.mean())},
                "csmf_resampled": _interval(csmf),
            }
        )  # fmt: skip
    return {
        "set": "holdout",
        "n": len(b.record_ids),
        "comparator": CONFIRMATION_COMPARATOR,
        "members": members,
        "decides": "nothing (confirmation-set-reported-only)",
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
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
    if secondary := record.get("secondary"):
        named += [secondary["tested"], secondary["control"]]
        named += [side for pair in secondary["pairs"] for side in (pair["a"], pair["b"])]
    named = [entry for entry in named if entry["model_id"] != COMPARATOR]
    record["stale"] = any(
        (entry["model_id"].split("@", 1)[0], entry["config_hash"]) not in present for entry in named
    )
    return record


def describe(record: Mapping[str, Any]) -> list[str]:
    """The lines ``va hypotheses`` prints: the picks and each verdict, nothing per record."""
    lines = [f"comparator picks by outer fold: {', '.join(record['comparator_picks'])}"]
    if conf := record.get("confirmation"):
        for m in conf["members"]:
            lines.append(
                f"confirmation set ({conf['n']} records), {m['member']} {m['model_id']} - "
                f"{conf['comparator']}: agreement {_span(m['agreement'])}, resampled CSMF "
                f"accuracy {_span(m['csmf_resampled'])} (descriptive; decides nothing)"
            )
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
    if secondary := record.get("secondary"):
        lines.append(
            f"{secondary['label']}: {secondary['tested']['model_id']} "
            f"(H4 control {secondary['control']['model_id']})"
        )
        for r in secondary["results"]:
            unit = "ECE" if r["hypothesis"] == "H4" else "agreement"
            lines.append(
                f"  {r['hypothesis']} ({r['n']} records): {unit} {_span(r)} {r['outcome']}, "
                f"adjusted p {r['adjusted']:.4f}; lower bound above "
                f"{100 * secondary['settings']['reference_margin']:g} points: "
                f"{'yes' if r['clears_reference'] else 'no'}"
            )
        for pair in secondary["pairs"]:
            lines.append(
                f"  {pair['name']} ({pair['a']['model_id']} vs {pair['b']['model_id']}): "
                + "; ".join(f"{h} {_span(pair[h])}" for h in ("H2", "H3", "H4"))
            )
    return lines


def _span(r: Mapping[str, float]) -> str:
    return f"{100 * r['estimate']:+.1f} ({100 * r['low']:+.1f} to {100 * r['high']:+.1f})"
