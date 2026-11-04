"""H2, H3 and H4: the secondary family (HARNESS.md §6, docs/decisions.md ``h2-h4-tests``).

Fixed on 2026-11-04, before any H2–H4 comparison was computed. The tested model is P6.1.4, the
H1 model, on the pooled outer-fold sets of the no-cutoff run, as H1 reads them:

* **H2**: top-1 agreement at the full cause list on the records whose reference cause is in Chu
  2025 Level 3 "Non-communicable causes", the tested model minus the H1 comparator.
* **H3**: the same on "Injuries".
* **H4**: ECE (:mod:`va.metrics.calibration`) on every record, the **control** minus the tested
  model, so a positive difference means the narrative model is better calibrated. The control is
  P6.1.0-trained, the P6.1 combiner search over P3 alone, restricted to the four trained
  families: a combiner fitted by log loss recalibrates whatever it reads, so only the same
  combiner without the narrative inputs isolates the narrative's share. Soft voting is left out
  because over one input it is that input unchanged (the amendment to ``h2-h4-tests``).

Margin 0; Holm across the three at one-sided 0.025 on the share of paired replicates at or below
0; 97.5% intervals always reported; :data:`~va.metrics.inference.N_BOOTSTRAP` replicates at
:data:`~va.metrics.inference.BOOTSTRAP_SEED`, records sorted by id. Three verdicts: supported,
contradicted (upper bound below 0), inconclusive. Whether a lower bound also clears H1's 3 points
is reported, never tested. :func:`secondary_decision` takes no argument that could move a verdict.

:func:`describe_pair` gives the same three differences, with intervals and no verdict, for any
two arms: the guards and the descriptive pairs the decision lists.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from va.cause_groups import CHU_LEVEL_3
from va.contract import PredictionSet
from va.labels import LabelSpace
from va.metrics.calibration import N_BINS, reliability_curve
from va.metrics.csmf import MetricError
from va.metrics.inference import (
    BOOTSTRAP_SEED,
    H1_MARGIN,
    N_BOOTSTRAP,
    Interval,
    _decision_sets,
    bootstrap_p_above_margin,
    holm,
    paired_bootstrap,
)

#: The family, in report order. Holm corrects over exactly these three.
SECONDARY_FAMILY = ("H2", "H3", "H4")

#: The margin each difference is tested against: "improves", with no size (``h2-h4-tests``).
SECONDARY_MARGIN = 0.0

#: Level every secondary interval is reported at, as H1's.
SECONDARY_LEVEL = 0.975

#: The level Holm runs at on the one-sided p-values, as H1's family.
SECONDARY_ONE_SIDED_ALPHA = 0.025

#: Reported beside each verdict, never tested: whether the lower bound also clears H1's margin.
REFERENCE_MARGIN = H1_MARGIN

#: The grouping H2 and H3 read, and their groups.
GROUPING = CHU_LEVEL_3
H2_GROUP = "Non-communicable causes"
H3_GROUP = "Injuries"
GROUP_OF = {"H2": H2_GROUP, "H3": H3_GROUP}

#: What each hypothesis compares, for the report.
CONTRASTS = {
    "H2": "tested minus comparator, agreement on the group's records",
    "H3": "tested minus comparator, agreement on the group's records",
    "H4": "control ECE minus tested ECE, all records",
}


class SecondaryOutcome(StrEnum):
    """The three-way verdict of one secondary hypothesis."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class SecondaryResult:
    """One secondary hypothesis: the difference, the corrected test and the guards."""

    name: str
    n: int
    interval: Interval
    p_value: float
    adjusted: float
    outcome: SecondaryOutcome
    #: Reported, not tested: the lower bound sits strictly above :data:`REFERENCE_MARGIN`.
    clears_reference: bool
    #: Per arm ("tested", "comparator", "control"): the figures reported beside the verdict.
    guards: dict[str, dict[str, float]]


def secondary_decision(
    tested: PredictionSet,
    comparator: PredictionSet,
    control: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
) -> dict[str, SecondaryResult]:
    """The H2–H4 decision, end to end (``h2-h4-tests``).

    ``tested`` is P6.1.4's pooled outer-fold set, ``comparator`` the pooled H1 comparator (each
    outer fold's pick) and ``control`` P6.1.0-trained's pooled set. Every set gets H1's checks
    (:func:`~va.metrics.inference.h1_decision`): stage ``outer``, the no-cutoff run, no abstained
    record, one fold scheme, the same records, a reference cause for each. Records are aligned by
    sorted id. The margin, the level, the family, the Holm alpha, the replicates and the seed are
    the constants above; none is an argument.
    """
    GROUPING.check(label_space)
    ids, arms = _decision_sets(
        {"tested": tested, "comparator": comparator, "control": control},
        truth,
        label_space,
        "H2-H4",
    )
    reference = np.array([truth[r] for r in ids], dtype=object)
    top = {name: np.array(arm.top_cause(label_space), dtype=object) for name, arm in arms.items()}

    intervals: dict[str, Interval] = {}
    p_values: dict[str, float] = {}
    sizes: dict[str, int] = {}
    guards: dict[str, dict[str, dict[str, float]]] = {}
    for name in ("H2", "H3"):
        group = GROUP_OF[name]
        members = _in_group(reference, group)
        hit = {arm: (top[arm] == reference).astype(np.float64)[members] for arm in top}
        if not members.any():
            raise MetricError(f"{name}: no record's reference cause is in {group!r}")
        intervals[name] = paired_bootstrap(
            hit["tested"],
            hit["comparator"],
            level=SECONDARY_LEVEL,
            n_bootstrap=N_BOOTSTRAP,
            seed=BOOTSTRAP_SEED,
        )
        p_values[name] = bootstrap_p_above_margin(
            hit["tested"],
            hit["comparator"],
            margin=SECONDARY_MARGIN,
            n_bootstrap=N_BOOTSTRAP,
            seed=BOOTSTRAP_SEED,
        )
        sizes[name] = int(members.sum())
        guards[name] = {arm: group_scores(top[arm], reference, group) for arm in top}

    confidence = {name: arm.probs.max(axis=1) for name, arm in arms.items()}
    correct = {name: top[name] == reference for name in arms}
    intervals["H4"], p_values["H4"] = _ece_difference(
        (confidence["control"], correct["control"]),
        (confidence["tested"], correct["tested"]),
    )
    sizes["H4"] = len(ids)
    guards["H4"] = {
        name: calibration_scores(arm.probs, reference, label_space) for name, arm in arms.items()
    }

    corrected = {r.name: r for r in holm(p_values, alpha=SECONDARY_ONE_SIDED_ALPHA)}
    return {
        name: SecondaryResult(
            name=name,
            n=sizes[name],
            interval=intervals[name],
            p_value=corrected[name].p_value,
            adjusted=corrected[name].adjusted,
            outcome=_outcome(intervals[name], supported=corrected[name].rejected),
            clears_reference=intervals[name].low > REFERENCE_MARGIN,
            guards=guards[name],
        )
        for name in SECONDARY_FAMILY
    }


def describe_pair(
    a: PredictionSet,
    b: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
) -> dict[str, dict[str, Any]]:
    """The three secondary differences for ``a`` against ``b``, with intervals and no verdict.

    H2 and H3: agreement of ``a`` minus ``b`` on the group's records. H4: ECE of ``b`` minus ECE
    of ``a`` (positive: ``a`` better calibrated). The same checks, replicates and seed as
    :func:`secondary_decision`; no p-value, no Holm, nothing decided. Each hypothesis also carries
    both arms' guard figures (``guards``: ``a`` and ``b``), as :func:`secondary_decision` reports
    them.
    """
    GROUPING.check(label_space)
    ids, arms = _decision_sets({"a": a, "b": b}, truth, label_space, "a descriptive pair")
    reference = np.array([truth[r] for r in ids], dtype=object)
    top = {name: np.array(arm.top_cause(label_space), dtype=object) for name, arm in arms.items()}
    out: dict[str, dict[str, Any]] = {}
    for name in ("H2", "H3"):
        members = _in_group(reference, GROUP_OF[name])
        hit = {arm: (top[arm] == reference).astype(np.float64)[members] for arm in top}
        interval = paired_bootstrap(
            hit["a"], hit["b"], level=SECONDARY_LEVEL, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
        )
        out[name] = {
            "n": int(members.sum()),
            **_interval_dict(interval),
            "guards": {arm: group_scores(top[arm], reference, GROUP_OF[name]) for arm in top},
        }
    interval, _ = _ece_difference(
        (arms["b"].probs.max(axis=1), top["b"] == reference),
        (arms["a"].probs.max(axis=1), top["a"] == reference),
    )
    out["H4"] = {
        "n": len(ids),
        **_interval_dict(interval),
        "guards": {
            name: calibration_scores(arm.probs, reference, label_space)
            for name, arm in arms.items()
        },
    }
    return out


def group_scores(assigned: np.ndarray, reference: np.ndarray, group: str) -> dict[str, float]:
    """One arm's figures for one cause group, at the full cause list.

    ``sensitivity``: of the records whose reference is in the group, the share assigned their
    exact cause (what H2 and H3 test). ``precision``: of the records assigned a cause in the
    group, the share whose exact cause is right. ``f1``: their harmonic mean.
    ``assignment_ratio``: the share of records assigned to the group over the share whose
    reference is in it; below 1 the arm under-assigns the group (Nabukalu et al. 2026).
    """
    in_reference = _in_group(reference, group)
    in_assigned = _in_group(assigned, group)
    exact = assigned == reference
    sensitivity = float(exact[in_reference].mean()) if in_reference.any() else float("nan")
    precision = float(exact[in_assigned].mean()) if in_assigned.any() else float("nan")
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision + sensitivity > 0
        else 0.0
    )
    return {
        "sensitivity": sensitivity,
        "precision": precision,
        "f1": float(f1),
        "assignment_ratio": float(in_assigned.mean() / in_reference.mean()),
    }


def calibration_scores(
    probs: np.ndarray, reference: np.ndarray, label_space: LabelSpace
) -> dict[str, float]:
    """One arm's calibration figures: ECE and MCE (top-label, :data:`N_BINS` bins) and the
    multi-class Brier score (mean over records of the squared distance to the one-hot
    reference)."""
    top = np.asarray(label_space.causes, dtype=object)[probs.argmax(axis=1)]
    curve = reliability_curve(probs.max(axis=1), top == reference)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(reference)), [label_space.index(c) for c in reference]] = 1.0
    return {
        "ece": curve.ece,
        "mce": curve.mce,
        "brier": float(((probs - onehot) ** 2).sum(axis=1).mean()),
    }


def ece(confidence: np.ndarray, correct: np.ndarray) -> float:
    """ECE exactly as :func:`va.metrics.calibration.reliability_curve` computes it, without
    building the curve: fast enough to recompute on every bootstrap replicate."""
    edges = np.linspace(0.0, 1.0, N_BINS + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, N_BINS - 1)
    count = np.bincount(index, minlength=N_BINS)
    conf_sum = np.bincount(index, weights=confidence, minlength=N_BINS)
    hit_sum = np.bincount(index, weights=correct.astype(np.float64), minlength=N_BINS)
    filled = count > 0
    return float(np.abs(conf_sum[filled] - hit_sum[filled]).sum() / confidence.size)


def _ece_difference(
    first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]
) -> tuple[Interval, float]:
    """ECE of ``first`` minus ECE of ``second``, resampling records jointly: the interval and
    the one-sided p-value against :data:`SECONDARY_MARGIN`, from the same replicates."""
    (conf_a, hit_a), (conf_b, hit_b) = first, second

    def statistic(idx: np.ndarray) -> float:
        return ece(conf_a[idx], hit_a[idx]) - ece(conf_b[idx], hit_b[idx])

    return _bootstrap(statistic, conf_a.size)


def _bootstrap(statistic: Callable[[np.ndarray], float], n: int) -> tuple[Interval, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    base = float(statistic(np.arange(n)))
    draws = np.empty(N_BOOTSTRAP, dtype=np.float64)
    for i in range(N_BOOTSTRAP):
        draws[i] = statistic(rng.integers(0, n, size=n))
    if not (np.isfinite(base) and np.all(np.isfinite(draws))):
        raise MetricError("the ECE difference returned a non-finite value")
    tail = (1.0 - SECONDARY_LEVEL) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    interval = Interval(
        estimate=base,
        low=float(low),
        high=float(high),
        level=SECONDARY_LEVEL,
        n_bootstrap=N_BOOTSTRAP,
        seed=BOOTSTRAP_SEED,
    )
    # As bootstrap_p_above_margin: the share at or below the margin, floored at 1 / replicates.
    p_value = max(int((draws <= SECONDARY_MARGIN).sum()), 1) / N_BOOTSTRAP
    return interval, p_value


def _in_group(causes: np.ndarray, group: str) -> np.ndarray:
    return np.array([GROUPING.cause_group[c] == group for c in causes], dtype=bool)


def _outcome(interval: Interval, *, supported: bool) -> SecondaryOutcome:
    """Supported is Holm's rejection of "difference ≤ 0"; contradicted is a 97.5% upper bound
    strictly below 0; anything else is inconclusive, which is not a null."""
    if supported:
        return SecondaryOutcome.SUPPORTED
    if interval.high < SECONDARY_MARGIN:
        return SecondaryOutcome.CONTRADICTED
    return SecondaryOutcome.INCONCLUSIVE


def _interval_dict(interval: Interval) -> dict[str, float]:
    return {
        "estimate": interval.estimate,
        "low": interval.low,
        "high": interval.high,
        "level": interval.level,
    }
