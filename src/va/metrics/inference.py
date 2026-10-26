"""Comparing two arms: paired bootstrap intervals, Holm correction, the H1 decision rule.

This module implements HARNESS.md §6. It turns pooled prediction sets into the intervals and
verdicts the pre-registration asks for: :func:`h1_decision` runs the whole H1 decision and
:func:`h5_decision` the whole H5 decision, each with every parameter fixed.

Three properties are load-bearing:

* **Paired.** The same records are resampled for both arms in every bootstrap replicate.
  A6 minus A3 is a paired difference because both arms scored the same records under the
  same fold file; resampling them independently would throw that away and widen the
  interval for no reason.
* **Corrected.** P6.1 and P6.2 both carry H1, so the family has two tests. Holm-Bonferroni
  (step-down Bonferroni) is applied across the family at a family-wise error rate of 0.05,
  two-sided (:data:`H1_ALPHA`). The p-values against the margin are one-sided, so Holm runs
  at :data:`H1_ONE_SIDED_ALPHA`, 0.025: the smaller p-value is tested at 0.0125 and the
  larger at 0.025 only if the first passes. Those are close to the bars a two-sided 97.5% and
  95% interval apply, but the p-value rule is what decides.
  It dominates plain Bonferroni: it rejects everything Bonferroni rejects and sometimes one
  more, at no cost. Description and decision are kept apart — both differences are always
  reported with 97.5% intervals, at a fixed level, while the superiority decision runs
  Holm-Bonferroni on p-values against the margin. That way no reported interval's level
  depends on the other test's outcome.
* **Three-way.** We are underpowered for a 3-point margin. An interval that includes zero
  and the margin is *inconclusive*, and saying so is not the same as reporting a null.

Every boundary here is strict, and :func:`h1_decision` and :func:`h5_decision` take no argument
that could move a verdict, so no verdict can be decided at reporting time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from numbers import Integral, Real

import numpy as np

from va.contract import PredictionSet, Stage, validate
from va.labels import LabelSpace
from va.metrics.csmf import (
    NATURAL,
    PROBABILITY,
    RESAMPLED,
    MetricError,
    csmf_accuracy,
    csmf_accuracy_resampled,
    csmf_from_probs,
)
from va.policy import ANSWER_ALWAYS_NAME

#: Bootstrap replicates for a paired difference interval.
N_BOOTSTRAP = 10_000

#: Pre-registered bootstrap seed for the H1 and H5 decisions (HARNESS.md §5). Near a bar another
#: seed can flip a verdict, so :func:`h1_decision` and :func:`h5_decision` use this one and take
#: no seed argument.
BOOTSTRAP_SEED = 0

#: Level at which both H1 differences are always reported. Fixed, for description.
H1_LEVEL = 0.975

#: Family-wise error rate for the H1 family, two-sided.
H1_ALPHA = 0.05

#: The level Holm runs at on the one-sided margin p-values: half of :data:`H1_ALPHA`.
H1_ONE_SIDED_ALPHA = H1_ALPHA / 2

#: Holm's first-step bar in the two-member H1 family, one-sided: the bar the variant with the
#: smaller p-value faces. Close to, but not exactly, the bar the lower bound of a two-sided
#: 97.5% interval applies: the two can differ when a replicate count sits exactly on the bar.
H1_FIRST_STEP_ALPHA = H1_ONE_SIDED_ALPHA / 2

#: Pre-registered H1 margin, in points of individual-level agreement (Chu 2025).
H1_MARGIN = 0.03

#: The H1 family: both A6 variants are primary, so Holm corrects over exactly these two.
H1_FAMILY = ("P6.1", "P6.2")

#: The hosted-model variants, tested with H1's procedure, margin and Holm correction as a
#: separate, labelled test added after the open-model results were known (docs/decisions.md,
#: ``h1-claude-secondary-test``). Holm corrects over these five, apart from H1's family.
CLAUDE_FAMILY = ("P6.1.1", "P6.1.2", "P6.1.3", "P6.2.1", "P6.2.2")

#: Level of the CSMF-difference interval H5 is decided on. Two-sided, so its lower bound is a
#: one-sided 0.0125 test. Each primary A6 variant is tested on its own: H5 is a constraint on
#: each variant, not a claim across them, so it carries no multiplicity correction.
H5_LEVEL = 0.975

#: Pre-registered H5 non-inferiority margin, in points of CSMF accuracy.
H5_CSMF_MARGIN = 0.05

#: The true composition H5's CSMF accuracy is scored against: :data:`va.metrics.csmf.RESAMPLED`,
#: Murray's random Dirichlet compositions, averaged over :data:`~va.metrics.csmf.N_COMPOSITIONS`
#: draws at :data:`~va.metrics.csmf.COMPOSITION_SEED`. On stratified folds the natural composition
#: is matched by any calibrated model, records read or not, so a difference measured on it cannot
#: fail (docs/decisions.md, ``h5-resampled-composition``).
H5_COMPOSITION = RESAMPLED


class Outcome(StrEnum):
    """The three-way H1 verdict from HARNESS.md §6."""

    SUPERIOR = "superior"
    RULED_OUT = "ruled_out"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Interval:
    """A point estimate and a two-sided confidence interval."""

    estimate: float
    low: float
    high: float
    level: float
    n_bootstrap: int
    seed: int

    def __str__(self) -> str:
        pct = round(self.level * 100, 1)
        return f"{self.estimate:+.4f} ({pct:g}% CI {self.low:+.4f} to {self.high:+.4f})"


def paired_bootstrap(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    level: float = H1_LEVEL,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> Interval:
    """Interval for the mean difference ``a - b``, resampling records jointly.

    ``values_a`` and ``values_b`` are per-record scores for the two arms over the *same*
    records in the same order — for individual agreement, 1.0 where the arm matched the
    reference and 0.0 otherwise.

    The replicates are drawn exactly as :func:`bootstrap_p_above_margin` draws them, so with
    the same seed the interval and the margin p-value rest on identical resamples.
    """
    diff = _paired_differences(values_a, values_b)
    _check_bootstrap(n_bootstrap, level, seed)

    rng = np.random.default_rng(seed)
    n = diff.size
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        draws[i] = diff[idx].mean()

    tail = (1.0 - level) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return Interval(
        estimate=float(diff.mean()),
        low=float(low),
        high=float(high),
        level=level,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def paired_bootstrap_statistic(
    statistic,
    n_records: int,
    *,
    level: float = H1_LEVEL,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> Interval:
    """Interval for any paired statistic that is a function of a record index selection.

    ``statistic(idx)`` receives an array of record positions and returns the difference
    between the two arms computed on that resample. Everything that varies with the sample
    must be recomputed inside it, the reference distribution included — see
    :func:`paired_csmf_difference`, which is the CSMF case done correctly and the one to use
    rather than writing it by hand.
    """
    if isinstance(n_records, bool) or not isinstance(n_records, Integral) or n_records <= 0:
        raise MetricError(
            f"nothing to compare: n_records must be a positive integer, got {n_records!r}"
        )
    _check_bootstrap(n_bootstrap, level, seed)
    rng = np.random.default_rng(seed)
    base = float(statistic(np.arange(n_records)))
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        draws[i] = statistic(rng.integers(0, n_records, size=n_records))
    if not (np.isfinite(base) and np.all(np.isfinite(draws))):
        raise MetricError(
            "the paired statistic returned a non-finite value; an interval built on it would "
            "be meaningless"
        )
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return Interval(
        estimate=base,
        low=float(low),
        high=float(high),
        level=level,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def bootstrap_p_above_margin(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    margin: float = H1_MARGIN,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> float:
    """One-sided bootstrap p-value for H0: ``mean(a - b) <= margin``.

    This is the p-value the H1 family is corrected on. :func:`mcnemar_p` tests a different
    hypothesis — difference equal to zero — and feeding it to :func:`holm` would correct the
    wrong family. The estimate is the share of paired replicates that fall at or below the
    margin, floored at ``1 / n_bootstrap`` so a p-value is never reported as exactly zero. The H1
    decision itself calls it through :func:`h1_decision`, at :data:`H1_MARGIN`.
    """
    diff = _paired_differences(values_a, values_b)
    _check_margin(margin)
    _check_bootstrap(n_bootstrap, seed=seed)

    rng = np.random.default_rng(seed)
    n = diff.size
    at_or_below = 0
    for _ in range(n_bootstrap):
        if diff[rng.integers(0, n, size=n)].mean() <= margin:
            at_or_below += 1
    return max(at_or_below, 1) / n_bootstrap


def paired_csmf_difference(
    predictions_a: PredictionSet,
    predictions_b: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
    *,
    method: str = PROBABILITY,
    composition: str = H5_COMPOSITION,
    level: float = H5_LEVEL,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> Interval:
    """Interval for the CSMF-accuracy difference ``a - b``, resampling records jointly.

    This exists because CSMF accuracy is not a per-record score, so it cannot go through
    :func:`paired_bootstrap` — and because the obvious way to write it by hand is wrong. The
    reference CSMF is estimated from the same records as the predictions, so it must be
    **recomputed on every resample**. Holding it fixed at the full sample treats the true
    cause distribution as known and misstates the interval.

    ``composition`` says which true composition each resample is scored against.
    :data:`~va.metrics.csmf.RESAMPLED`, the default and the H5 setting, scores each bootstrap
    resample with :func:`~va.metrics.csmf.csmf_accuracy_resampled`: the resample's records are
    reweighted to the same fixed 500 Dirichlet compositions for both arms, so the bootstrap
    carries the record sampling and the compositions carry Murray's population variation.
    :data:`~va.metrics.csmf.NATURAL` scores against the resample's own cause frequencies, which is
    the descriptive figure and saturates on stratified folds for any calibrated model.

    Both sets are checked against the contract first, as :func:`va.metrics.evaluate` does:
    this feeds the H5 decision, and a set scored against a reordered cause list would
    otherwise give a plausible number. Both arms must cover the same records; B is reordered
    to match A if needed, so the comparison stays paired. ``level`` defaults to
    :data:`H5_LEVEL`, the level H5 is decided on. Near −5 points another seed, replicate count,
    method or record order can move H5, so :func:`h5_decision` calls it with the pre-registered
    method, level, replicate count and seed, on sets aligned to sorted record ids.
    """
    validate(predictions_a, label_space)
    validate(predictions_b, label_space)
    if set(predictions_a.record_ids) != set(predictions_b.record_ids):
        raise MetricError(
            "a paired CSMF comparison needs both arms scored on the same records; "
            f"{len(set(predictions_a.record_ids) ^ set(predictions_b.record_ids))} differ"
        )
    position = {r: i for i, r in enumerate(predictions_b.record_ids)}
    order = [position[r] for r in predictions_a.record_ids]
    probs_a = predictions_a.probs
    probs_b = predictions_b.probs[order]

    _check_truth(predictions_a.record_ids, truth, label_space)
    truth_index = np.array(
        [label_space.index(truth[r]) for r in predictions_a.record_ids], dtype=np.int64
    )
    n_causes = len(label_space)

    if composition == RESAMPLED:

        def difference(idx: np.ndarray) -> float:
            return csmf_accuracy_resampled(
                probs_a[idx], truth_index[idx], n_causes, method=method
            ) - csmf_accuracy_resampled(probs_b[idx], truth_index[idx], n_causes, method=method)

    elif composition == NATURAL:

        def difference(idx: np.ndarray) -> float:
            counts = np.bincount(truth_index[idx], minlength=n_causes).astype(np.float64)
            reference = counts / counts.sum()
            return csmf_accuracy(csmf_from_probs(probs_a[idx], method=method), reference) - (
                csmf_accuracy(csmf_from_probs(probs_b[idx], method=method), reference)
            )

    else:
        raise MetricError(f"unknown composition {composition!r}; use {RESAMPLED!r} or {NATURAL!r}")

    return paired_bootstrap_statistic(
        difference, len(predictions_a), level=level, n_bootstrap=n_bootstrap, seed=seed
    )


@dataclass(frozen=True)
class H1Result:
    """One member of the H1 family: what the report prints, and the verdict it carries."""

    name: str
    interval: Interval
    p_value: float
    adjusted: float
    outcome: Outcome


def h1_decision(
    predictions: Mapping[str, PredictionSet],
    comparator: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
) -> dict[str, H1Result]:
    """The pre-registered H1 decision, end to end (HARNESS.md §6).

    ``predictions`` maps each member of :data:`H1_FAMILY` to its pooled outer-fold prediction
    set, and ``comparator`` is the pooled comparator set, each outer fold's pick. Every set is
    checked against the contract, and must be a ``Stage.OUTER`` set from the no-cutoff run
    (``ANSWER_ALWAYS``, HARNESS.md §6) with no abstained record, under one shared, non-blank
    ``fold_scheme_hash``, covering the same records, each with a reference cause in ``truth``.
    Records are aligned by sorted record id, so neither the order within each set nor the order
    of the mapping can move a verdict. A record scores 1.0 where the set's top cause
    matches the reference.

    For each variant this computes the paired difference and its :data:`H1_LEVEL` interval,
    and the one-sided p-value against :data:`H1_MARGIN` from the same replicates. Holm then
    runs at :data:`H1_ONE_SIDED_ALPHA` across the family, and each variant gets its verdict.

    Nothing that can move a verdict is an argument. The margin, the level, the family, the Holm
    alpha, the replicate count (:data:`N_BOOTSTRAP`) and the seed (:data:`BOOTSTRAP_SEED`) are
    the pre-registered constants, so no verdict can be decided at reporting time; a
    sensitivity analysis needs its own, separately named function.
    """
    _check_family(predictions, "H1")
    scores, comparator_scores = _agreement_scores(predictions, comparator, truth, label_space, "H1")
    return _h1_decision_scores(
        scores, comparator_scores, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )


def h1_claude_decision(
    predictions: Mapping[str, PredictionSet],
    comparator: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
) -> dict[str, H1Result]:
    """H1's decision for the hosted-model variants: a separate, labelled test.

    The same checks, alignment, replicates, seed, margin, level and Holm alpha as
    :func:`h1_decision`, over :data:`CLAUDE_FAMILY` instead of :data:`H1_FAMILY`
    (docs/decisions.md, ``h1-claude-secondary-test``). It is not part of the pre-registered
    family, and its verdicts are reported beside H1, never as H1.
    """
    _check_family(predictions, "the Claude test", CLAUDE_FAMILY)
    scores, comparator_scores = _agreement_scores(
        predictions, comparator, truth, label_space, "the Claude test"
    )
    return _family_decision_scores(
        scores, comparator_scores, CLAUDE_FAMILY, n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED
    )


def _agreement_scores(
    predictions: Mapping[str, PredictionSet],
    comparator: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
    hypothesis: str,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-record agreement, 1.0 or 0.0, for each variant and the comparator, in sorted
    record-id order."""
    ids, arms = _decision_sets(
        {**predictions, "comparator": comparator}, truth, label_space, hypothesis
    )
    reference = np.array([truth[r] for r in ids], dtype=object)
    scores = {
        name: (np.array(arm.top_cause(label_space), dtype=object) == reference).astype(np.float64)
        for name, arm in arms.items()
    }
    return scores, scores.pop("comparator")


@dataclass(frozen=True)
class H5Result:
    """One A6 variant's H5 result: the CSMF-accuracy difference, and whether it passes."""

    name: str
    interval: Interval
    non_inferior: bool


def h5_decision(
    predictions: Mapping[str, PredictionSet],
    comparator: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
) -> dict[str, H5Result]:
    """The pre-registered H5 decision (HARNESS.md §6).

    Takes the same sets as :func:`h1_decision` and applies the same checks. For each A6 variant
    it computes the paired CSMF-accuracy difference with :func:`paired_csmf_difference`, using
    probability-aggregated CSMF scored against :data:`H5_COMPOSITION` — the resampled Dirichlet
    compositions, :data:`~va.metrics.csmf.N_COMPOSITIONS` of them at
    :data:`~va.metrics.csmf.COMPOSITION_SEED` — the :data:`H5_LEVEL` interval,
    :data:`N_BOOTSTRAP` replicates and :data:`BOOTSTRAP_SEED`. A variant passes when the lower
    bound sits strictly above -:data:`H5_CSMF_MARGIN`: a bound exactly on -5 points fails. Each
    variant is tested on its own, with no multiplicity correction, because H5 is a constraint
    every variant must meet, not a claim made across them. None of these is an argument.
    Development-fold selection is looser on purpose: it uses point estimates and admits a
    configuration exactly 5 points below.
    """
    _check_family(predictions, "H5")
    return _h5_results(predictions, comparator, truth, label_space, H1_FAMILY, "H5")


def h5_claude_decision(
    predictions: Mapping[str, PredictionSet],
    comparator: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
) -> dict[str, H5Result]:
    """H5's decision for the hosted-model variants, as :func:`h5_decision` over
    :data:`CLAUDE_FAMILY` (docs/decisions.md, ``h1-claude-secondary-test``)."""
    _check_family(predictions, "the Claude H5 test", CLAUDE_FAMILY)
    return _h5_results(
        predictions, comparator, truth, label_space, CLAUDE_FAMILY, "the Claude H5 test"
    )


def _h5_results(
    predictions: Mapping[str, PredictionSet],
    comparator: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
    family: tuple[str, ...],
    hypothesis: str,
) -> dict[str, H5Result]:
    _, arms = _decision_sets(
        {**predictions, "comparator": comparator}, truth, label_space, hypothesis
    )
    results = {}
    for name in family:
        interval = paired_csmf_difference(
            arms[name],
            arms["comparator"],
            truth,
            label_space,
            method=PROBABILITY,
            composition=H5_COMPOSITION,
            level=H5_LEVEL,
            n_bootstrap=N_BOOTSTRAP,
            seed=BOOTSTRAP_SEED,
        )
        results[name] = H5Result(
            name=name, interval=interval, non_inferior=_csmf_non_inferior(interval)
        )
    return results


def _check_family(
    predictions: Mapping[str, object], hypothesis: str, family: tuple[str, ...] = H1_FAMILY
) -> None:
    if set(predictions) != set(family):
        raise MetricError(
            f"{hypothesis} is decided for exactly the A6 variants {list(family)}; got "
            f"{sorted(predictions)}. Any other family would move the decision."
        )


def _decision_sets(
    sets: Mapping[str, PredictionSet],
    truth: Mapping[str, str],
    label_space: LabelSpace,
    hypothesis: str,
) -> tuple[tuple[str, ...], dict[str, PredictionSet]]:
    """Check the sets a pre-registered decision reads, and align them by record id.

    Returns the record ids, sorted, and every set reordered to them. The bootstrap draws record
    positions, so an order the caller chose would act as a second seed; sorting fixes it.
    """
    ids = tuple(sorted(next(iter(sets.values())).record_ids))
    aligned: dict[str, PredictionSet] = {}
    for name, predictions in sets.items():
        validate(predictions, label_space)
        provenance = predictions.provenance
        if provenance.stage is not Stage.OUTER:
            raise MetricError(
                f"{hypothesis} is decided on the pooled outer-fold predictions (stage 'outer'); "
                f"{name!r} is stage {provenance.stage.value!r}"
            )
        if provenance.abstention_policy != ANSWER_ALWAYS_NAME:
            raise MetricError(
                f"{hypothesis} is decided on the no-cutoff run ({ANSWER_ALWAYS_NAME!r}); "
                f"{name!r} carries abstention policy {provenance.abstention_policy!r}"
            )
        if predictions.abstain.any():
            raise MetricError(
                f"{hypothesis} is decided on the no-cutoff run, where no record abstains; "
                f"{name!r} has {int(predictions.abstain.sum())} abstained record(s)"
            )
        if set(predictions.record_ids) != set(ids):
            differ = len(set(predictions.record_ids) ^ set(ids))
            raise MetricError(
                f"{hypothesis} needs every arm scored on the same records; {name!r} differs on "
                f"{differ} record(s)"
            )
        position = {r: i for i, r in enumerate(predictions.record_ids)}
        order = [position[r] for r in ids]
        aligned[name] = replace(
            predictions,
            record_ids=ids,
            probs=predictions.probs[order],
            abstain=predictions.abstain[order],
        )
    schemes = {predictions.provenance.fold_scheme_hash for predictions in sets.values()}
    # A blank hash names no scheme, as a blank fold_id names no fold for Provenance.
    if len(schemes) != 1 or not (next(iter(schemes)) or "").strip():
        raise MetricError(
            f"{hypothesis} needs every arm scored under one fold scheme; the sets carry "
            f"fold_scheme_hash {sorted(map(str, schemes))}"
        )
    _check_truth(ids, truth, label_space)
    return ids, aligned


def _check_truth(
    record_ids: Sequence[str], truth: Mapping[str, str], label_space: LabelSpace
) -> None:
    missing = [r for r in record_ids if r not in truth]
    if missing:
        raise MetricError(f"{len(missing)} record(s) have no reference cause: {missing[:5]}")
    unknown = sorted({truth[r] for r in record_ids} - set(label_space.causes))
    if unknown:
        raise MetricError(
            f"{len(unknown)} reference cause(s) not in label space {label_space.id!r}: "
            f"{unknown[:5]}"
        )


def _h1_decision_scores(
    variant_scores: Mapping[str, Sequence[float]],
    comparator_scores: Sequence[float],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, H1Result]:
    """The score-level core of :func:`h1_decision`.

    ``variant_scores`` maps each member of :data:`H1_FAMILY` to per-record agreement, 1.0 or
    0.0, in the same record order as ``comparator_scores``. Every variant is resampled with the
    same seed, so the whole family rests on the same resamples of records.

    Not the pre-registered entry point: it takes the replicate count and seed, which
    :func:`h1_decision` fixes, so the power simulation and the tests can run many studies
    quickly. Near a bar another seed or record order can flip a verdict, and with 80 replicates or
    fewer the ``1 / n_bootstrap`` floor on the p-value makes superiority impossible.
    :func:`h1_decision` passes scores in sorted record-id order.
    """
    if set(variant_scores) != set(H1_FAMILY):
        raise MetricError(
            f"the H1 family is exactly {list(H1_FAMILY)}; got {sorted(variant_scores)}. "
            "Testing any other family would move Holm's bars."
        )
    return _family_decision_scores(
        variant_scores, comparator_scores, H1_FAMILY, n_bootstrap=n_bootstrap, seed=seed
    )


def _family_decision_scores(
    variant_scores: Mapping[str, Sequence[float]],
    comparator_scores: Sequence[float],
    family: tuple[str, ...],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, H1Result]:
    """H1's procedure over a named family: intervals, p-values against the margin, Holm across
    the family, and each member's three-way verdict."""
    for name, scores in [*variant_scores.items(), ("comparator", comparator_scores)]:
        if not np.isin(np.asarray(scores, dtype=np.float64), (0.0, 1.0)).all():
            raise MetricError(
                f"H1 scores are per-record agreement, 1.0 or 0.0; {name!r} has other values"
            )
    intervals = {
        name: paired_bootstrap(
            scores, comparator_scores, level=H1_LEVEL, n_bootstrap=n_bootstrap, seed=seed
        )
        for name, scores in variant_scores.items()
    }
    p_values = {
        name: bootstrap_p_above_margin(
            scores, comparator_scores, margin=H1_MARGIN, n_bootstrap=n_bootstrap, seed=seed
        )
        for name, scores in variant_scores.items()
    }
    corrected = {r.name: r for r in holm(p_values, alpha=H1_ONE_SIDED_ALPHA)}
    return {
        name: H1Result(
            name=name,
            interval=intervals[name],
            p_value=corrected[name].p_value,
            adjusted=corrected[name].adjusted,
            outcome=_h1_outcome(intervals[name], superior=corrected[name].rejected),
        )
        for name in family
    }


def _h1_outcome(interval: Interval, *, superior: bool) -> Outcome:
    """The three-way verdict for one family member, given its Holm decision.

    Superiority is the formal, corrected test: ``superior`` is Holm's rejection of "difference
    ≤ margin". "Ruled out" is a descriptive statement about the 97.5% upper bound.
    "Inconclusive" is the remainder, and it is a distinct answer from "no effect" — the plan
    requires it to be reported as such rather than read as a null. The upper-bound boundary is
    strict: an upper bound exactly on the margin is inconclusive, not a rule-out.
    """
    if superior:
        return Outcome.SUPERIOR
    if interval.high < H1_MARGIN:
        return Outcome.RULED_OUT
    return Outcome.INCONCLUSIVE


def _csmf_non_inferior(interval: Interval) -> bool:
    """H5's rule on one interval: the lower bound sits strictly above -:data:`H5_CSMF_MARGIN`."""
    return interval.low > -H5_CSMF_MARGIN


def mcnemar_p(p10_count: int, p01_count: int) -> float:
    """Two-sided p-value for a paired binary comparison, normal approximation.

    Only the discordant pairs carry information. Returns 1.0 when there are none.
    """
    discordant = p10_count + p01_count
    if discordant == 0:
        return 1.0
    z = abs(p10_count - p01_count) / np.sqrt(discordant)
    # Two-sided normal tail without pulling in scipy.
    from math import erfc, sqrt

    return float(erfc(z / sqrt(2.0)))


@dataclass(frozen=True)
class HolmResult:
    """One member of a corrected family."""

    name: str
    p_value: float
    adjusted: float
    rejected: bool


def holm(p_values: Mapping[str, float], *, alpha: float = H1_ONE_SIDED_ALPHA) -> list[HolmResult]:
    """Holm-Bonferroni step-down correction across a family of tests.

    ``alpha`` is the family-wise level for the p-values given. The default is the H1 level for
    one-sided margin p-values, :data:`H1_ONE_SIDED_ALPHA` (0.025, which is 0.05 two-sided).
    With the two-member H1 family that means: test the smaller p-value at 0.0125, and the
    larger at 0.025 only if the first passes. It is uniformly at least as powerful as plain
    Bonferroni and needs no independence assumption, so there is no case for the single-step
    version. Results come back sorted by p-value.

    Rejection is strict: an adjusted p-value exactly equal to ``alpha`` is not rejected,
    matching the strict boundaries of :func:`h1_decision` and :func:`h5_decision`.

    Feed it :func:`bootstrap_p_above_margin` values, not :func:`mcnemar_p` values: the H1
    hypothesis is about the margin, not about zero.
    """
    if not p_values:
        raise MetricError("Holm needs at least one test")
    if not _is_number(alpha) or not 0.0 < alpha < 1.0:
        raise MetricError(f"alpha must lie in (0, 1), got {alpha!r}")
    bad = [name for name, p in p_values.items() if not _is_number(p) or not 0.0 <= p <= 1.0]
    if bad:
        raise MetricError(
            f"p-values must be finite numbers in [0, 1]; {len(bad)} are not, first {bad[0]!r}"
        )

    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    results: list[HolmResult] = []
    running = 0.0
    still_rejecting = True
    for i, (name, p) in enumerate(ordered):
        adjusted = min(1.0, max(running, (m - i) * p))
        running = adjusted
        if still_rejecting and adjusted < alpha:
            rejected = True
        else:
            rejected = False
            still_rejecting = False
        results.append(HolmResult(name=name, p_value=p, adjusted=adjusted, rejected=rejected))
    return results


def minimum_detectable_effect(
    n: int,
    discordance_rate: float,
    *,
    alpha: float = H1_FIRST_STEP_ALPHA,
    power: float = 0.80,
) -> float:
    """The smallest paired difference distinguishable from ZERO at the given power.

    ``alpha`` is one-sided. The default is Holm's first-step bar for the H1 family, 0.0125 —
    close to the bar a two-sided 97.5% interval applies.

    Note what this does and does not answer. It is the classical minimum detectable effect,
    against a null of no difference. Our pre-registered rule does not test that hypothesis —
    it asks whether the difference clears the margin. Use
    :func:`minimum_effect_for_superiority` for the power of the rule we actually run; the two
    differ by the margin, which is not a rounding error.

    Feed it a *measured* discordance rate as soon as two arms exist, rather than the assumed
    0.25-0.45 range.
    """
    _check_power_inputs(n, discordance_rate, alpha)
    if not _is_number(power) or not 0.0 < power < 1.0:
        raise MetricError(f"power must lie in (0, 1), got {power!r}")
    z_alpha = _normal_quantile(1.0 - alpha)
    z_power = _normal_quantile(power)
    return (z_alpha + z_power) * np.sqrt(discordance_rate / n)


def minimum_effect_for_superiority(
    n: int,
    discordance_rate: float,
    *,
    margin: float = H1_MARGIN,
    alpha: float = H1_FIRST_STEP_ALPHA,
    power: float = 0.80,
) -> float:
    """The smallest true difference at which the *superiority verdict* fires, at given power.

    This is the power of the rule the pre-registration actually runs, for an arm tested at
    one-sided ``alpha`` against the margin. The default is Holm's first-step bar: the bar the
    variant with the smaller p-value faces, which is every variant when the other one has no
    effect. When both variants carry the effect, Holm's second step lets the other one win at
    0.025, so the verdict fires somewhat more often than this says;
    ``scripts/simulate_h1_power.py`` measures both cases through the score-level core of
    :func:`h1_decision`.

    Superiority requires clearing ``margin``, not zero, so this sits ``margin`` above
    :func:`minimum_detectable_effect`: about 9.9 points at the n ≈ 700 records that decide H1
    and 35% discordance, against 6.9 for the test-versus-zero question. That gap is the reason
    HARNESS.md §6 reports both numbers.
    """
    _check_margin(margin)
    return margin + minimum_detectable_effect(n, discordance_rate, alpha=alpha, power=power)


def superiority_power(
    true_difference: float,
    n: int,
    discordance_rate: float,
    *,
    margin: float = H1_MARGIN,
    alpha: float = H1_FIRST_STEP_ALPHA,
) -> float:
    """Probability the superiority verdict fires, given a true difference.

    Normal approximation, same one :func:`minimum_detectable_effect` uses, for an arm tested
    at one-sided ``alpha`` (default: Holm's first-step bar). At the margin itself this equals
    ``alpha`` by construction: a true effect exactly equal to the margin is not a detectable
    exceedance of it.
    """
    _check_power_inputs(n, discordance_rate, alpha)
    _check_margin(margin)
    if not _is_number(true_difference):
        raise MetricError(f"true_difference must be a finite number, got {true_difference!r}")
    se = np.sqrt(discordance_rate / n)
    z_alpha = _normal_quantile(1.0 - alpha)
    return float(_normal_cdf((true_difference - margin) / se - z_alpha))


def _is_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and bool(np.isfinite(value))


def _paired_differences(values_a: Sequence[float], values_b: Sequence[float]) -> np.ndarray:
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape:
        raise MetricError(f"paired comparison needs equal lengths: {a.shape} vs {b.shape}")
    if a.ndim != 1:
        raise MetricError(f"paired scores must be one-dimensional, got shape {a.shape}")
    if a.size == 0:
        raise MetricError("nothing to compare")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise MetricError(
            "paired scores must be finite; a NaN or infinite score fails every comparison "
            "and would be counted as evidence"
        )
    return a - b


def _check_bootstrap(n_bootstrap: int, level: float | None = None, seed: int = 0) -> None:
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, Integral) or n_bootstrap < 1:
        raise MetricError(f"n_bootstrap must be a positive integer, got {n_bootstrap!r}")
    # HARNESS.md §5: the seed is recorded. None would draw an unrepeatable interval and record
    # nothing that reproduces it.
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise MetricError(f"seed must be a non-negative integer, got {seed!r}")
    if level is not None and (not _is_number(level) or not 0.0 < level < 1.0):
        raise MetricError(f"level must lie in (0, 1), got {level!r}")


def _check_margin(margin: float) -> None:
    if not _is_number(margin):
        raise MetricError(f"margin must be a finite number, got {margin!r}")


def _check_power_inputs(n: int, discordance_rate: float, alpha: float) -> None:
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise MetricError(f"n must be a positive integer count of records, got {n!r}")
    if not _is_number(discordance_rate) or not 0.0 < discordance_rate <= 1.0:
        raise MetricError(f"discordance rate must lie in (0, 1], got {discordance_rate!r}")
    if not _is_number(alpha) or not 0.0 < alpha < 0.5:
        raise MetricError(f"one-sided alpha must lie in (0, 0.5), got {alpha!r}")


def _normal_cdf(z: float) -> float:
    from math import erf, sqrt

    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _normal_quantile(p: float) -> float:
    """Inverse standard normal CDF by bisection — avoids a scipy dependency."""
    from math import erf, sqrt

    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if 0.5 * (1.0 + erf(mid / sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0
