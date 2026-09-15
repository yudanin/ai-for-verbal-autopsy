"""Comparing two arms: paired bootstrap intervals, Holm correction, the H1 decision rule.

This module implements HARNESS.md §6. It turns per-record scores and prediction sets into the
intervals and verdicts the pre-registration asks for: :func:`h1_decision` runs the whole H1
decision, and H5 is :func:`paired_csmf_difference` followed by :func:`csmf_non_inferior`.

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

Every boundary here is strict, so no verdict can be decided at reporting time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral, Real

import numpy as np

from va.contract import PredictionSet, validate
from va.labels import LabelSpace
from va.metrics.csmf import PROBABILITY, MetricError, csmf_accuracy, csmf_from_probs

#: Bootstrap replicates for a paired difference interval.
N_BOOTSTRAP = 10_000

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

#: Level of the CSMF-difference interval H5 is decided on. Two-sided, so its lower bound is a
#: one-sided 0.0125 test. Each primary A6 variant is tested on its own: H5 is a constraint on
#: each variant, not a claim across them, so it carries no multiplicity correction.
H5_LEVEL = 0.975

#: Pre-registered H5 non-inferiority margin, in points of CSMF accuracy.
H5_CSMF_MARGIN = 0.05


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

    Both sets are checked against the contract first, as :func:`va.metrics.evaluate` does:
    this feeds the H5 decision, and a set scored against a reordered cause list would
    otherwise give a plausible number. Both arms must cover the same records; B is reordered
    to match A if needed, so the comparison stays paired. ``level`` defaults to
    :data:`H5_LEVEL`, the level H5 is decided on.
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

    missing = [r for r in predictions_a.record_ids if r not in truth]
    if missing:
        raise MetricError(f"{len(missing)} record(s) have no reference cause: {missing[:5]}")
    unknown = sorted({truth[r] for r in predictions_a.record_ids} - set(label_space.causes))
    if unknown:
        raise MetricError(
            f"{len(unknown)} reference cause(s) not in label space {label_space.id!r}: "
            f"{unknown[:5]}"
        )
    truth_index = np.array(
        [label_space.index(truth[r]) for r in predictions_a.record_ids], dtype=np.int64
    )
    n_causes = len(label_space)

    def difference(idx: np.ndarray) -> float:
        counts = np.bincount(truth_index[idx], minlength=n_causes).astype(np.float64)
        reference = counts / counts.sum()
        return csmf_accuracy(csmf_from_probs(probs_a[idx], method=method), reference) - (
            csmf_accuracy(csmf_from_probs(probs_b[idx], method=method), reference)
        )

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
    variant_scores: Mapping[str, Sequence[float]],
    comparator_scores: Sequence[float],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> dict[str, H1Result]:
    """The pre-registered H1 decision, end to end (HARNESS.md §6).

    ``variant_scores`` maps each member of :data:`H1_FAMILY` to its per-record scores on the
    pooled outer-fold records of the no-cutoff run — 1.0 where the variant's top cause matched
    the reference, 0.0 otherwise — in the same record order as ``comparator_scores``.

    For each variant this computes the paired difference and its :data:`H1_LEVEL` interval,
    and the one-sided p-value against :data:`H1_MARGIN` from the same replicates. Holm then
    runs at :data:`H1_ONE_SIDED_ALPHA` across the family, and each variant gets its verdict.
    Every variant is resampled with the same seed, so the whole family rests on the same
    resamples of records.

    The margin, the level, the family-wise alpha and the family are the pre-registered
    constants, not arguments; a sensitivity analysis needs its own, separately named function.
    ``n_bootstrap`` and ``seed`` are arguments, and both are recorded in each interval. They can
    still move a verdict: near a bar another seed can flip it, and with 80 replicates or fewer
    the ``1 / n_bootstrap`` floor on the p-value makes superiority impossible. Reports use
    :data:`N_BOOTSTRAP` and record the seed (HARNESS.md §5).
    """
    if set(variant_scores) != set(H1_FAMILY):
        raise MetricError(
            f"the H1 family is exactly {list(H1_FAMILY)}; got {sorted(variant_scores)}. "
            "Testing any other family would move Holm's bars."
        )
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
        for name in H1_FAMILY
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


def csmf_non_inferior(interval: Interval) -> bool:
    """H5: the CSMF difference (arm minus comparator) must not fall below -:data:`H5_CSMF_MARGIN`.

    Decided on the lower bound of an :data:`H5_LEVEL` interval from
    :func:`paired_csmf_difference`. Strict, like the H1 boundaries: a lower bound sitting
    exactly on -5 points fails. Like :func:`h1_decision`, it takes no margin argument, and it
    refuses an interval at any other level. It cannot see how the interval was computed: pass
    one from :func:`paired_csmf_difference` with its default CSMF ``method``, ``PROBABILITY``
    (HARNESS.md §5). Development-fold selection is looser on purpose: it uses point estimates
    and admits a configuration exactly 5 points below (HARNESS.md §6).
    """
    if interval.level != H5_LEVEL:
        raise MetricError(
            f"H5 is decided on the {H5_LEVEL:.1%} interval; got a {interval.level:.1%} interval"
        )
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
    matching the strict boundaries of :func:`h1_decision` and :func:`csmf_non_inferior`.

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
    ``scripts/simulate_h1_power.py`` measures both cases through the decision functions.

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
