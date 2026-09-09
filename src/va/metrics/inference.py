"""Comparing two arms: paired bootstrap intervals, Holm correction, the H1 decision rule.

This module implements HARNESS.md §6. Nothing here decides anything on its own — it turns
two prediction sets into the interval and the verdict the pre-registration asks for.

Three properties are load-bearing:

* **Paired.** The same records are resampled for both arms in every bootstrap replicate.
  A6 minus A3 is a paired difference because both arms scored the same records under the
  same fold file; resampling them independently would throw that away and widen the
  interval for no reason.
* **Corrected.** P6.1 and P6.2 both carry H1, so the family has two tests. Holm-Bonferroni
  (step-down Bonferroni) is applied across the family. It dominates plain Bonferroni: it
  rejects everything Bonferroni rejects and sometimes one more, at no cost. Description and
  decision are kept apart — both differences are always reported with 97.5% intervals, at a
  fixed level, while the superiority decision runs Holm-Bonferroni on p-values against the
  margin. That way no reported interval's level depends on the other test's outcome.
* **Three-way.** We are underpowered for a 3-point margin. An interval that includes zero
  and the margin is *inconclusive*, and saying so is not the same as reporting a null.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from va.contract import PredictionSet
from va.labels import LabelSpace
from va.metrics.csmf import PROBABILITY, MetricError, csmf_accuracy, csmf_from_probs

#: Bootstrap replicates for a paired difference interval.
N_BOOTSTRAP = 10_000

#: Level at which both H1 differences are always reported. Fixed, for description.
H1_LEVEL = 0.975

#: Family-wise error rate for the H1 family, spent by Holm-Bonferroni across its members.
H1_ALPHA = 0.05

#: Pre-registered H1 margin, in points of individual-level agreement (Chu 2025).
H1_MARGIN = 0.03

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
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape:
        raise MetricError(f"paired comparison needs equal lengths: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise MetricError("nothing to compare")
    if not 0.0 < level < 1.0:
        raise MetricError(f"level must lie in (0, 1), got {level}")

    rng = np.random.default_rng(seed)
    n = a.size
    diff = a - b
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
    if n_records <= 0:
        raise MetricError("nothing to compare")
    rng = np.random.default_rng(seed)
    base = float(statistic(np.arange(n_records)))
    draws = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        draws[i] = statistic(rng.integers(0, n_records, size=n_records))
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
    margin, floored at ``1 / n_bootstrap`` so a p-value is never reported as exactly zero.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape:
        raise MetricError(f"paired comparison needs equal lengths: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise MetricError("nothing to compare")

    rng = np.random.default_rng(seed)
    diff = a - b
    n = a.size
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
    level: float = H1_LEVEL,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 0,
) -> Interval:
    """Interval for the CSMF-accuracy difference ``a - b``, resampling records jointly.

    This exists because CSMF accuracy is not a per-record score, so it cannot go through
    :func:`paired_bootstrap` — and because the obvious way to write it by hand is wrong. The
    reference CSMF is estimated from the same records as the predictions, so it must be
    **recomputed on every resample**. Holding it fixed at the full sample treats the true
    cause distribution as known and misstates the interval.

    Both arms must cover the same records; B is reordered to match A if needed, so the
    comparison stays paired.
    """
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


def h1_outcome(
    interval: Interval, *, margin: float = H1_MARGIN, superior: bool | None = None
) -> Outcome:
    """The pre-registered three-way verdict.

    Args:
        interval: the paired difference and its 97.5% interval, used for description and
            for the "ruled out" arm of the rule.
        margin: the pre-registered H1 margin.
        superior: the Holm-Bonferroni decision for this family member, from
            :func:`holm` run on :func:`bootstrap_p_above_margin` values. When omitted the
            interval's own lower bound is used, which is correct only for a single test
            outside the family.

    Superiority is a formal, corrected test. "Ruled out" is a descriptive statement about
    the 97.5% upper bound. "Inconclusive" is the remainder, and it is a distinct answer from
    "no effect" — the plan requires it to be reported as such rather than read as a null.

    Boundaries are strict: an interval whose bound sits exactly on the margin is
    inconclusive, not a win and not a rule-out. That is the conservative reading and it is
    fixed here so it cannot be decided at reporting time.
    """
    if superior if superior is not None else interval.low > margin:
        return Outcome.SUPERIOR
    if interval.high < margin:
        return Outcome.RULED_OUT
    return Outcome.INCONCLUSIVE


def csmf_non_inferior(interval: Interval, *, margin: float = H5_CSMF_MARGIN) -> bool:
    """H5: the CSMF difference (arm minus comparator) must not fall below ``-margin``.

    Strict, matching :func:`h1_outcome`: a lower bound sitting exactly on ``-margin`` fails.
    """
    return interval.low > -margin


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


def holm(p_values: dict[str, float], *, alpha: float = H1_ALPHA) -> list[HolmResult]:
    """Holm-Bonferroni step-down correction across a family of tests.

    With the two-member H1 family this means: test the smaller p-value at ``alpha/2``, and
    the larger at ``alpha`` only if the first passes. It is uniformly at least as powerful as
    plain Bonferroni and needs no independence assumption, so there is no case for the
    single-step version. Results come back sorted by p-value.

    Feed it :func:`bootstrap_p_above_margin` values, not :func:`mcnemar_p` values: the H1
    hypothesis is about the margin, not about zero.
    """
    if not p_values:
        raise MetricError("Holm needs at least one test")
    if not 0.0 < alpha < 1.0:
        raise MetricError(f"alpha must lie in (0, 1), got {alpha}")

    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    results: list[HolmResult] = []
    running = 0.0
    still_rejecting = True
    for i, (name, p) in enumerate(ordered):
        adjusted = min(1.0, max(running, (m - i) * p))
        running = adjusted
        if still_rejecting and adjusted <= alpha:
            rejected = True
        else:
            rejected = False
            still_rejecting = False
        results.append(HolmResult(name=name, p_value=p, adjusted=adjusted, rejected=rejected))
    return results


def minimum_detectable_effect(
    n: int, discordance_rate: float, *, alpha: float = 0.025, power: float = 0.80
) -> float:
    """The smallest paired difference distinguishable from ZERO at the given power.

    Note what this does and does not answer. It is the classical minimum detectable effect,
    against a null of no difference. Our pre-registered rule does not test that hypothesis —
    it asks whether the difference clears the margin. Use
    :func:`minimum_effect_for_superiority` for the power of the rule we actually run; the two
    differ by roughly the margin, which is not a rounding error.

    Feed it a *measured* discordance rate as soon as two arms exist, rather than the assumed
    0.25-0.45 range.
    """
    if n <= 0:
        raise MetricError("n must be positive")
    if not 0.0 < discordance_rate <= 1.0:
        raise MetricError(f"discordance rate must lie in (0, 1], got {discordance_rate}")
    z_alpha = _normal_quantile(1.0 - alpha / 2.0)
    z_power = _normal_quantile(power)
    return (z_alpha + z_power) * np.sqrt(discordance_rate / n)


def minimum_effect_for_superiority(
    n: int,
    discordance_rate: float,
    *,
    margin: float = H1_MARGIN,
    alpha: float = 0.025,
    power: float = 0.80,
) -> float:
    """The smallest true difference at which the *superiority verdict* fires, at given power.

    This is the power of the rule the pre-registration actually runs. Superiority requires
    the interval to clear ``margin``, not zero, so this sits roughly ``margin`` above
    :func:`minimum_detectable_effect`: about 9.2 points at n=876 and 35% discordance, against
    6.2 for the test-versus-zero question.

    That gap is the reason HARNESS.md §6 reports both numbers. Quoting only the
    test-versus-zero figure would describe a hypothesis the decision rule does not test.
    """
    return margin + minimum_detectable_effect(n, discordance_rate, alpha=alpha, power=power)


def superiority_power(
    true_difference: float,
    n: int,
    discordance_rate: float,
    *,
    margin: float = H1_MARGIN,
    alpha: float = 0.025,
) -> float:
    """Probability the superiority verdict fires, given a true difference.

    Normal approximation, same one :func:`minimum_detectable_effect` uses. At the margin
    itself this is close to ``alpha / 2`` by construction: a true effect exactly equal to the
    margin is not a detectable exceedance of it.
    """
    if n <= 0:
        raise MetricError("n must be positive")
    if not 0.0 < discordance_rate <= 1.0:
        raise MetricError(f"discordance rate must lie in (0, 1], got {discordance_rate}")
    se = np.sqrt(discordance_rate / n)
    z_alpha = _normal_quantile(1.0 - alpha / 2.0)
    return float(_normal_cdf((true_difference - margin) / se - z_alpha))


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
