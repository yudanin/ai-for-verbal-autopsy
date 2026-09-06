"""Comparing two arms: paired bootstrap intervals, Holm correction, the H1 decision rule.

This module implements HARNESS.md §6. Nothing here decides anything on its own — it turns
two prediction sets into the interval and the verdict the pre-registration asks for.

Three properties are load-bearing:

* **Paired.** The same records are resampled for both arms in every bootstrap replicate.
  A6 minus A3 is a paired difference because both arms scored the same records under the
  same fold file; resampling them independently would throw that away and widen the
  interval for no reason.
* **Corrected.** P6.1 and P6.2 both carry H1, so the family has two tests. Holm is applied
  across the family, and intervals are reported at 97.5%.
* **Three-way.** We are underpowered for a 3-point margin. An interval that includes zero
  and the margin is *inconclusive*, and saying so is not the same as reporting a null.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from va.metrics.csmf import MetricError

#: Bootstrap replicates for a paired difference interval.
N_BOOTSTRAP = 10_000

#: Interval level for the H1 family: two tests under Holm.
H1_LEVEL = 0.975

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

    Used for CSMF accuracy, which is not a per-record score and so cannot be averaged.
    ``statistic(idx)`` receives an array of record positions and returns the difference
    between the two arms computed on that resample.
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


def h1_outcome(interval: Interval, *, margin: float = H1_MARGIN) -> Outcome:
    """The pre-registered three-way verdict.

    Superior when the whole interval sits above the margin; ruled out when the whole
    interval sits below it; inconclusive when the interval spans it. "Inconclusive" is a
    distinct answer from "no effect", and the plan requires it to be reported as such.
    """
    if interval.low > margin:
        return Outcome.SUPERIOR
    if interval.high < margin:
        return Outcome.RULED_OUT
    return Outcome.INCONCLUSIVE


def csmf_non_inferior(interval: Interval, *, margin: float = H5_CSMF_MARGIN) -> bool:
    """H5: the CSMF difference (arm minus comparator) must not fall below ``-margin``."""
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


def holm(p_values: dict[str, float], *, alpha: float = 0.05) -> list[HolmResult]:
    """Holm step-down correction across a family of tests.

    With the two-member H1 family this means: test the smaller p-value at ``alpha/2``, and
    the larger at ``alpha`` only if the first passes. Holm is uniformly at least as powerful
    as Bonferroni and needs no independence assumption. Results come back sorted by p-value.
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
    """The smallest paired difference detectable at the given power.

    This is the calculation behind the power table in HARNESS.md §6. Feed it a *measured*
    discordance rate as soon as two arms exist, rather than the assumed 0.25-0.45 range.
    """
    if n <= 0:
        raise MetricError("n must be positive")
    if not 0.0 < discordance_rate <= 1.0:
        raise MetricError(f"discordance rate must lie in (0, 1], got {discordance_rate}")
    z_alpha = _normal_quantile(1.0 - alpha / 2.0)
    z_power = _normal_quantile(power)
    return (z_alpha + z_power) * np.sqrt(discordance_rate / n)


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
