"""Calibration: reliability curves and expected calibration error, reported for every arm.

H4 asks whether an arm's stated probability means anything. It matters here more than in a
typical classification study, because the abstention policy thresholds on that probability:
a 0.4 cutoff on an uncalibrated arm is an arbitrary cutoff on an arbitrary number.

This module measures **top-label** calibration — the confidence of the assigned cause
against whether that cause matched the reference. That is the quantity the threshold policy
actually acts on. Calibration is measured here and fitted elsewhere: per-arm calibration is
fitted on training folds only (HARNESS.md §7), never on the data being scored.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from va.metrics.csmf import MetricError

#: Default number of equal-width confidence bins.
N_BINS = 10


@dataclass(frozen=True)
class Bin:
    """One bin of a reliability curve.

    Bins are right-closed — ``(lower, upper]`` — with one exception: the first bin also
    includes its lower edge, so a confidence of exactly 0 has somewhere to go. In practice a
    probability vector over *C* causes has a maximum of at least ``1/C``, so the first bins
    are usually empty.
    """

    lower: float
    upper: float
    count: int
    mean_confidence: float | None
    observed_agreement: float | None

    @property
    def gap(self) -> float | None:
        """Confidence minus observed agreement. Positive means overconfident."""
        if self.mean_confidence is None or self.observed_agreement is None:
            return None
        return self.mean_confidence - self.observed_agreement


@dataclass(frozen=True)
class Reliability:
    """A reliability curve plus its summary errors."""

    bins: tuple[Bin, ...]
    ece: float
    mce: float
    n: int

    @property
    def populated_bins(self) -> tuple[Bin, ...]:
        return tuple(b for b in self.bins if b.count > 0)


def reliability_curve(
    confidence: Sequence[float],
    correct: Sequence[bool],
    *,
    n_bins: int = N_BINS,
) -> Reliability:
    """Bin predictions by confidence and compare stated confidence to observed agreement.

    Args:
        confidence: the probability the arm gave the cause it assigned.
        correct: whether that assigned cause matched the reference.
        n_bins: equal-width bins over [0, 1].

    Returns:
        The curve, its expected calibration error (count-weighted mean absolute gap) and
        its maximum calibration error (the worst populated bin).
    """
    conf = np.asarray(confidence, dtype=np.float64)
    hit = np.asarray(correct, dtype=bool)
    if conf.shape != hit.shape:
        raise MetricError(f"confidence and correct differ in shape: {conf.shape} vs {hit.shape}")
    if conf.size == 0:
        raise MetricError("nothing to calibrate")
    if np.any(conf < 0) or np.any(conf > 1):
        raise MetricError("confidences must lie in [0, 1]")
    if n_bins < 2:
        raise MetricError("a reliability curve needs at least two bins")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right-closed bins so that a confidence of exactly 1.0 lands in the top bin.
    index = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)

    bins: list[Bin] = []
    weighted_gap = 0.0
    worst = 0.0
    for b in range(n_bins):
        mask = index == b
        count = int(mask.sum())
        if count == 0:
            bins.append(Bin(float(edges[b]), float(edges[b + 1]), 0, None, None))
            continue
        mean_conf = float(conf[mask].mean())
        observed = float(hit[mask].mean())
        gap = abs(mean_conf - observed)
        weighted_gap += count * gap
        worst = max(worst, gap)
        bins.append(Bin(float(edges[b]), float(edges[b + 1]), count, mean_conf, observed))

    return Reliability(
        bins=tuple(bins),
        ece=weighted_gap / conf.size,
        mce=worst,
        n=int(conf.size),
    )


def top_label_confidence(probs: np.ndarray) -> np.ndarray:
    """The probability an arm gave the cause it assigned — what the threshold policy sees."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2:
        raise MetricError(f"probs must be 2-D, got shape {probs.shape}")
    return probs.max(axis=1)
