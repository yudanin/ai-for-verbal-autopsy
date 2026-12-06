"""The paired bootstrap every method uses (plan M2, "Uncertainty").

10,000 resamples of the cases, seed 0, cases sorted by record id, as for H1–H5. Each replicate
draws its cases exactly as :func:`va.metrics.inference.paired_bootstrap` draws them
(``rng.integers(0, n, size=n)`` per replicate, in order), so an overall agreement difference here
has the same interval as the harness's at the same level. A replicate is handled as a vector of
case counts, which lets one pass compute many statistics on the same resamples.

The intervals are descriptive: no hypothesis is tested.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

from va.metrics.csmf import N_COMPOSITIONS, compositions

N_BOOTSTRAP = 10_000
SEED = 0
LEVEL = 0.95
#: Replicates per block of count vectors: bounds memory at about 40 MB for 5,000 cases.
BLOCK = 1_000


def replicate_counts(
    n: int, *, n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED, block: int = BLOCK
) -> Iterator[np.ndarray]:
    """Blocks of ``(replicates, n)`` case counts, one row per bootstrap replicate."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_bootstrap:
        size = min(block, n_bootstrap - done)
        counts = np.empty((size, n), dtype=np.float64)
        for i in range(size):
            counts[i] = np.bincount(rng.integers(0, n, size=n), minlength=n)
        yield counts
        done += size


def interval(estimate: float, draws: np.ndarray, level: float = LEVEL) -> dict[str, float]:
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return {"estimate": float(estimate), "low": float(low), "high": float(high)}


def mean_intervals(
    values: np.ndarray, *, n_bootstrap: int = N_BOOTSTRAP, seed: int = SEED, level: float = LEVEL
) -> list[dict[str, float]]:
    """Intervals for the means of the columns of ``values`` (cases, statistics)."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    n = values.shape[0]
    draws = np.vstack(
        [c @ values / n for c in replicate_counts(n, n_bootstrap=n_bootstrap, seed=seed)]
    )
    estimates = values.mean(axis=0)
    return [interval(estimates[j], draws[:, j], level) for j in range(values.shape[1])]


def statistic_intervals(
    statistic: Callable[[np.ndarray], np.ndarray],
    n: int,
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
    level: float = LEVEL,
) -> list[dict[str, float]]:
    """Intervals for a vector statistic of case weights: ``statistic(weights)`` gets one weight
    per case (all ones for the sample itself, the case counts for a replicate)."""
    estimate = np.atleast_1d(np.asarray(statistic(np.ones(n)), dtype=np.float64))
    draws = np.empty((n_bootstrap, estimate.size), dtype=np.float64)
    row = 0
    for block in replicate_counts(n, n_bootstrap=n_bootstrap, seed=seed):
        for counts in block:
            draws[row] = statistic(counts)
            row += 1
    if not (np.all(np.isfinite(estimate)) and np.all(np.isfinite(draws))):
        raise ValueError("a bootstrap statistic returned a non-finite value")
    return [interval(estimate[j], draws[:, j], level) for j in range(estimate.size)]


def csmf_resampled_terms(
    probs: np.ndarray, truth: np.ndarray, n_causes: int, weights: np.ndarray
) -> np.ndarray:
    """Per-cause absolute errors behind the resampled CSMF accuracy, for weighted cases.

    The same computation as :func:`va.metrics.csmf.csmf_accuracy_resampled` (500 flat-Dirichlet
    compositions over the causes present, seed 0, Murray's denominator per composition), with each
    case counted ``weights[i]`` times. Returns ``err[c]`` = the mean over compositions of
    ``|predicted_c - true_c| / worst``, so ``1 - err.sum()`` is the resampled CSMF accuracy.
    """
    cause_weight = np.bincount(truth, weights=weights, minlength=n_causes)
    sums = (np.eye(n_causes)[truth] * weights[:, None]).T @ probs
    present = np.flatnonzero(cause_weight)
    means = np.zeros_like(sums)
    means[present] = sums[present] / cause_weight[present, None]
    drawn = compositions(present, n_causes, n=N_COMPOSITIONS)
    predicted = drawn @ means
    predicted /= predicted.sum(axis=1, keepdims=True)
    worst = 2.0 * (1.0 - drawn.min(axis=1))
    return (np.abs(predicted - drawn) / worst[:, None]).mean(axis=0)


def csmf_natural_terms(
    probs: np.ndarray, truth: np.ndarray, n_causes: int, weights: np.ndarray
) -> np.ndarray:
    """Per-cause absolute errors behind CSMF accuracy on the cases' own cause mix:
    ``1 - err.sum()`` is Murray's CSMF accuracy against the weighted cases' true shares."""
    true = np.bincount(truth, weights=weights, minlength=n_causes)
    true /= true.sum()
    predicted = (probs * weights[:, None]).sum(axis=0) / weights.sum()
    return np.abs(predicted - true) / (2.0 * (1.0 - true.min()))


def ece(probs: np.ndarray, truth: np.ndarray, weights: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with each case counted ``weights[i]`` times: the harness's
    top-label ECE (:func:`va.metrics.calibration.reliability_curve`, right-closed equal-width
    bins, the first also closed on the left)."""
    confidence = probs.max(axis=1)
    hit = (np.argmax(probs, axis=1) == truth).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    count = np.bincount(index, weights=weights, minlength=n_bins)
    conf_sum = np.bincount(index, weights=weights * confidence, minlength=n_bins)
    hit_sum = np.bincount(index, weights=weights * hit, minlength=n_bins)
    filled = count > 0
    gaps = np.abs(conf_sum[filled] - hit_sum[filled])
    return float(gaps.sum() / weights.sum())
