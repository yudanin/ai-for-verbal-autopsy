"""Exact per-cause splits of a difference between two pipelines (M2's arithmetic, reused by M3,
M12 and M13).

Each returns one interval per cause, in label-space order, then one for the whole difference;
the per-cause estimates add up exactly to the whole.
"""

from __future__ import annotations

import numpy as np

from va.interpret import stats
from va.interpret.data import Bundle

NATURAL = "natural"
RESAMPLED = "resampled"


def agreement(
    bundle: Bundle, a: str, b: str, *, n_bootstrap: int = stats.N_BOOTSTRAP
) -> list[dict[str, float]]:
    """``a − b`` in agreement; cause c's term is the mean of ``[y = c](hit_a − hit_b)``."""
    diff = bundle.hits(a).astype(np.float64) - bundle.hits(b).astype(np.float64)
    per_case = np.eye(bundle.n_causes)[bundle.truth] * diff[:, None]
    return stats.mean_intervals(np.column_stack([per_case, diff]), n_bootstrap=n_bootstrap)


def csmf(
    bundle: Bundle, a: str, b: str, kind: str = RESAMPLED, *, n_bootstrap: int = stats.N_BOOTSTRAP
) -> list[dict[str, float]]:
    """``a − b`` in CSMF accuracy: cause c's term is the fall in its scaled absolute error."""
    terms = stats.csmf_resampled_terms if kind == RESAMPLED else stats.csmf_natural_terms
    probs_a, probs_b = bundle.probs[a], bundle.probs[b]
    y, k = bundle.truth, bundle.n_causes

    def gain(weights: np.ndarray) -> np.ndarray:
        g = terms(probs_b, y, k, weights) - terms(probs_a, y, k, weights)
        return np.append(g, g.sum())

    return stats.statistic_intervals(gain, bundle.n, n_bootstrap=n_bootstrap)
