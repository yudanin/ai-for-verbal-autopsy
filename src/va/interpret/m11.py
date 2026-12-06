"""M11: referral curve (plan §3, M11; question 6).

Cases sorted by the pipeline's top probability; for each share x from 0% to 50% the least
confident x go to a physician and agreement is computed on the rest. Each curve also marks where
the abstention rule (top probability below 0.4) would place it.
"""

from __future__ import annotations

import numpy as np

from va.interpret import stats
from va.interpret.data import Bundle
from va.policy import ThresholdPolicy

METHOD = "M11"
PIPELINES = ("P3", "P6.1.4", "P6.2.1")
SHARES = np.round(np.arange(0.0, 0.501, 0.01), 2)


def curve(confidence: np.ndarray, hit: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Agreement on the cases kept after referring the least confident share of the (weighted)
    cases, for each share in :data:`SHARES`. Whole cases are referred, in a fixed order."""
    order = np.lexsort((np.arange(confidence.size), confidence))
    w, h = weights[order], hit[order]
    referred_weight = np.cumsum(w)
    total = referred_weight[-1]
    kept_hits = h @ w - np.cumsum(w * h)
    out = np.empty(SHARES.size)
    for j, x in enumerate(SHARES):
        cut = int(np.searchsorted(referred_weight, x * total, side="left")) if x > 0 else -1
        if cut < 0:
            out[j] = (w @ h) / total
        else:
            kept = total - referred_weight[cut]
            out[j] = kept_hits[cut] / kept if kept > 0 else np.nan
    return out


def analyse(bundle: Bundle, *, n_bootstrap: int = stats.N_BOOTSTRAP) -> dict:
    cutoff = ThresholdPolicy().cutoff
    out = {}
    for pipeline in PIPELINES:
        confidence = bundle.probs[pipeline].max(axis=1)
        hit = bundle.hits(pipeline).astype(np.float64)
        bands = stats.statistic_intervals(
            lambda w, c=confidence, h=hit: curve(c, h, w), bundle.n, n_bootstrap=n_bootstrap
        )
        below = confidence < cutoff
        out[pipeline] = {
            "curve": [
                {"referred": float(x), **band} for x, band in zip(SHARES, bands, strict=True)
            ],
            "abstention_rule": {
                "cutoff": cutoff,
                "referred_share": float(below.mean()),
                "agreement_kept": float(hit[~below].mean()) if (~below).any() else None,
            },
        }
    return {"result": out}


def summary(result: dict) -> list[str]:
    lines = []
    for pipeline, r in result.items():
        pts = {round(p["referred"], 2): p for p in r["curve"]}
        a = r["abstention_rule"]
        lines.append(
            f"{pipeline:<8} kept agreement at 0/10/20/30% referred: "
            + ", ".join(f"{pts[x]['estimate']:.3f}" for x in (0.0, 0.1, 0.2, 0.3))
            + f"; the 0.4 rule refers {100 * a['referred_share']:.0f}% and keeps "
            f"{a['agreement_kept']:.3f}"
        )
    return lines
