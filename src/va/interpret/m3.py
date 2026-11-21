"""M3: recalibration against new information (plan §3, M3; questions 1 and 5).

P6.1.0-trained runs the same combiner search as P6.1.4 over P3 alone, so
(P6.1.0-trained − P3) is what a trained combiner gains from P3's probabilities alone
("recalibration"), and (P6.1.4 − P6.1.0-trained) is what the narrative inputs add
("information"). Both parts are given for agreement, resampled CSMF accuracy and ECE (for ECE a
positive part means better calibrated), and both are split by cause. The cause-share view lists,
for each cause, P3's, P6.1.0-trained's and P6.1.4's predicted shares against the true share.
"""

from __future__ import annotations

import numpy as np

from va.interpret import split, stats
from va.interpret.data import Bundle

METHOD = "M3"
ROLES = ("P3", "P6.1.0-trained", "P6.1.4")
CONTROL = "P6.1.0-trained"


def analyse(bundle: Bundle, *, n_bootstrap: int = stats.N_BOOTSTRAP) -> dict:
    k, y = bundle.n_causes, bundle.truth
    parts = {
        "recalibration": (CONTROL, "P3"),
        "information": ("P6.1.4", CONTROL),
        "total": ("P6.1.4", "P3"),
    }
    agreement = {
        name: split.agreement(bundle, a, b, n_bootstrap=n_bootstrap)
        for name, (a, b) in parts.items()
    }
    csmf = {
        name: split.csmf(bundle, a, b, split.RESAMPLED, n_bootstrap=n_bootstrap)
        for name, (a, b) in parts.items()
    }

    def ece_parts(weights: np.ndarray) -> np.ndarray:
        e = {role: stats.ece(bundle.probs[role], y, weights) for role in ROLES}
        return np.array(
            [e["P3"] - e[CONTROL], e[CONTROL] - e["P6.1.4"], e["P3"] - e["P6.1.4"], *e.values()]
        )

    ece = stats.statistic_intervals(ece_parts, bundle.n, n_bootstrap=n_bootstrap)
    true_share = np.bincount(y, minlength=k) / bundle.n
    shares = {role: bundle.probs[role].mean(axis=0) for role in ROLES}
    by_cause = []
    for c, cause in enumerate(bundle.label_space.causes):
        by_cause.append(
            {
                "cause": cause,
                "cases": int(np.sum(y == c)),
                "true_share": float(true_share[c]),
                "predicted_share": {role: float(shares[role][c]) for role in ROLES},
                **{f"agreement_{name}": agreement[name][c] for name in parts},
                **{f"csmf_{name}": csmf[name][c] for name in parts},
            }
        )
    by_cause.sort(key=lambda r: -r["csmf_total"]["estimate"])
    return {
        "result": {
            "parts": {name: {"minus": b, "from": a} for name, (a, b) in parts.items()},
            "agreement": {name: agreement[name][k] for name in parts},
            "csmf_accuracy_resampled": {name: csmf[name][k] for name in parts},
            "ece_improvement": dict(zip(parts, ece[:3], strict=True)),
            "ece": dict(zip(ROLES, ece[3:], strict=True)),
            "by_cause": by_cause,
        }
    }


def summary(result: dict) -> list[str]:
    def pts(i, d=1):
        return f"{100 * i['estimate']:+.{d}f} ({100 * i['low']:+.{d}f} to {100 * i['high']:+.{d}f})"

    lines = []
    for name in ("recalibration", "information", "total"):
        lines.append(
            f"{name:<14} agreement {pts(result['agreement'][name])}, resampled CSMF accuracy "
            f"{pts(result['csmf_accuracy_resampled'][name], 2)}, ECE better by "
            f"{pts(result['ece_improvement'][name], 2)} points"
        )
    return lines
