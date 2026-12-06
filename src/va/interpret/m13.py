"""M13: why prompted fusion falls below P3 (plan §3, M13; questions 1 and 5).

P6.2.1 − P3 = (P3.2 Gemma 4 − P3) + (P6.2.1 − P3.2 Gemma 4): the language model reading the
questionnaire alone against P3, and what adding the narrative gives inside the language model.
Both parts are split by cause (agreement and resampled CSMF accuracy). The cases P3 gets right and
P6.2.1 gets wrong are split by whether P3.2 Gemma 4 gets them right. The clean version, with
P6.2.1's own prompt and the narrative deleted, comes from M9a's condition 5.
"""

from __future__ import annotations

import numpy as np

from va.interpret import split, stats
from va.interpret.data import Bundle

METHOD = "M13"
ROLES = ("P3", "P3.2-gemma", "P6.2.1")


def analyse(bundle: Bundle, *, n_bootstrap: int = stats.N_BOOTSTRAP) -> dict:
    k, y = bundle.n_causes, bundle.truth
    parts = {
        "questionnaire_reading": ("P3.2-gemma", "P3"),
        "narrative_added": ("P6.2.1", "P3.2-gemma"),
        "total": ("P6.2.1", "P3"),
    }
    agreement = {
        n: split.agreement(bundle, a, b, n_bootstrap=n_bootstrap) for n, (a, b) in parts.items()
    }
    csmf = {
        n: split.csmf(bundle, a, b, split.RESAMPLED, n_bootstrap=n_bootstrap)
        for n, (a, b) in parts.items()
    }
    p3, q, p621 = (bundle.hits(r) for r in ROLES)
    lost = p3 & ~p621
    lost_f = lost.astype(np.float64)
    right_f = (lost & q).astype(np.float64)

    def within_lost(weights: np.ndarray) -> np.ndarray:
        share = (weights @ right_f) / max(weights @ lost_f, 1e-12)
        return np.array([share, 1.0 - share])

    lost_split = stats.statistic_intervals(within_lost, bundle.n, n_bootstrap=n_bootstrap)
    by_cause = []
    for c, cause in enumerate(bundle.label_space.causes):
        sel = y == c
        by_cause.append(
            {
                "cause": cause,
                "cases": int(sel.sum()),
                "sensitivity": {r: float(bundle.hits(r)[sel].mean()) for r in ROLES}
                if sel.any()
                else None,
                **{f"agreement_{n}": agreement[n][c] for n in parts},
                **{f"csmf_{n}": csmf[n][c] for n in parts},
                "lost_p32_right": int((lost & q & sel).sum()),
                "lost_p32_wrong": int((lost & ~q & sel).sum()),
            }
        )
    by_cause.sort(key=lambda r: r["agreement_total"]["estimate"])
    return {
        "result": {
            "agreement_levels": {r: float(bundle.hits(r).mean()) for r in ROLES},
            "agreement": {n: agreement[n][k] for n in parts},
            "csmf_accuracy_resampled": {n: csmf[n][k] for n in parts},
            "p3_right_p621_wrong": {
                "cases": int(lost.sum()),
                "p32_gemma_right": lost_split[0],
                "p32_gemma_wrong": lost_split[1],
            },
            "by_cause": by_cause,
        },
        "records": {
            "p3_right_p621_wrong_p32_right": [
                bundle.record_ids[i] for i in np.flatnonzero(lost & q)
            ],
        },
    }


def summary(result: dict) -> list[str]:
    def pts(i, d=1):
        return f"{100 * i['estimate']:+.{d}f} ({100 * i['low']:+.{d}f} to {100 * i['high']:+.{d}f})"

    lines = [
        f"{n:<22} agreement {pts(result['agreement'][n])}, resampled CSMF accuracy "
        f"{pts(result['csmf_accuracy_resampled'][n], 2)}"
        for n in ("questionnaire_reading", "narrative_added", "total")
    ]
    lost = result["p3_right_p621_wrong"]
    lines.append(
        f"P3 right, P6.2.1 wrong: {lost['cases']} cases; of these, P3.2 Gemma right "
        f"{100 * lost['p32_gemma_right']['estimate']:.1f}%, wrong "
        f"{100 * lost['p32_gemma_wrong']['estimate']:.1f}%"
    )
    return lines
