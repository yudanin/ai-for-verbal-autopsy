"""M6: stratified gain (plan §3, M6; question 1).

The agreement difference against P3 within fixed groups of cases: narrative length in quintiles,
the PHMRC site, P3's top probability in quintiles, and Chu's Level 3 cause group.
"""

from __future__ import annotations

import numpy as np

from va.cause_groups import CHU_LEVEL_3
from va.interpret import stats
from va.interpret.data import Bundle
from va.interpret.scope import COMPARATOR

METHOD = "M6"
PIPELINES = ("P6.1.4", "P6.2.1")


def _quintiles(values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    edges = np.quantile(values, [0.2, 0.4, 0.6, 0.8])
    index = np.searchsorted(edges, values, side="right")
    bounds = [values.min(), *edges, values.max()]
    labels = [f"Q{q + 1} ({bounds[q]:.3g} to {bounds[q + 1]:.3g})" for q in range(5)]
    return index, labels


def strata(bundle: Bundle) -> dict[str, tuple[np.ndarray, list[str]]]:
    length_index, length_labels = _quintiles(bundle.narrative_words.astype(np.float64))
    conf_index, conf_labels = _quintiles(bundle.probs[COMPARATOR].max(axis=1))
    sites = sorted(set(bundle.sites))
    site_index = np.array([sites.index(s) for s in bundle.sites])
    groups = list(CHU_LEVEL_3.groups)
    causes = bundle.label_space.causes
    group_index = np.array([groups.index(CHU_LEVEL_3.cause_group[causes[c]]) for c in bundle.truth])
    return {
        "narrative_words": (length_index, length_labels),
        "site": (site_index, sites),
        "p3_top_probability": (conf_index, conf_labels),
        "chu_level_3": (group_index, groups),
    }


def analyse(bundle: Bundle, *, n_bootstrap: int = stats.N_BOOTSTRAP) -> dict:
    p3 = bundle.hits(COMPARATOR).astype(np.float64)
    out: dict[str, dict] = {}
    for name, (index, labels) in strata(bundle).items():
        member = np.eye(len(labels))[index]
        rows = {}
        for pipeline in PIPELINES:
            diff = bundle.hits(pipeline).astype(np.float64) - p3

            def within(weights: np.ndarray, diff=diff, member=member) -> np.ndarray:
                n_group = weights @ member
                return ((weights * diff) @ member) / np.where(n_group > 0, n_group, 1.0)

            rows[pipeline] = stats.statistic_intervals(within, bundle.n, n_bootstrap=n_bootstrap)
        out[name] = [
            {
                "group": label,
                "cases": int(member[:, g].sum()),
                "p3_agreement": float(p3[index == g].mean()) if np.any(index == g) else None,
                **{f"{p}_minus_p3": rows[p][g] for p in PIPELINES},
            }
            for g, label in enumerate(labels)
        ]
    return {"result": out}


def summary(result: dict) -> list[str]:
    lines = []
    for name, rows in result.items():
        lines.append(f"{name}:")
        for r in rows:
            parts = []
            for p in PIPELINES:
                d = r[f"{p}_minus_p3"]
                est, low, high = (100 * d[x] for x in ("estimate", "low", "high"))
                parts.append(f"{p} {est:+.1f} ({low:+.1f} to {high:+.1f})")
            lines.append(f"  {r['group']:<28} {r['cases']:>5} cases: " + "; ".join(parts))
    return lines
