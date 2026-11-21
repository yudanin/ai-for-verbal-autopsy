"""M12: what P6.1.4 keeps, creates and drops (plan §3, M12; questions 5 and 3).

Every case falls in one of four groups by whether at least one of P6.1.4's inputs (P3, P4.2,
P6.2.1) got it right and whether the fusion did: selected, dropped, created, none. The oracle
rate is the share at least one input gets right: a ceiling that needs knowing which input is
right. Per cause, each input's sensitivity and CSMF term are set against the fusion's, and for
each pair of inputs the double-fault rate (both wrong) and the disagreement rate (exactly one
right) say how differently they err (Kuncheva and Whitaker 2003).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from va.interpret import stats
from va.interpret.data import Bundle
from va.interpret.scope import FUSION_INPUTS

METHOD = "M12"
FUSION = "P6.1.4"
INPUTS = FUSION_INPUTS[FUSION]
GROUPS = ("selected", "dropped", "created", "none")


def analyse(bundle: Bundle, *, n_bootstrap: int = stats.N_BOOTSTRAP) -> dict:
    k, y = bundle.n_causes, bundle.truth
    fused = bundle.hits(FUSION)
    hits = {name: bundle.hits(name) for name in INPUTS}
    any_right = np.logical_or.reduce([hits[name] for name in INPUTS])
    group = {
        "selected": any_right & fused,
        "dropped": any_right & ~fused,
        "created": ~any_right & fused,
        "none": ~any_right & ~fused,
    }
    pairs = list(combinations(INPUTS, 2))
    columns = [group[g] for g in GROUPS] + [any_right, any_right.astype(float) - fused]
    for a, b in pairs:
        columns += [~hits[a] & ~hits[b], hits[a] ^ hits[b]]
    est = stats.mean_intervals(np.column_stack(columns).astype(np.float64), n_bootstrap=n_bootstrap)
    shares = dict(zip(GROUPS, est[:4], strict=True))
    oracle, gap = est[4], est[5]
    diversity = {
        f"{a} & {b}": {"double_fault": est[6 + 2 * i], "disagreement": est[7 + 2 * i]}
        for i, (a, b) in enumerate(pairs)
    }

    # Which inputs were right: the pattern and the fusion's agreement within it.
    patterns = []
    for mask in range(1 << len(INPUTS)):
        right = [name for j, name in enumerate(INPUTS) if mask >> j & 1]
        sel = np.ones(bundle.n, dtype=bool)
        for j, name in enumerate(INPUTS):
            sel &= hits[name] if mask >> j & 1 else ~hits[name]
        n_sel = int(sel.sum())
        patterns.append(
            {
                "inputs_right": right or ["none"],
                "cases": n_sel,
                "fusion_right": int((sel & fused).sum()),
            }
        )

    # Per cause: each input's sensitivity minus the fusion's, and its CSMF term against the
    # fusion's (positive = the fusion is closer), with intervals.
    onehot = np.eye(k)[y]
    probs = {name: bundle.probs[name] for name in (*INPUTS, FUSION)}

    def per_cause(weights: np.ndarray) -> np.ndarray:
        count = onehot.T @ weights
        safe = np.where(count > 0, count, 1.0)
        out = []
        err_f = stats.csmf_resampled_terms(probs[FUSION], y, k, weights)
        for name in INPUTS:
            out.append(onehot.T @ (weights * (hits[name].astype(float) - fused)) / safe)
            out.append(stats.csmf_resampled_terms(probs[name], y, k, weights) - err_f)
        return np.concatenate(out)

    pc = stats.statistic_intervals(per_cause, bundle.n, n_bootstrap=n_bootstrap)
    by_cause = []
    for c, cause in enumerate(bundle.label_space.causes):
        row = {
            "cause": cause,
            "cases": int(np.sum(y == c)),
            **{g: int(np.sum(group[g] & (y == c))) for g in GROUPS},
            "fusion_sensitivity": float(fused[y == c].mean()) if np.any(y == c) else None,
            "inputs": {},
        }
        for j, name in enumerate(INPUTS):
            row["inputs"][name] = {
                "sensitivity": float(hits[name][y == c].mean()) if np.any(y == c) else None,
                "sensitivity_minus_fusion": pc[(2 * j) * k + c],
                "csmf_term_fusion_better_by": pc[(2 * j + 1) * k + c],
            }
        row["an_input_ahead"] = [
            name
            for name in INPUTS
            if row["inputs"][name]["sensitivity_minus_fusion"]["low"] > 0
            or row["inputs"][name]["csmf_term_fusion_better_by"]["high"] < 0
        ]
        by_cause.append(row)
    by_cause.sort(key=lambda r: -r["dropped"])
    return {
        "result": {
            "fusion": FUSION,
            "inputs": list(INPUTS),
            "group_shares": shares,
            "oracle_rate": oracle,
            "oracle_gap": gap,
            "fusion_agreement": float(fused.mean()),
            "patterns": patterns,
            "diversity": diversity,
            "by_cause": by_cause,
        },
        "records": {
            "dropped": [bundle.record_ids[i] for i in np.flatnonzero(group["dropped"])],
            "created": [bundle.record_ids[i] for i in np.flatnonzero(group["created"])],
        },
    }


def summary(result: dict) -> list[str]:
    def pct(i):
        return f"{100 * i['estimate']:.1f}% ({100 * i['low']:.1f} to {100 * i['high']:.1f})"

    g = result["group_shares"]
    lines = [
        "groups: " + ", ".join(f"{name} {pct(g[name])}" for name in GROUPS),
        f"oracle {pct(result['oracle_rate'])} against fusion "
        f"{100 * result['fusion_agreement']:.1f}%; gap {pct(result['oracle_gap'])}",
    ]
    for pair, d in result["diversity"].items():
        lines.append(
            f"  {pair}: both wrong {pct(d['double_fault'])}, exactly one right "
            f"{pct(d['disagreement'])}"
        )
    ahead = [(r["cause"], r["an_input_ahead"]) for r in result["by_cause"] if r["an_input_ahead"]]
    lines.append(f"causes where an input is ahead of the fusion: {ahead}")
    return lines
