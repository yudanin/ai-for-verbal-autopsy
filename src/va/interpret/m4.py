"""M4: combiner behaviour (plan §3, M4; question 3).

On the cases where P6.1.4's three inputs do not all name the same top cause, which input's
answer the fusion gives, and how often it is right when it does, by pattern of disagreement.
"""

from __future__ import annotations

import numpy as np

from va.interpret import stats
from va.interpret.data import Bundle
from va.interpret.scope import FUSION_INPUTS

METHOD = "M4"
FUSION = "P6.1.4"
INPUTS = FUSION_INPUTS[FUSION]


def patterns(bundle: Bundle) -> dict[str, np.ndarray]:
    """Disagreement pattern of each case: who stands alone, or all differ, or all agree."""
    a, b, c = (bundle.top(name) for name in INPUTS)
    out = {
        "all agree": (a == b) & (b == c),
        "all differ": (a != b) & (b != c) & (a != c),
    }
    for j, name in enumerate(INPUTS):
        others = [x for i, x in enumerate((a, b, c)) if i != j]
        mine = (a, b, c)[j]
        out[f"{name} alone"] = (others[0] == others[1]) & (mine != others[0])
    return out


def analyse(bundle: Bundle, *, n_bootstrap: int = stats.N_BOOTSTRAP) -> dict:
    tops = {name: bundle.top(name) for name in INPUTS}
    fused_top = bundle.top(FUSION)
    fused_hit = (fused_top == bundle.truth).astype(np.float64)
    cells, labels = [], []
    for pattern, sel in patterns(bundle).items():
        options = {f"follows {name}": fused_top == tops[name] for name in INPUTS}
        if pattern.endswith(" alone"):
            alone = pattern.removesuffix(" alone")
            pair = [n for n in INPUTS if n != alone]
            options = {
                f"follows {alone}": fused_top == tops[alone],
                f"follows {pair[0]} and {pair[1]}": fused_top == tops[pair[0]],
            }
        elif pattern == "all agree":
            options = {"follows all": fused_top == tops[INPUTS[0]]}
        followed_any = np.logical_or.reduce(list(options.values()))
        options["follows none"] = ~followed_any
        for option, mask in options.items():
            cells.append(sel & mask)
            labels.append((pattern, option))

    cell_masks = np.column_stack(cells).astype(np.float64)

    def rates(weights: np.ndarray) -> np.ndarray:
        n_cell = weights @ cell_masks
        right = (weights * fused_hit) @ cell_masks
        return np.where(n_cell > 0, right / np.where(n_cell > 0, n_cell, 1.0), 0.0)

    agreement = stats.statistic_intervals(rates, bundle.n, n_bootstrap=n_bootstrap)
    table: dict[str, dict] = {}
    for (pattern, option), mask, agr in zip(labels, cells, agreement, strict=True):
        entry = table.setdefault(pattern, {"cases": 0, "options": {}})
        n_cell = int(mask.sum())
        entry["cases"] += n_cell
        entry["options"][option] = {"cases": n_cell, "fusion_agreement": agr if n_cell else None}
    return {"result": {"fusion": FUSION, "inputs": list(INPUTS), "patterns": table}}


def summary(result: dict) -> list[str]:
    lines = []
    for pattern, entry in result["patterns"].items():
        parts = []
        for option, cell in entry["options"].items():
            share = cell["cases"] / entry["cases"] if entry["cases"] else 0
            agr = cell["fusion_agreement"]
            parts.append(
                f"{option} {100 * share:.0f}%"
                + (f" (right {100 * agr['estimate']:.0f}%)" if agr else "")
            )
        lines.append(f"{pattern:<16} {entry['cases']:>5} cases: " + "; ".join(parts))
    return lines
