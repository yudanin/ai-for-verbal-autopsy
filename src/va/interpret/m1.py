"""M1: the standard profile of each pipeline (plan §3, M1; background for questions 1–6).

For every pipeline in scope, on the same cases: McFadden's pseudo-R² against the cause shares its
model trained on (both sides smoothed as :mod:`va.explain` smooths them), per-cause sensitivity
and precision; for a fusion, the stored input-shuffle importance and the combiner the selection
rule chose in each fit. The stored importance and choices belong to the outer folds; on the
holdout they need the final models refitted (plan §7.2) and are reported as not stored.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from va.explain import SMOOTHING, smooth
from va.interpret.data import OUTER, Bundle, run_file
from va.interpret.scope import FUSION_INPUTS, SCOPE

METHOD = "M1"
ROLES = tuple(SCOPE)


def pseudo_r2(bundle: Bundle, role: str) -> dict:
    if bundle.prior is None:
        raise ValueError("M1 needs the fold file: load the bundle with assignment=")
    rows = np.arange(bundle.n)
    probs = bundle.probs[role]
    model = np.log(smooth(probs)[rows, bundle.truth]).sum()
    null = np.log(smooth(bundle.prior)[rows, bundle.truth]).sum()
    return {
        "pseudo_r2": float(1.0 - model / null),
        "smoothing": SMOOTHING,
        "cases_without_probability": int((probs[rows, bundle.truth] <= 0).sum()),
    }


def profile(
    bundle: Bundle,
    role: str,
    results: str | Path | None = None,
    holdout_importance: dict | None = None,
) -> dict:
    y = bundle.truth
    top = bundle.top(role)
    hit = top == y
    rows = []
    for c, cause in enumerate(bundle.label_space.causes):
        truly, assigned = y == c, top == c
        rows.append(
            {
                "cause": cause,
                "cases": int(truly.sum()),
                "assigned": int(assigned.sum()),
                "sensitivity": float(hit[truly].mean()) if truly.any() else None,
                "precision": float(hit[assigned].mean()) if assigned.any() else None,
            }
        )
    out = {"agreement": float(hit.mean()), **pseudo_r2(bundle, role), "by_cause": rows}
    if role in FUSION_INPUTS and results is not None:
        if bundle.set_name == OUTER:
            importance = run_file(results, role, bundle.fold_scheme_hash, "importance.json")
            selection = run_file(results, role, bundle.fold_scheme_hash, "selection.json")
            out["input_shuffle_importance"] = [
                {"fold": f["fold_id"], "baseline": f["baseline"], "groups": f["groups"]}
                for f in (importance or {}).get("folds", [])
            ]
            out["combiner"] = [
                {"fit": f["fold_id"], "chosen": f["chosen"]}
                for f in (selection or {}).get("fits", [])
            ]
        else:
            refit = (holdout_importance or {}).get(role)
            out["input_shuffle_importance"] = (
                [refit] if refit else "not computed: needs the final combiner refitted"
            )
    return out


def analyse(
    bundle: Bundle, results: str | Path | None = None, holdout_importance: dict | None = None
) -> dict:
    """``holdout_importance``: on the holdout, the final combiners' input importance
    (:func:`va.interpret.final.importance`), by role."""
    return {
        "result": {
            role: profile(bundle, role, results, holdout_importance) for role in bundle.probs
        }
    }


def summary(result: dict) -> list[str]:
    lines = []
    for role, p in sorted(result.items(), key=lambda kv: -kv[1]["agreement"]):
        lines.append(
            f"{role:<16} agreement {p['agreement']:.3f}, pseudo-R² {p['pseudo_r2']:.3f} "
            f"({p['cases_without_probability']} cases gave the true cause probability 0)"
        )
        for c in p.get("combiner", []):
            lines.append(f"    {c['fit']}: {c['chosen'].get('name')}")
    return lines
