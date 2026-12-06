"""M7: P3's question importance with fold stability (plan §3, M7; question 2).

The stored grouped permutation importance (:mod:`va.explain`): on each outer fold's test cases
all columns of one question are shuffled together and the fall in agreement recorded; each fold
stores its top 20 questions. Reported: the top 20 per fold, how many folds list each question,
and its mean fall over the folds that list it. A question is fold-stable when all five list it.
A description of what this P3 fit depended on in PHMRC, not an explanation of any prediction and
not a clinical claim. On the holdout it needs P3's final model refitted (plan §7.2).
"""

from __future__ import annotations

import csv
from pathlib import Path

from va.interpret.data import OUTER, Bundle, run_file

METHOD = "M7"
ROLE = "P3"


def question_labels(codebook: str | Path | None) -> dict[str, str]:
    """Variable name -> question text, from the data file's codebook (empty without one)."""
    if not codebook:
        return {}
    with open(codebook, encoding="utf-8-sig", newline="") as handle:
        return {row["variable"]: row["question"] for row in csv.DictReader(handle)}


def analyse(
    bundle: Bundle,
    results: str | Path,
    codebook: str | Path | None = None,
    final_importance: dict | None = None,
) -> dict:
    """On the holdout, ``final_importance`` is P3's final model's question importance on the
    holdout cases (:func:`va.interpret.final.importance`)."""
    if bundle.set_name != OUTER:
        if final_importance is None:
            return {"result": {"status": "needs P3's final model refitted (plan §7.2)"}}
        labels = question_labels(codebook)
        top = [
            {"question": g["group"], "text": labels.get(g["group"], ""), "fall": g["mean"]}
            for g in final_importance["groups"]
        ]
        return {"result": {"final_model": {**final_importance, "groups": top}}}
    stored = run_file(results, ROLE, bundle.fold_scheme_hash, "importance.json") or {}
    folds = stored.get("folds", [])
    labels = question_labels(codebook)
    listed: dict[str, list[float]] = {}
    per_fold = []
    for fold in folds:
        groups = fold["groups"]
        per_fold.append(
            {
                "fold": fold["fold_id"],
                "baseline_agreement": fold["baseline"],
                "pseudo_r2": fold.get("pseudo_r2"),
                "questions_measured": fold.get("groups_measured"),
                "top": [{"question": g["group"], "fall": g["mean"]} for g in groups],
            }
        )
        for g in groups:
            listed.setdefault(g["group"], []).append(g["mean"])
    n_folds = len(folds)
    questions = [
        {
            "question": q,
            "text": labels.get(q, ""),
            "folds_listing": len(falls),
            "fold_stable": len(falls) == n_folds,
            "mean_fall_where_listed": sum(falls) / len(falls),
        }
        for q, falls in listed.items()
    ]
    questions.sort(key=lambda r: (-r["folds_listing"], -r["mean_fall_where_listed"]))
    return {"result": {"folds": per_fold, "questions": questions, "n_folds": n_folds}}


def summary(result: dict) -> list[str]:
    if "final_model" in result:
        top = result["final_model"]["groups"]
        return ["final model, holdout top questions: " + ", ".join(g["question"] for g in top)]
    if "questions" not in result:
        return [result.get("status", "")]
    stable = [q for q in result["questions"] if q["fold_stable"]]
    lines = [f"{len(stable)} questions are in the top 20 of all {result['n_folds']} folds:"]
    for q in stable[:12]:
        lines.append(
            f"  {q['question']:<12} {100 * q['mean_fall_where_listed']:.1f} points  {q['text']}"
        )
    return lines
