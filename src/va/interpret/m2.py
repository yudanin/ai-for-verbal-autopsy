"""M2: gain decomposition against P3 (plan §3, M2; questions 1 and 3).

The difference between a pipeline and P3 is split exactly by cause:

* agreement: Σ_c (cases with cause c / N) × (sensitivity_c − P3's sensitivity_c), which is the
  mean over cases of ``[y = c] × (hit − P3's hit)``, so the terms add up to the whole difference;
* CSMF accuracy: each cause contributes the fall in its |predicted share − true share| divided by
  Murray's denominator, on the cases' own cause mix and, averaged over the 500 compositions, on
  the resampled mix H5 uses; again the terms add up exactly;
* net flips: cases P3 got wrong and the pipeline right ("rescued") minus the reverse ("lost").
  For a fusion, each flip is labelled by which input's top cause is the fusion's answer.

Every figure gets a 95% paired-bootstrap interval (:mod:`va.interpret.stats`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from va.interpret import split, stats
from va.interpret.data import Bundle
from va.interpret.scope import COMPARATOR, FUSION_INPUTS

METHOD = "M2"


def flip_labels(bundle: Bundle, pipeline: str, cases: np.ndarray) -> list[str]:
    """For each of ``cases`` (positions), which of the fusion's inputs gave its answer."""
    inputs = FUSION_INPUTS.get(pipeline, ())
    answer = bundle.top(pipeline)
    tops = {name: bundle.top(name) for name in inputs}
    labels = []
    for i in cases:
        agreeing = [name for name in inputs if tops[name][i] == answer[i]]
        labels.append("none" if not agreeing else agreeing[0] if len(agreeing) == 1 else "several")
    return labels


def decompose(bundle: Bundle, pipeline: str, *, n_bootstrap: int = stats.N_BOOTSTRAP) -> dict:
    """M2 for ``pipeline`` against P3 on ``bundle``'s cases."""
    causes = bundle.label_space.causes
    k = bundle.n_causes
    y = bundle.truth
    hit_a = bundle.hits(pipeline).astype(np.float64)
    hit_b = bundle.hits(COMPARATOR).astype(np.float64)
    agreement = split.agreement(bundle, pipeline, COMPARATOR, n_bootstrap=n_bootstrap)
    csmf_natural = split.csmf(bundle, pipeline, COMPARATOR, split.NATURAL, n_bootstrap=n_bootstrap)
    csmf_resampled = split.csmf(
        bundle, pipeline, COMPARATOR, split.RESAMPLED, n_bootstrap=n_bootstrap
    )

    rescued = np.flatnonzero((hit_a == 1) & (hit_b == 0))
    lost = np.flatnonzero((hit_a == 0) & (hit_b == 1))
    counts = np.bincount(y, minlength=k)
    rows = []
    for c in range(k):
        rows.append(
            {
                "cause": causes[c],
                "cases": int(counts[c]),
                "sensitivity": float(hit_a[y == c].mean()) if counts[c] else None,
                "sensitivity_p3": float(hit_b[y == c].mean()) if counts[c] else None,
                "agreement_term": agreement[c],
                "csmf_natural_term": csmf_natural[c],
                "csmf_resampled_term": csmf_resampled[c],
                "rescued": int(np.sum(y[rescued] == c)),
                "lost": int(np.sum(y[lost] == c)),
            }
        )
    rows.sort(key=lambda r: -r["agreement_term"]["estimate"])

    result: dict[str, Any] = {
        "pipeline": pipeline,
        "comparator": COMPARATOR,
        "cases": bundle.n,
        "agreement": {
            "pipeline": float(hit_a.mean()),
            "comparator": float(hit_b.mean()),
            "difference": agreement[k],
        },
        "csmf_accuracy_natural_difference": csmf_natural[k],
        "csmf_accuracy_resampled_difference": csmf_resampled[k],
        "flips": {
            "rescued": int(rescued.size),
            "lost": int(lost.size),
            "net": int(rescued.size - lost.size),
        },
        "by_cause": rows,
    }
    if pipeline in FUSION_INPUTS:
        labels = {
            "rescued": flip_labels(bundle, pipeline, rescued),
            "lost": flip_labels(bundle, pipeline, lost),
        }
        result["flips"]["answer_from"] = {
            kind: {name: labels[kind].count(name) for name in sorted(set(labels[kind]))}
            for kind in labels
        }
    records = {
        "rescued": [bundle.record_ids[i] for i in rescued],
        "lost": [bundle.record_ids[i] for i in lost],
    }
    return {"result": result, "records": records}


def summary(results: dict) -> list[str]:
    """A few lines for the terminal, for each pipeline M2 ran on."""
    if "pipeline" not in results:
        return [line for r in results.values() for line in summary(r)]
    result = results
    a = result["agreement"]["difference"]
    cr = result["csmf_accuracy_resampled_difference"]
    f = result["flips"]
    lines = [
        f"{result['pipeline']} - {result['comparator']}: agreement {100 * a['estimate']:+.1f} "
        f"points (95% {100 * a['low']:+.1f} to {100 * a['high']:+.1f}); resampled CSMF accuracy "
        f"{100 * cr['estimate']:+.2f} (95% {100 * cr['low']:+.2f} to {100 * cr['high']:+.2f})",
        f"  rescued {f['rescued']}, lost {f['lost']}, net {f['net']}"
        + (f"; answer from {f['answer_from']}" if "answer_from" in f else ""),
        "  largest agreement terms (points):",
    ]
    for row in result["by_cause"][:5]:
        t = row["agreement_term"]
        lines.append(
            f"    {row['cause']:<28} {100 * t['estimate']:+.2f} "
            f"({100 * t['low']:+.2f} to {100 * t['high']:+.2f}), {row['cases']} cases"
        )
    return lines
