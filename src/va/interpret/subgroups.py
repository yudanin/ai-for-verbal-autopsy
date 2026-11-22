"""Agreement by sex and age, and the main-result contrasts (docs/final-report-plan.md).

Not part of the interpretability plan: added on 2026-11-22, after the outer-fold and holdout
results were seen, for the final report's ethics section and its headline. Descriptive, and it
decides nothing. Reads stored predictions only; nothing is re-run.

**Sex and age** (the study's age bands). For each group and pipeline: agreement, ECE, and the share
the 0.4 abstention rule would refer. Between groups: the raw agreement gap, and the gap
standardised to one cause mix. Men and women, and the young and old, die of different causes, so a
raw gap mixes how well a pipeline serves a group with how hard the group's causes are. The
standardised gap averages the per-cause agreements with the same cause weights for every group,
over the causes with at least :data:`MIN_CASES` cases in each group compared, and says how many of
the cases that covers.

**Contrasts**: paired differences in agreement behind the headline: learned fusion against the
questionnaire classifier, against every narrative-only pipeline, and against one language model
reading both inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from va.ingest import Dataset
from va.interpret import stats
from va.interpret.data import Bundle
from va.interpret.scope import SCOPE, PinnedRun
from va.policy import ThresholdPolicy
from va.population import AGE_BANDS, age_band

METHOD = "SUBGROUPS"
MIN_CASES = 10

#: The plan's runs and the ones only this analysis reads, pinned the same way.
RUNS: dict[str, PinnedRun] = {
    **SCOPE,
    "P4.1": PinnedRun("P4.1", "7171b1501023585c"),
    "P5-gemma": PinnedRun("P5-gemma4-26b-a4b", "6565c45eb709bcd7"),
    "P5-claude": PinnedRun("P5-claude-opus-5-5", "6b7ebea953454aa2"),
    "P6.1.3": PinnedRun("P6.1.3", "6090b60b357e5aae"),
    "P6.2.2-claude": PinnedRun("P6.2.2-claude-opus-5-5", "aecf6e3ac74e3ec9"),
    "P6.3": PinnedRun("P6.3", "b1b34880eeda95e0"),
}

#: Pipelines compared by sex and age: the two baselines, the comparator, the H1 fusions, the
#: fine-tuned fusion and the best hosted fusion.
PIPELINES = ("P1", "P2", "P3", "P6.1.4", "P6.2.1", "P6.3", "P6.1.3")

#: (label, pipeline a, pipeline b): a minus b, agreement.
CONTRASTS = (
    ("learned fusion over the questionnaire classifier", "P6.1.4", "P3"),
    ("learned fusion over the narrative, embeddings", "P6.1.4", "P4.1"),
    ("learned fusion over the narrative, fine-tuned", "P6.1.4", "P4.2"),
    ("learned fusion over the narrative, prompted Gemma", "P6.1.4", "P5-gemma"),
    ("learned fusion over one Gemma prompted with both", "P6.1.4", "P6.2.1"),
    ("learned fusion over one Gemma fine-tuned on both", "P6.1.4", "P6.3"),
    ("one Gemma prompted with both, over the questionnaire classifier", "P6.2.1", "P3"),
    ("one Gemma fine-tuned on both, over the questionnaire classifier", "P6.3", "P3"),
    ("one Claude prompted with both, over the questionnaire classifier", "P6.2.2-claude", "P3"),
    ("learned fusion with Claude over one Claude prompted with both", "P6.1.3", "P6.2.2-claude"),
    ("learned fusion with Claude over the narrative, prompted Claude", "P6.1.3", "P5-claude"),
)

CUTOFF = ThresholdPolicy().cutoff


def attributes(bundle: Bundle, dataset: Dataset) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Group index per case, and the group names, for sex and age band."""
    records = {r.record_id: r for r in dataset.records}
    sexes = [str(records[r].sex).strip().lower() for r in bundle.record_ids]
    sex_names = ["female", "male"]
    bands = [age_band(records[r].age_years) for r in bundle.record_ids]
    labels = [b.label if hasattr(b, "label") else b for b in bands]
    band_names = [b.label for b in AGE_BANDS]
    return {
        "sex": (np.array([sex_names.index(s) for s in sexes]), sex_names),
        "age": (np.array([band_names.index(x) for x in labels]), band_names),
    }


def _gaps(attribute: str, names: list[str]) -> list[tuple[str, int, int]]:
    """Which groups are compared: women with men; each younger band with the oldest."""
    if attribute == "sex":
        return [("female minus male", names.index("female"), names.index("male"))]
    last = len(names) - 1
    return [(f"{names[g]} minus {names[last]}", g, last) for g in range(last)]


def _group_cause(member: np.ndarray, onehot: np.ndarray, values: np.ndarray, w: np.ndarray):
    return (member * (w * values)[:, None]).T @ onehot


def by_attribute(
    bundle: Bundle,
    attribute: str,
    index: np.ndarray,
    names: list[str],
    pipelines,
    n_bootstrap: int,
) -> dict[str, Any]:
    g = len(names)
    member = np.eye(g)[index]
    onehot = np.eye(bundle.n_causes)[bundle.truth]
    counts = member.T @ onehot
    covered = counts.min(axis=0) >= MIN_CASES
    shares = onehot.sum(axis=0) * covered
    shares = shares / shares.sum() if shares.sum() else shares
    out: dict[str, Any] = {
        "groups": {names[j]: int(member[:, j].sum()) for j in range(g)},
        "standardised_over": {
            "causes": int(covered.sum()),
            "share_of_cases": float(onehot[:, covered].sum() / bundle.n),
        },
        "pipelines": {},
    }
    ones = np.ones(bundle.n)
    pairs = _gaps(attribute, names)
    for pipeline in pipelines:
        hit = bundle.hits(pipeline).astype(np.float64)
        confidence = bundle.probs[pipeline].max(axis=1)
        referred = (confidence < CUTOFF).astype(np.float64)

        def statistic(weights: np.ndarray, hit=hit, referred=referred) -> np.ndarray:
            n_group = weights @ member
            agreement = (weights * hit) @ member / np.maximum(n_group, 1e-12)
            share_referred = (weights * referred) @ member / np.maximum(n_group, 1e-12)
            n_gc = _group_cause(member, onehot, ones, weights)
            hit_gc = _group_cause(member, onehot, hit, weights)
            sens = np.divide(hit_gc, n_gc, out=np.zeros_like(hit_gc), where=n_gc > 0)
            usable = (n_gc > 0) * shares
            standardised = (sens * usable).sum(axis=1) / np.maximum(usable.sum(axis=1), 1e-12)
            gaps = [x[a] - x[b] for _, a, b in pairs for x in (agreement, standardised)]
            return np.concatenate([agreement, share_referred, standardised, gaps])

        est = stats.statistic_intervals(statistic, bundle.n, n_bootstrap=n_bootstrap)
        out["pipelines"][pipeline] = {
            "agreement": {names[j]: est[j] for j in range(g)},
            "referred_by_0.4_rule": {names[j]: est[g + j] for j in range(g)},
            "agreement_standardised": {names[j]: est[2 * g + j] for j in range(g)},
            "ece": {
                names[j]: stats.ece(
                    bundle.probs[pipeline][index == j],
                    bundle.truth[index == j],
                    np.ones(int((index == j).sum())),
                )
                for j in range(g)
            },
            "gaps": {
                label: {"raw": est[3 * g + 2 * i], "standardised": est[3 * g + 2 * i + 1]}
                for i, (label, _, _) in enumerate(pairs)
            },
        }
    return out


def gain_by_group(
    bundle: Bundle, index: np.ndarray, names: list[str], a: str, b: str, n_bootstrap: int
) -> dict[str, Any]:
    """``a − b`` in agreement within each group."""
    member = np.eye(len(names))[index]
    diff = bundle.hits(a).astype(np.float64) - bundle.hits(b)

    def within(weights: np.ndarray) -> np.ndarray:
        return (weights * diff) @ member / np.maximum(weights @ member, 1e-12)

    est = stats.statistic_intervals(within, bundle.n, n_bootstrap=n_bootstrap)
    return {names[j]: est[j] for j in range(len(names))}


def analyse(bundle: Bundle, dataset: Dataset, *, n_bootstrap: int = stats.N_BOOTSTRAP) -> dict:
    groups = attributes(bundle, dataset)
    result: dict[str, Any] = {}
    for attribute, (index, names) in groups.items():
        block = by_attribute(bundle, attribute, index, names, PIPELINES, n_bootstrap)
        block["fusion_gain_over_p3"] = {
            a: gain_by_group(bundle, index, names, a, "P3", n_bootstrap)
            for a in ("P6.1.4", "P6.2.1")
        }
        result[attribute] = block
    result["contrasts"] = {}
    for label, a, b in CONTRASTS:
        d = bundle.hits(a).astype(np.float64) - bundle.hits(b)
        result["contrasts"][label] = {
            "a": a,
            "b": b,
            "agreement": {
                a: float(bundle.hits(a).mean()),
                b: float(bundle.hits(b).mean()),
            },
            "difference": stats.mean_intervals(d, n_bootstrap=n_bootstrap)[0],
        }
    return {"result": result}


def summary(result: dict) -> list[str]:
    def pts(i: dict) -> str:
        return f"{100 * i['estimate']:+.1f} ({100 * i['low']:+.1f} to {100 * i['high']:+.1f})"

    lines = []
    for attribute in ("sex", "age"):
        block = result[attribute]
        cover = block["standardised_over"]
        lines.append(
            f"{attribute}: {block['groups']}; standardised over {cover['causes']} causes "
            f"({100 * cover['share_of_cases']:.0f}% of cases)"
        )
        for pipeline, p in block["pipelines"].items():
            lines.append(
                f"  {pipeline:<8} "
                + "; ".join(
                    f"{label}: raw {pts(x['raw'])}, standardised {pts(x['standardised'])}"
                    for label, x in p["gaps"].items()
                )
            )
        for a, gain in block["fusion_gain_over_p3"].items():
            lines.append(f"  {a} - P3: " + "; ".join(f"{n} {pts(x)}" for n, x in gain.items()))
    for label, c in result["contrasts"].items():
        lines.append(f"{label} ({c['a']} - {c['b']}): {pts(c['difference'])}")
    return lines
