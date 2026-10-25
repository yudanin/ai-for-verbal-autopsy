"""The individual-level measures other verbal autopsy studies report, beside our agreement.

Added on 2026-10-25 (docs/decisions.md ``metrics-extended``) so our figures can be read against
Chu (2025), Chen et al. (2025, LA-VA) and Wen et al. (2026, CA-VA):

* **Top-k agreement** (Chen et al.'s Top-5 accuracy): the reference cause is among the record's
  k most probable causes. A reference cause at probability zero is never a hit: a prompted arm
  names up to five causes and gives the rest zero, and a tie among zeros is no answer. Ties
  above zero count at their expected value under a random tie-break, so a uniform vector (a
  failed answer) scores k/N, its chance level.
* **PCCC(k)** (Murray et al. 2011; Wen et al. use k = 1): ``(C_k - k/N) / (1 - k/N)``, where
  ``C_k`` is the top-k agreement and N the number of causes. PCCC(1) is the record-level
  agreement corrected for chance, unlike CCC, which averages per-cause rates.
* **Precision, recall and F1** per cause, combined weighted by the reference counts, as a
  macro (unweighted) mean, and micro (pooled) — Chu reports the weighted forms.
* **Cohen's kappa**: agreement corrected for the chance agreement of the two cause mixes.

All are computed on the top cause each record is assigned. An abstention (under the 0.4 cutoff)
is no cause: it can never match, so it lowers recall, kappa and every agreement figure, and it
is not counted as a prediction of any cause. With no abstention, micro F1 equals agreement.
Precision, recall and F1 are averaged over the causes present in the reference; a cause the
model names but no record has is a false positive inside the averages' denominators, not a row
of its own. The scikit-learn implementations are used, with ``zero_division=0``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from va.metrics.csmf import MetricError

#: The label an abstention is scored as: never a cause, so it never matches.
NO_ANSWER = "∅"


def top_k_agreement(probs: np.ndarray, truth_index: np.ndarray, k: int) -> float:
    """The share of records whose reference cause is among their k most probable causes with a
    probability above zero."""
    probs = np.asarray(probs, dtype=np.float64)
    truth_index = np.asarray(truth_index, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[0] != truth_index.shape[0] or probs.shape[0] == 0:
        raise MetricError("top-k agreement needs one probability row per reference cause")
    if not 1 <= k <= probs.shape[1]:
        raise MetricError(f"k must be between 1 and {probs.shape[1]}; got {k}")
    true_p = probs[np.arange(len(probs)), truth_index]
    # Causes strictly more probable than the true one, and causes tied with it (itself
    # included): with a random tie-break the true cause lands in the top k with probability
    # (k - greater) / tied, clipped to [0, 1].
    greater = (probs > true_p[:, None]).sum(axis=1)
    tied = (probs == true_p[:, None]).sum(axis=1)
    hit = np.clip((k - greater) / tied, 0.0, 1.0)
    return float(np.mean(np.where(true_p > 0, hit, 0.0)))


def pccc(agreement_k: float, n_causes: int, k: int = 1) -> float:
    """Partial chance-corrected concordance (Murray et al. 2011): top-k agreement above chance."""
    if not 1 <= k < n_causes:
        raise MetricError(f"PCCC needs 1 <= k < {n_causes}; got {k}")
    chance = k / n_causes
    return (agreement_k - chance) / (1.0 - chance)


@dataclass(frozen=True)
class Classification:
    """Per-cause precision, recall and F1 combined three ways, and Cohen's kappa."""

    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_micro: float
    recall_micro: float
    f1_micro: float
    kappa: float


def classification_scores(
    predicted: Sequence[str],
    reference: Sequence[str],
    abstain: Sequence[bool] | None = None,
) -> Classification:
    """Precision, recall, F1 and kappa on the assigned top causes; an abstention is no cause."""
    from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

    predicted, reference = list(predicted), list(reference)
    if len(predicted) != len(reference) or not predicted:
        raise MetricError(f"{len(predicted)} predictions for {len(reference)} reference causes")
    if abstain is not None:
        predicted = [NO_ANSWER if a else p for p, a in zip(predicted, abstain, strict=True)]
    labels = sorted(set(reference))
    out: dict[str, float] = {}
    for average in ("weighted", "macro", "micro"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            reference, predicted, labels=labels, average=average, zero_division=0
        )
        out[f"precision_{average}"] = float(precision)
        out[f"recall_{average}"] = float(recall)
        out[f"f1_{average}"] = float(f1)
    kappa = cohen_kappa_score(reference, predicted)
    return Classification(**out, kappa=float(0.0 if np.isnan(kappa) else kappa))
