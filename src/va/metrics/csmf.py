"""Population-level metrics: the CSMF vector, CSMF accuracy, and its chance correction.

Two definitions of a predicted CSMF are defensible, and they give different numbers:

* **probability-aggregated** — the mean of the per-record probability vectors;
* **assignment-based** — the fraction of records whose top cause is each cause.

The harness pins the probability-aggregated form as canonical, because the output contract
guarantees every arm emits a full vector, so it is defined identically for every arm rather
than only for the ones that assign a single cause. That is what a cross-arm comparison needs.
The assignment-based form is available as a secondary view; a report may show both, but the
primary table uses one.

It is *close to* what openVA reports, not identical, and the difference matters when quoting
the anchor study's 88% and 83%. InSilicoVA's ``getCSMF()`` returns the posterior of a
population-level CSMF parameter estimated by the sampler, not the mean of the per-record
posteriors — the gap between those two is the point of the hierarchical model. InterVA-5's
``CSMF5()`` is closer to probability-aggregation but carries an Undetermined category that
ours does not, since abstention lives in the policy layer. Both paths should be checked
against ours on the same records once the M3 runner exists; until then, comparisons to the
anchor study carry this caveat.

**CSMF ignores abstention**, and that is the third rule in the harness alongside the two in
:mod:`va.metrics.agreement`. A CSMF is a population estimate built from the full probability
vectors, and an arm's belief about a record does not vanish because a threshold declined to
report a single cause for it. Note this differs from the anchor study, which carries an
Undetermined category in its CSMF and redistributes it by the InterVA rule; our label space
has no Undetermined entry, and abstention lives in the policy layer. The comparison to their
88%/83% carries that difference along with the one noted above.

On the 0.632 constant: it is *not* the CSMF accuracy of any particular prediction against
any particular truth. That number depends entirely on the true cause distribution — a
uniform prediction scores 1.00 against a perfectly uniform truth and about 0.03 against a
truth concentrated on one cause. 0.632 is an *expectation*, the mean CSMF accuracy of an
uninformative (uniform) prediction against a true CSMF drawn at random from the simplex, in
the limit of many causes. Simulation puts it at 0.6374 for 34 causes and 0.6351 for 64,
converging on 1 - 1/e from above. The chance correction uses the limit, because that is the
convention the VA literature reports against.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from va.contract import PredictionSet
from va.labels import LabelSpace

#: Expected CSMF accuracy of an uninformative prediction (Murray et al.; Flaxman et al.).
#: The chance constant the CCCSMF correction subtracts: an expectation over random true CSMFs,
#: not a floor for any one dataset. See the module docstring.
CHANCE_CSMF_ACCURACY = 0.632

#: How a predicted CSMF is derived from a prediction set.
PROBABILITY = "probability"
ASSIGNMENT = "assignment"


class MetricError(ValueError):
    """A metric was asked for something it cannot compute honestly."""


def csmf(predictions: PredictionSet, *, method: str = PROBABILITY) -> np.ndarray:
    """The predicted cause-specific mortality fraction vector.

    Args:
        predictions: one arm's output over the records being scored.
        method: ``"probability"`` (canonical) averages the probability vectors;
            ``"assignment"`` counts top-1 assignments.

    Returns:
        A vector over the label space, summing to 1.
    """
    return csmf_from_probs(predictions.probs, method=method)


def csmf_from_probs(probs: np.ndarray, *, method: str = PROBABILITY) -> np.ndarray:
    """The CSMF of a raw probability matrix. Used where rows are resampled."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] == 0:
        raise MetricError(f"probs must be a non-empty 2-D matrix, got shape {probs.shape}")
    if method == PROBABILITY:
        fractions = probs.mean(axis=0)
    elif method == ASSIGNMENT:
        counts = np.bincount(np.argmax(probs, axis=1), minlength=probs.shape[1])
        fractions = counts.astype(np.float64)
    else:
        raise MetricError(f"unknown CSMF method {method!r}; use {PROBABILITY!r} or {ASSIGNMENT!r}")
    total = fractions.sum()
    if total <= 0:
        raise MetricError("CSMF is all zero; the prediction set carries no mass")
    return fractions / total


def csmf_from_causes(causes: Sequence[str], label_space: LabelSpace) -> np.ndarray:
    """The CSMF of a list of assigned causes — used for the physician reference."""
    counts = np.zeros(len(label_space), dtype=np.float64)
    unknown = sorted({c for c in causes if c not in label_space.causes})
    if unknown:
        raise MetricError(
            f"{len(unknown)} cause(s) not in label space {label_space.id!r}: {unknown[:5]}"
        )
    for cause in causes:
        counts[label_space.index(cause)] += 1.0
    if counts.sum() == 0:
        raise MetricError("no causes given")
    return counts / counts.sum()


def csmf_accuracy(predicted: np.ndarray, truth: np.ndarray) -> float:
    """CSMF accuracy (Murray et al. 2011).

    ``1 - sum|predicted - truth| / (2 * (1 - min(truth)))``. Bounded above by 1; the
    denominator normalises by the worst achievable error given the true distribution.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if predicted.shape != truth.shape:
        raise MetricError(f"CSMF shapes differ: {predicted.shape} vs {truth.shape}")
    denominator = 2.0 * (1.0 - float(truth.min()))
    if denominator <= 0:
        raise MetricError("degenerate true CSMF: every cause has the same fraction of 1")
    return 1.0 - float(np.abs(predicted - truth).sum()) / denominator


def cccsmf(csmf_acc: float, *, chance: float = CHANCE_CSMF_ACCURACY) -> float:
    """Chance-corrected CSMF accuracy: ``(acc - chance) / (1 - chance)``.

    A perfect arm scores 1. An uninformative arm averages ~0 over random true CSMFs; against
    any one truth it can land well below 0 (about -0.57 when 60% of deaths share one cause).
    Negative values are real and should be reported, not clipped.
    """
    return (float(csmf_acc) - chance) / (1.0 - chance)


def truth_vector(
    record_ids: Sequence[str], truth: Mapping[str, str], label_space: LabelSpace
) -> np.ndarray:
    """The reference CSMF for exactly the records being scored, in label-space order."""
    missing = [r for r in record_ids if r not in truth]
    if missing:
        raise MetricError(
            f"{len(missing)} record(s) have no reference cause: {missing[:5]} — score against "
            "the labelled subset, do not silently drop records"
        )
    return csmf_from_causes([truth[r] for r in record_ids], label_space)
