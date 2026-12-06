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

**On stratified folds the natural-composition figure saturates, and that is why a resampled one
exists.** A classifier fitted by likelihood is calibrated to its training data: its mean predicted
vector converges on the training cause frequencies. Stratified folds give every test fold those
same frequencies as its true CSMF. So for any calibrated model the probability-aggregated CSMF
matches the truth whether or not a single record is right — measured on the PHMRC data
(2026-09-27), a prediction that ignores every record and emits the training frequencies scores
1.000, above P3's 0.989. Murray et al. (2011) met this by scoring CSMF accuracy on test sets
**resampled to random cause compositions**, drawn from an uninformative Dirichlet, and averaging
over 500 draws: a model that echoes the base rate then scores badly, and only a model that reads
records scores well. :func:`csmf_accuracy_resampled` is that procedure, done by reweighting
rather than resampling records — the expectation of Murray's draw, without its sampling noise —
and it is what H5 is decided on (docs/decisions.md, ``h5-resampled-composition``). The natural
figure is still reported, labelled for what it is.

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

import functools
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

#: Which true cause composition CSMF accuracy is scored against.
NATURAL = "natural"
RESAMPLED = "resampled"

#: Random cause compositions averaged over by :func:`csmf_accuracy_resampled`: Murray et al.
#: (2011) used 500. The seed fixes the compositions, so two arms scored on the same records are
#: scored against the same 500 truths and the comparison stays paired.
N_COMPOSITIONS = 500
COMPOSITION_SEED = 0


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


def cause_means(
    probs: np.ndarray, truth_index: np.ndarray, n_causes: int
) -> tuple[np.ndarray, np.ndarray]:
    """The mean predicted vector of the records that truly belong to each cause.

    Returns ``(means, present)``: ``means[c]`` is the mean probability vector over records whose
    true cause is ``c`` (zeros where no record has it), and ``present`` the causes with at least
    one record. Under any reweighting of records by true cause the predicted CSMF is a mixture of
    these rows, which is what makes composition resampling a matrix product rather than a loop.
    """
    probs = np.asarray(probs, dtype=np.float64)
    truth_index = np.asarray(truth_index, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[0] != truth_index.shape[0]:
        raise MetricError(f"probs {probs.shape} and truth {truth_index.shape} do not align")
    counts = np.bincount(truth_index, minlength=n_causes).astype(np.float64)
    sums = np.zeros((n_causes, probs.shape[1]), dtype=np.float64)
    np.add.at(sums, truth_index, probs)
    present = np.flatnonzero(counts)
    means = np.zeros_like(sums)
    means[present] = sums[present] / counts[present, None]
    return means, present


def compositions(
    present: np.ndarray, n_causes: int, *, n: int = N_COMPOSITIONS, seed: int = COMPOSITION_SEED
) -> np.ndarray:
    """``n`` true cause compositions drawn from a flat Dirichlet over the causes present.

    A cause no record has cannot be reweighted into existence, so the draw is over ``present``
    and those causes carry zero. Fixed by ``seed`` so every arm is scored against the same set.
    """
    if len(present) == 0:
        raise MetricError("no cause is present, so no composition can be drawn")
    rng = np.random.default_rng(seed)
    drawn = np.zeros((n, n_causes), dtype=np.float64)
    drawn[:, present] = rng.dirichlet(np.ones(len(present)), size=n)
    return drawn


def csmf_accuracy_resampled(
    probs: np.ndarray,
    truth_index: np.ndarray,
    n_causes: int,
    *,
    n_compositions: int = N_COMPOSITIONS,
    seed: int = COMPOSITION_SEED,
    method: str = PROBABILITY,
) -> float:
    """CSMF accuracy averaged over random true cause compositions (Murray et al. 2011).

    For each composition ``w`` the records are reweighted by true cause so that the true CSMF is
    exactly ``w``; the predicted CSMF is then ``w @ means`` for the probability form, and the
    accuracy is Murray's formula against ``w``. The mean over the draws is returned. A model that
    emits its training base rate for every record — which scores near 1 on a stratified fold's
    natural composition — scores poorly here, because its predicted CSMF does not move with ``w``.

    ``method`` selects the vectors the means are built from: the probability vectors, or one-hot
    top-1 assignments for the assignment form.
    """
    probs = np.asarray(probs, dtype=np.float64)
    if method == ASSIGNMENT:
        probs = np.eye(probs.shape[1])[np.argmax(probs, axis=1)]
    elif method != PROBABILITY:
        raise MetricError(f"unknown CSMF method {method!r}; use {PROBABILITY!r} or {ASSIGNMENT!r}")
    means, present = cause_means(probs, truth_index, n_causes)
    drawn = compositions(present, n_causes, n=n_compositions, seed=seed)
    predicted = drawn @ means
    predicted /= predicted.sum(axis=1, keepdims=True)
    # Murray's denominator per composition, as :func:`csmf_accuracy` takes it: the minimum runs
    # over the whole label space, so it is 0 whenever some cause has no record.
    worst = 2.0 * (1.0 - drawn.min(axis=1))
    if np.any(worst <= 0):
        raise MetricError("degenerate true CSMF: every cause has the same fraction of 1")
    return float(np.mean(1.0 - np.abs(predicted - drawn).sum(axis=1) / worst))


#: Draws behind :func:`chance_csmf_accuracy`: enough to fix the third decimal.
CHANCE_DRAWS = 200_000


@functools.cache
def chance_csmf_accuracy(n_causes: int, *, draws: int = CHANCE_DRAWS, seed: int = 0) -> float:
    """The expected CSMF accuracy of an uninformative (uniform) prediction over ``n_causes``,
    against true CSMFs drawn from the flat Dirichlet: the definition behind 0.632 (see the
    module docstring), for a cause list of any length. 0.6374 for 34 causes; higher for short
    lists, so a grouped level's CCCSMF is corrected against its own chance and does not look
    better merely for having fewer, larger groups (docs/decisions.md ``cause-groupings``)."""
    if n_causes < 2:
        raise MetricError("chance CSMF accuracy needs at least two causes")
    truth = np.random.default_rng(seed).dirichlet(np.ones(n_causes), size=draws)
    worst = 2.0 * (1.0 - truth.min(axis=1))
    return float(np.mean(1.0 - np.abs(1.0 / n_causes - truth).sum(axis=1) / worst))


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
