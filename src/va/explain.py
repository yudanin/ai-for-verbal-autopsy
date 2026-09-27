"""What a fitted arm leaned on, measured on records it did not train on.

Two numbers, both computed on an outer fold's test records, because in-sample importance
flatters flexible models:

* **Grouped permutation importance.** Shuffle one question's columns together and see how far
  agreement falls. It is the one measure the four classifier families share — coefficients,
  impurity importance and gain are three different quantities, and the chosen family changes
  from fold to fold. Questions are permuted as blocks: a question's indicators must move
  together, or the shuffle invents states that cannot occur (yes and no at once) and splits one
  question's credit three ways.

* **McFadden's pseudo-R².** "Explained variance" has no exact form for a categorical outcome.
  The standard analogue compares the model's log-likelihood with a null model's; our null is
  the training cause frequencies, the same prior an arm falls back on for a record it cannot
  read. 0 means the model explains no more than that prior; 1 is unreachable in practice.
  It needs only probabilities, so it is available whichever family a fold chose.

  **Both sides are smoothed, and that is load-bearing.** A conventional arm can give a record's
  true cause a probability of exactly 0, and a training fold can miss a cause entirely, which
  makes the null's probability 0 as well. Taking a logarithm of either needs a floor, and the
  floor then decides the answer: at 1e-12 a single impossible record costs -27.6 of
  log-likelihood, so the score would rank arms by how many zeros they emit rather than by how
  well they fit. Instead the model's vector and the null's are mixed with the uniform
  distribution by the same weight, so a model that matches the prior still scores 0, and the
  count of records that needed it is reported beside the figure.

The arm offers a view of its features; the runner permutes and scores, because only the runner
holds the labels. Nothing here hands an arm the reference cause of a record, nor a scoring
function it could probe for one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Permutations per group. Five is enough to see the spread without doubling the run.
REPEATS = 5

#: Weight of the uniform distribution mixed into both the model and the null before the
#: logarithm. Small enough to leave an honest fit almost unchanged, large enough that one
#: impossible record cannot decide the score: at this weight a zero-probability record costs
#: about log(34/0.001) ≈ -10.4 rather than -27.6.
SMOOTHING = 1e-3


@dataclass(frozen=True)
class FeatureView:
    """What an arm shows the runner so the runner can permute it.

    The arm hands over its feature matrix, the groups that must move together, and a way to
    turn a matrix back into probabilities. It is given no labels and no scoring function, so
    an explanation can never become a channel for the reference cause.

    Attributes:
        values: the fold's feature matrix, one row per record in the set being scored.
        groups: group name to column indices, usually one group per question.
        predict: full-width matrix to probabilities over the label space.
        extras: anything the arm wants recorded beside the importances, such as the chosen
            family's coefficients.
    """

    values: np.ndarray
    groups: Mapping[str, Sequence[int]]
    predict: Callable[[np.ndarray], np.ndarray]
    extras: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GroupImportance:
    """One group's drop in the score, over the repeats."""

    group: str
    drops: tuple[float, ...]

    @property
    def mean(self) -> float:
        return float(np.mean(self.drops))

    @property
    def spread(self) -> float:
        """Standard deviation over the repeats, 0.0 for a single repeat."""
        return float(np.std(self.drops)) if len(self.drops) > 1 else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"group": self.group, "mean": self.mean, "spread": self.spread}


def permutation_importance(
    values: np.ndarray,
    groups: Mapping[str, Sequence[int]],
    predict: Callable[[np.ndarray], np.ndarray],
    score: Callable[[np.ndarray], float],
    *,
    repeats: int = REPEATS,
    seed: int = 0,
) -> tuple[float, tuple[GroupImportance, ...]]:
    """Baseline score, and each group's drop when its columns are shuffled together.

    ``predict`` turns a feature matrix into probabilities; ``score`` turns probabilities into
    the number that matters, usually agreement. A positive drop means the model used the group.
    """
    baseline = score(predict(values))
    rng = np.random.default_rng(seed)
    order = np.arange(len(values))
    importances = []
    for group, columns in groups.items():
        columns = list(columns)
        drops = []
        for _ in range(repeats):
            shuffled = values.copy()
            rng.shuffle(order)
            # The whole block moves as one row-permutation, so no impossible state is invented.
            shuffled[:, columns] = values[np.ix_(order, columns)]
            drops.append(baseline - score(predict(shuffled)))
        importances.append(GroupImportance(group, tuple(float(d) for d in drops)))
    return float(baseline), tuple(importances)


def top_groups(
    importances: Sequence[GroupImportance], limit: int = 20
) -> tuple[GroupImportance, ...]:
    """The groups with the largest mean drop, largest first."""
    return tuple(sorted(importances, key=lambda item: -item.mean)[:limit])


@dataclass(frozen=True)
class PseudoR2:
    """McFadden's pseudo-R², with what the smoothing had to do to produce it."""

    value: float
    smoothing: float
    records: int
    #: Records whose true cause the model gave a probability of exactly 0.
    records_without_probability: int
    #: Records whose true cause is absent from the training fold, so the null gave it 0.
    records_missing_from_prior: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "pseudo_r2": self.value,
            "pseudo_r2_smoothing": self.smoothing,
            "records_without_probability": self.records_without_probability,
            "records_missing_from_prior": self.records_missing_from_prior,
        }


def smooth(probabilities: np.ndarray, weight: float = SMOOTHING) -> np.ndarray:
    """Mix a probability vector with the uniform distribution over the same causes."""
    values = np.asarray(probabilities, dtype=np.float64)
    return (1.0 - weight) * values + weight / values.shape[-1]


def mcfadden_r2(
    probabilities: np.ndarray,
    truth_index: Sequence[int],
    prior: Sequence[float],
    *,
    smoothing: float = SMOOTHING,
) -> PseudoR2:
    """McFadden's pseudo-R² against a null model that predicts ``prior`` for every record.

    ``prior`` is the training cause frequencies. A model no better than the prior scores 0; a
    model worse than the prior scores below 0, which is worth seeing rather than hiding.

    Model and null are smoothed by the same weight, so neither a hard zero from the arm nor a
    cause missing from the training fold can decide the answer. The counts of both are returned,
    because a fit that needed the smoothing often is telling you something.
    """
    truth_index = np.asarray(truth_index, dtype=int)
    if len(truth_index) == 0:
        raise ValueError("pseudo-R² needs at least one record")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    rows = np.arange(len(truth_index))
    chosen = probabilities[rows, truth_index]
    prior_of_truth = prior[truth_index]
    model = float(np.log(smooth(probabilities, smoothing)[rows, truth_index]).sum())
    null = float(np.log(smooth(prior, smoothing)[truth_index]).sum())
    value = 0.0 if null == 0.0 else 1.0 - model / null
    return PseudoR2(
        value=value,
        smoothing=smoothing,
        records=len(truth_index),
        records_without_probability=int((chosen <= 0).sum()),
        records_missing_from_prior=int((prior_of_truth <= 0).sum()),
    )
