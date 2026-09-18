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

#: Probabilities are clipped before the logarithm, so one confident miss cannot dominate.
FLOOR = 1e-12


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


def mcfadden_r2(
    probabilities: np.ndarray, truth_index: Sequence[int], prior: Sequence[float]
) -> float:
    """McFadden's pseudo-R² against a null model that predicts ``prior`` for every record.

    ``prior`` is the training cause frequencies. A model no better than the prior scores 0; a
    model worse than the prior scores below 0, which is worth seeing rather than hiding.
    """
    truth_index = np.asarray(truth_index, dtype=int)
    if len(truth_index) == 0:
        raise ValueError("pseudo-R² needs at least one record")
    prior = np.asarray(prior, dtype=np.float64)
    chosen = probabilities[np.arange(len(truth_index)), truth_index]
    model = float(np.log(np.clip(chosen, FLOOR, 1)).sum())
    null = float(np.log(np.clip(prior[truth_index], FLOOR, 1)).sum())
    if null == 0.0:
        return 0.0
    return 1.0 - model / null
