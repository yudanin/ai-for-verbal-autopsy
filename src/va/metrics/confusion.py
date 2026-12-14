"""Confusion matrices: how many deaths of each true cause were assigned each cause.

Rows are the reference (true) causes and columns the assigned causes, both in the order given.
The assigned cause is the top cause (:meth:`va.contract.PredictionSet.top_cause`), so the matrix
belongs to the "answer always" policy: every death has an assigned cause, and the diagonal divided
by the number of deaths is the agreement the reports show for that policy.

The run viewer (:mod:`va.report`, ``src/va/site_page.html``) shows one matrix per set (pooled outer
folds, holdout) and cause level (the label space's causes and each grouping in
:mod:`va.cause_groups`). A matrix holds counts only, never a record id.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from va.contract import PredictionSet
from va.labels import LabelSpace


def confusion_counts(
    predictions: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
    order: Sequence[str],
) -> list[list[int]]:
    """Counts of deaths by true cause (rows) and assigned cause (columns), in ``order``.

    ``order`` must hold every cause of ``label_space`` once. Every record in ``predictions`` must
    have a reference cause in ``order``; a missing one is an error, not a skipped death, so the
    matrix always counts the same deaths as the agreement.
    """
    if sorted(order) != sorted(label_space.causes):
        raise ValueError(f"the order must hold each cause of {label_space.id} exactly once")
    index = {cause: i for i, cause in enumerate(order)}
    counts = [[0] * len(order) for _ in order]
    for record, assigned in zip(
        predictions.record_ids, predictions.top_cause(label_space), strict=True
    ):
        cause = truth.get(record)
        if cause not in index:
            raise ValueError(f"record {record} has no reference cause in {label_space.id}")
        counts[index[cause]][index[assigned]] += 1
    return counts
