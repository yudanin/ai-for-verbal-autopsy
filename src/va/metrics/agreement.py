"""Individual-level metrics. Agreement, never accuracy.

The reference standard is physician coding, which is itself roughly 45% chance-corrected
concordant with clinical gold standards (Lozano et al. 2011). An arm that disagrees with it
is not thereby wrong, so nothing in this module is named ``accuracy``.

**Abstention counts as disagreement in the primary number.** Excluding abstained records
would let an arm win by abstaining on everything hard, and undetermined cases are
NCD-enriched (Chu 2025, ch. 5), so dropping them biases evaluation toward easy causes.
Coverage and the conditional agreement among answered records are reported alongside, so
nothing is hidden — but the headline number is over all records.

**Per-cause rates carry their denominator.** With 35 causes and at most 876 labels, some
causes hold three or four records. A sensitivity of 0.33 on n=3 is noise printed as a
number, so rates below :data:`MIN_CAUSE_SUPPORT` are withheld and the count is shown
instead.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from va.contract import PredictionSet
from va.labels import LabelSpace
from va.metrics.csmf import MetricError

#: Below this many reference records, a per-cause rate is withheld rather than reported.
MIN_CAUSE_SUPPORT = 10


@dataclass(frozen=True)
class Agreement:
    """Individual-level agreement with the reference standard.

    Attributes:
        agreement: over all records, abstention counted as disagreement. The primary number.
        conditional_agreement: over answered records only. ``None`` if everything abstained.
        coverage: fraction of records the arm answered.
        n: records scored.
        n_answered: records not abstained.
        n_agreed: records where the top cause matched the reference.
    """

    agreement: float
    conditional_agreement: float | None
    coverage: float
    n: int
    n_answered: int
    n_agreed: int


@dataclass(frozen=True)
class CauseRate:
    """A per-cause rate and the denominator it rests on."""

    cause: str
    value: float | None
    support: int

    @property
    def reportable(self) -> bool:
        return self.value is not None


def individual_agreement(
    predicted: Sequence[str],
    reference: Sequence[str],
    abstain: Sequence[bool] | None = None,
) -> Agreement:
    """Agreement between assigned and reference causes, with abstention as disagreement."""
    predicted = list(predicted)
    reference = list(reference)
    if len(predicted) != len(reference):
        raise MetricError(f"{len(predicted)} predictions for {len(reference)} reference causes")
    if not predicted:
        raise MetricError("nothing to score")
    answered = (
        np.ones(len(predicted), dtype=bool)
        if abstain is None
        else ~np.asarray(abstain, dtype=bool)
    )
    if answered.shape != (len(predicted),):
        raise MetricError(f"abstain has shape {answered.shape}, expected ({len(predicted)},)")

    matched = np.array([p == r for p, r in zip(predicted, reference, strict=True)])
    agreed = matched & answered
    n = len(predicted)
    n_answered = int(answered.sum())
    return Agreement(
        agreement=float(agreed.sum()) / n,
        conditional_agreement=(float(agreed.sum()) / n_answered) if n_answered else None,
        coverage=n_answered / n,
        n=n,
        n_answered=n_answered,
        n_agreed=int(agreed.sum()),
    )


def per_cause_sensitivity(
    predicted: Sequence[str],
    reference: Sequence[str],
    label_space: LabelSpace,
    *,
    min_support: int = MIN_CAUSE_SUPPORT,
) -> list[CauseRate]:
    """Sensitivity per cause: of the records the reference assigns to *c*, how many matched.

    Causes with fewer than ``min_support`` reference records get ``value=None``. The
    denominator is always returned, so a reader can see why.
    """
    predicted = list(predicted)
    reference = list(reference)
    if len(predicted) != len(reference):
        raise MetricError(f"{len(predicted)} predictions for {len(reference)} reference causes")
    rates: list[CauseRate] = []
    for cause in label_space.causes:
        idx = [i for i, r in enumerate(reference) if r == cause]
        support = len(idx)
        if support < min_support:
            rates.append(CauseRate(cause=cause, value=None, support=support))
            continue
        hits = sum(1 for i in idx if predicted[i] == cause)
        rates.append(CauseRate(cause=cause, value=hits / support, support=support))
    return rates


def chance_corrected_concordance(
    predicted: Sequence[str],
    reference: Sequence[str],
    label_space: LabelSpace,
    *,
    min_support: int = MIN_CAUSE_SUPPORT,
) -> float:
    """Overall chance-corrected concordance (CCC), averaged over reportable causes.

    Per cause: ``(sensitivity - 1/C) / (1 - 1/C)``. This is the metric Lozano et al. and
    James et al. report, which is why our reference-standard framing has a number attached.
    Causes below ``min_support`` are excluded from the average rather than contributing a
    noisy term; the number of causes averaged over should travel with the value.
    """
    n_causes = len(label_space)
    if n_causes < 2:
        raise MetricError("CCC needs at least two causes")
    chance = 1.0 / n_causes
    rates = [r for r in per_cause_sensitivity(predicted, reference, label_space,
                                              min_support=min_support) if r.reportable]
    if not rates:
        raise MetricError(
            f"no cause reaches {min_support} reference records; CCC would be noise. "
            "Group rare causes or lower min_support deliberately."
        )
    corrected = [(r.value - chance) / (1.0 - chance) for r in rates]
    return float(np.mean(corrected))


@dataclass(frozen=True)
class Discordance:
    """How two arms disagree with each other, which is what paired power depends on.

    ``p10`` is the fraction where A is right and B is wrong; ``p01`` the reverse. Their sum
    is the discordance rate — the only unknown in the H1 power calculation in HARNESS.md §6.
    """

    p10: float
    p01: float
    n: int

    @property
    def rate(self) -> float:
        return self.p10 + self.p01

    @property
    def difference(self) -> float:
        return self.p10 - self.p01


def discordance(
    predicted_a: Sequence[str],
    predicted_b: Sequence[str],
    reference: Sequence[str],
) -> Discordance:
    """Discordance between two arms against the same reference.

    Run this as soon as two arms exist. It replaces the assumed 25-45% range in the H1
    power table with a measured number.
    """
    a = np.array([p == r for p, r in zip(predicted_a, reference, strict=True)])
    b = np.array([p == r for p, r in zip(predicted_b, reference, strict=True)])
    n = len(a)
    if n == 0:
        raise MetricError("nothing to score")
    return Discordance(
        p10=float((a & ~b).sum()) / n,
        p01=float((~a & b).sum()) / n,
        n=n,
    )


def assigned_causes(
    predictions: PredictionSet, label_space: LabelSpace, truth: Mapping[str, str] | None = None
) -> tuple[list[str], list[str] | None]:
    """Top causes for a prediction set, and the aligned reference causes if truth is given."""
    predicted = predictions.top_cause(label_space)
    if truth is None:
        return predicted, None
    missing = [r for r in predictions.record_ids if r not in truth]
    if missing:
        raise MetricError(
            f"{len(missing)} record(s) have no reference cause: {missing[:5]} — score against "
            "the labelled subset, do not silently drop records"
        )
    return predicted, [truth[r] for r in predictions.record_ids]
