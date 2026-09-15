"""Individual-level metrics. Agreement, never accuracy.

The reference standard is physician coding, which is itself roughly 45% chance-corrected
concordant with clinical gold standards (Lozano et al. 2011). An arm that disagrees with it
is not thereby wrong, so nothing in this module is named ``accuracy``.

**Abstention counts as disagreement in the all-records number.** Excluding abstained records
would let an arm win by abstaining on everything hard, and undetermined cases are
NCD-enriched (Chu 2025, ch. 5), so dropping them biases evaluation toward easy causes.
Coverage and the conditional agreement among answered records are reported alongside, so
nothing is hidden — but the headline number is over all records. The hypotheses are decided
on the no-cutoff run, where nothing abstains (HARNESS.md §6), so this rule shapes the reported
0.4-cutoff numbers.

**Per-cause rates carry their denominator.** With the 35-cause study list and at most 876
labels, some causes hold three or four records. A sensitivity of 0.33 on n=3 is noise
printed as a number, so a rate on fewer than :data:`MIN_CAUSE_SUPPORT` answered records is
withheld, and both denominators — reference records and answered records — are shown.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from va.contract import PredictionSet
from va.labels import LabelSpace
from va.metrics.csmf import MetricError

#: Below this many answered records, a per-cause rate is withheld rather than reported.
MIN_CAUSE_SUPPORT = 10


@dataclass(frozen=True)
class Agreement:
    """Individual-level agreement with the reference standard.

    Attributes:
        agreement: over all records, abstention counted as disagreement. The headline number
            of each run.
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
    """A per-cause rate, conditional on answering, with the denominators it rests on.

    Attributes:
        cause: the cause this row is about.
        value: sensitivity among answered records, or ``None`` when ``answered`` falls below
            the support floor.
        support: reference records for this cause, before abstention.
        answered: of those, the ones the arm did not abstain on. The rate's denominator.
    """

    cause: str
    value: float | None
    support: int
    answered: int

    @property
    def reportable(self) -> bool:
        return self.value is not None

    @property
    def coverage(self) -> float | None:
        """Share of this cause's records the arm answered. ``None`` when it has none."""
        return None if self.support == 0 else self.answered / self.support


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
    answered = _answered_mask(abstain, len(predicted))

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
    abstain: Sequence[bool] | None = None,
    min_support: int = MIN_CAUSE_SUPPORT,
) -> list[CauseRate]:
    """Sensitivity per cause, conditional on answering.

    Of the records the reference assigns to *c* **and the arm answered**, how many did the
    arm also assign to *c*. Abstained records leave numerator and denominator both; the
    ``support`` and ``answered`` counts on each row make the size of that exclusion visible.

    Causes with fewer than ``min_support`` answered records get ``value=None``. The
    denominators are always returned, so a reader can see why.
    """
    predicted = list(predicted)
    reference = list(reference)
    if len(predicted) != len(reference):
        raise MetricError(f"{len(predicted)} predictions for {len(reference)} reference causes")
    answered = _answered_mask(abstain, len(predicted))

    rates: list[CauseRate] = []
    for cause in label_space.causes:
        idx = [i for i, r in enumerate(reference) if r == cause]
        answered_idx = [i for i in idx if answered[i]]
        if len(answered_idx) < min_support:
            rates.append(
                CauseRate(cause=cause, value=None, support=len(idx), answered=len(answered_idx))
            )
            continue
        hits = sum(1 for i in answered_idx if predicted[i] == cause)
        rates.append(
            CauseRate(
                cause=cause,
                value=hits / len(answered_idx),
                support=len(idx),
                answered=len(answered_idx),
            )
        )
    return rates


def chance_corrected_concordance(
    predicted: Sequence[str],
    reference: Sequence[str],
    label_space: LabelSpace,
    *,
    abstain: Sequence[bool] | None = None,
    min_support: int = MIN_CAUSE_SUPPORT,
) -> float:
    """Overall chance-corrected concordance (CCC), averaged over reportable causes.

    Per cause: ``(sensitivity - 1/C) / (1 - 1/C)``, on the conditional-on-answering
    sensitivities from :func:`per_cause_sensitivity`. This is the metric Lozano et al. and
    James et al. report, which is why our reference-standard framing has a number attached.
    Causes below ``min_support`` answered records are excluded from the average rather than
    contributing a noisy term. The number of causes averaged over travels with the value as
    :attr:`va.metrics.ArmReport.ccc_n_causes`.
    """
    n_causes = len(label_space)
    if n_causes < 2:
        raise MetricError("CCC needs at least two causes")
    chance = 1.0 / n_causes
    rates = [
        r
        for r in per_cause_sensitivity(
            predicted, reference, label_space, abstain=abstain, min_support=min_support
        )
        if r.reportable
    ]
    if not rates:
        raise MetricError(
            f"no cause reaches {min_support} answered records; CCC would be noise. "
            "Group rare causes, lower min_support deliberately, or check the abstention rate."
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
    *,
    abstain_a: Sequence[bool] | None = None,
    abstain_b: Sequence[bool] | None = None,
) -> Discordance:
    """Discordance between two arms against the same reference.

    Uses the all-records rule — an abstained record is a disagreement — so the rate describes
    the arms as they are scored. For the H1 power calculation, pass the no-cutoff run
    (``ANSWER_ALWAYS``): H1 is decided on it (HARNESS.md §6), and no record abstains there.

    Run it as soon as two arms exist. It replaces the assumed 25-45% range in the H1 power
    table with a measured number.
    """
    a = np.array([p == r for p, r in zip(predicted_a, reference, strict=True)])
    b = np.array([p == r for p, r in zip(predicted_b, reference, strict=True)])
    n = len(a)
    if n == 0:
        raise MetricError("nothing to score")
    a = a & _answered_mask(abstain_a, n)
    b = b & _answered_mask(abstain_b, n)
    return Discordance(
        p10=float((a & ~b).sum()) / n,
        p01=float((~a & b).sum()) / n,
        n=n,
    )


def _answered_mask(abstain: Sequence[bool] | None, n: int) -> np.ndarray:
    """Records the arm answered. All True when no abstention decision has been made."""
    if abstain is None:
        return np.ones(n, dtype=bool)
    answered = ~np.asarray(abstain, dtype=bool)
    if answered.shape != (n,):
        raise MetricError(f"abstain has shape {answered.shape}, expected ({n},)")
    return answered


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
