"""The single abstention/threshold policy. The 0.4 cutoff lives here, not in any engine.

Every arm is thresholded by the same code, on the same rule, so that "indeterminate" means
one thing across the study. The anchor study's 0.4 probability cutoff is a *parameter* of
this policy, not a setting inside InterVA-5 or InSilicoVA — which matters in practice,
because openVA will happily apply its own undetermined rule inside ``getCSMF()`` if asked.
Engines emit ``abstain=False`` throughout; this layer decides.

Abstention is a first-class endpoint, not a failure mode. Undetermined cases are
NCD-enriched (Chu 2025, ch. 5), so an arm that abstains heavily is not thereby cautious —
it may be systematically dropping the causes we most want to recover. That is why
:mod:`va.metrics.agreement` counts abstention as disagreement in the primary number and
reports coverage beside it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from va.contract import PredictionSet

#: The anchor study's cutoff (Nabukalu et al. 2026): below this, the death is undetermined.
ANCHOR_CUTOFF = 0.4


class PolicyError(ValueError):
    """A threshold policy was configured or applied in a way that would mislead."""


@dataclass(frozen=True)
class ThresholdPolicy:
    """Abstain when the assigned cause's probability falls below ``cutoff``.

    Attributes:
        cutoff: minimum top-cause probability required to answer. ``0.0`` never abstains.
        name: recorded in reports so a table can never be ambiguous about which rule ran.
    """

    cutoff: float = ANCHOR_CUTOFF
    name: str = "anchor-0.4"

    def __post_init__(self) -> None:
        if not 0.0 <= self.cutoff <= 1.0:
            raise PolicyError(f"cutoff must lie in [0, 1], got {self.cutoff}")

    def decide(self, predictions: PredictionSet) -> np.ndarray:
        """The abstention flags this policy would set. Does not modify the input."""
        return predictions.probs.max(axis=1) < self.cutoff

    def apply(self, predictions: PredictionSet) -> PredictionSet:
        """Return a copy of ``predictions`` carrying this policy's abstention flags."""
        if np.any(predictions.abstain):
            raise PolicyError(
                f"{predictions.provenance.model_id} arrived with abstention flags already set. "
                "Engines must emit abstain=False; the policy layer is the only place that "
                "decides, or two different rules end up in one table."
            )
        return predictions.with_abstain(self.decide(predictions))


#: Never abstain — for arms and analyses that report over every record.
ANSWER_ALWAYS = ThresholdPolicy(cutoff=0.0, name="answer-always")
