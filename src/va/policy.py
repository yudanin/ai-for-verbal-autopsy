"""The single abstention/threshold policy. The 0.4 cutoff lives here, not in any engine.

Every arm is thresholded by the same code, on the same rule, so that "indeterminate" means
one thing across the study. The anchor study's 0.4 probability cutoff is a *parameter* of
this policy, not a setting inside InterVA-5 or InSilicoVA — which matters in practice,
because openVA will happily apply its own undetermined rule inside ``getCSMF()`` if asked.
Engines emit ``abstain=False`` throughout; this layer decides.

Abstention is a first-class endpoint, not a failure mode. Undetermined cases are
NCD-enriched (Chu 2025, ch. 5), so an arm that abstains heavily is not thereby cautious —
it may be systematically dropping the causes we most want to recover. That is why
:mod:`va.metrics.agreement` counts abstention as disagreement in the all-records number and
reports coverage beside it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from numbers import Real

import numpy as np

from va.contract import PredictionSet

#: The anchor study's cutoff (Nabukalu et al. 2026): below this, the death is undetermined.
ANCHOR_CUTOFF = 0.4

#: The recorded name of the policy at the anchor cutoff.
ANCHOR_POLICY_NAME = "anchor-0.4"

#: The recorded name of the policy that never abstains.
ANSWER_ALWAYS_NAME = "answer-always"


class PolicyError(ValueError):
    """A threshold policy was configured or applied in a way that would mislead."""


@dataclass(frozen=True)
class ThresholdPolicy:
    """Abstain when the assigned cause's probability falls below ``cutoff``.

    Attributes:
        cutoff: minimum top-cause probability required to answer. ``0.0`` never abstains.
        name: recorded in reports and provenance so a table can never be ambiguous about which
            rule ran. Always derived from the cutoff, never given: ``answer-always`` at 0,
            ``anchor-0.4`` at the anchor cutoff, and ``cutoff-<exact value>`` otherwise. So a
            name always says which cutoff ran, and two cutoffs never share a name — which is
            what lets ``stack_oof`` refuse parts thresholded under different rules.
    """

    cutoff: float = ANCHOR_CUTOFF
    name: str = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.cutoff, bool) or not isinstance(self.cutoff, Real):
            raise PolicyError(f"cutoff must be a number, got {self.cutoff!r}")
        if not 0.0 <= self.cutoff <= 1.0:
            raise PolicyError(f"cutoff must lie in [0, 1], got {self.cutoff}")
        if self.cutoff == 0.0:
            name = ANSWER_ALWAYS_NAME
        elif self.cutoff == ANCHOR_CUTOFF:
            name = ANCHOR_POLICY_NAME
        else:
            # repr, not a rounded format: 0.40000001 must not be reported as 0.4.
            name = f"cutoff-{float(self.cutoff)!r}"
        object.__setattr__(self, "name", name)

    def decide(self, predictions: PredictionSet) -> np.ndarray:
        """The abstention flags this policy would set. Does not modify the input."""
        return predictions.probs.max(axis=1) < self.cutoff

    def apply(self, predictions: PredictionSet) -> PredictionSet:
        """Return a copy of ``predictions`` carrying this policy's flags and its name.

        Refuses a set a policy has already been applied to. The check is on the recorded
        policy name, not on whether any flag is set: a policy that happened to abstain on
        nothing has still been applied, and re-thresholding it would put two rules in one
        table just as surely.
        """
        already = predictions.provenance.abstention_policy
        if already is not None:
            raise PolicyError(
                f"{predictions.provenance.model_id} already carries abstention policy "
                f"{already!r}. The policy layer decides once, or two different rules end up "
                "in one table. Re-threshold the engine's output instead."
            )
        if np.any(predictions.abstain):
            raise PolicyError(
                f"{predictions.provenance.model_id} arrived with abstention flags already set "
                "but no policy recorded. Engines must emit abstain=False."
            )
        thresholded = predictions.with_abstain(self.decide(predictions))
        return replace(
            thresholded,
            provenance=replace(thresholded.provenance, abstention_policy=self.name),
        )


#: Never abstain: the same arms scored with the threshold switched off, as in the anchor
#: study's S4 table. The hypotheses are decided on this run (HARNESS.md §6); the 0.4-cutoff
#: run is reported beside it, for the comparison with the anchor study.
ANSWER_ALWAYS = ThresholdPolicy(cutoff=0.0)
