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

from dataclasses import dataclass, replace

import numpy as np

from va.contract import PredictionSet

#: The anchor study's cutoff (Nabukalu et al. 2026): below this, the death is undetermined.
ANCHOR_CUTOFF = 0.4

#: The recorded name of the policy at the anchor cutoff. Reserved for that cutoff.
ANCHOR_POLICY_NAME = "anchor-0.4"


class PolicyError(ValueError):
    """A threshold policy was configured or applied in a way that would mislead."""


@dataclass(frozen=True)
class ThresholdPolicy:
    """Abstain when the assigned cause's probability falls below ``cutoff``.

    Attributes:
        cutoff: minimum top-cause probability required to answer. ``0.0`` never abstains.
        name: recorded in reports and provenance so a table can never be ambiguous about which
            rule ran. Derived from the cutoff when not given — ``anchor-0.4`` at the anchor
            cutoff, ``cutoff-<value>`` otherwise — so two different cutoffs never share a
            name. The anchor name is refused for any other cutoff.
    """

    cutoff: float = ANCHOR_CUTOFF
    name: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.cutoff <= 1.0:
            raise PolicyError(f"cutoff must lie in [0, 1], got {self.cutoff}")
        if self.name is None:
            derived = (
                ANCHOR_POLICY_NAME if self.cutoff == ANCHOR_CUTOFF else f"cutoff-{self.cutoff:g}"
            )
            object.__setattr__(self, "name", derived)
        elif self.name == ANCHOR_POLICY_NAME and self.cutoff != ANCHOR_CUTOFF:
            raise PolicyError(
                f"the name {ANCHOR_POLICY_NAME!r} is reserved for the anchor cutoff "
                f"{ANCHOR_CUTOFF}; a policy at {self.cutoff} would be reported as the anchor rule"
            )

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


#: Never abstain. This is the no-cutoff sensitivity analysis, mirroring the anchor study's
#: S4 table: the same arms scored with the threshold switched off, reported beside the
#: cutoff results rather than instead of them.
ANSWER_ALWAYS = ThresholdPolicy(cutoff=0.0, name="answer-always")
