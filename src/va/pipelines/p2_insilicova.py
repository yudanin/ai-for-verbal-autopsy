"""P2: InSilicoVA through the openVA engine, mapped to the study's causes.

P2 is P1's twin over a different model, so the cause map and the mapping rules come from
:mod:`va.pipelines.openva_base`. Two things are its own:

* **The sampler.** InSilicoVA draws from a Bayesian model, so a run carries a seed, a chain
  length, a burn-in and a thinning interval, and two runs agree only when the seed and the
  settings agree. The seed reaches the Java sampler through ``codeVA(seed = ...)``; the engine
  test proves it.
* **Convergence.** A run whose draws have not converged is not a result. The engine checks each
  cause whose mean CSMF is above ``conv_csmf`` with the Heidelberger-Welch diagnostic, and
  ``va run p2`` refuses to store a run that fails unless it is told otherwise. A longer chain is
  a new configuration, not a repair of the old one (decision 4, 2026-09-16).

InSilicoVA estimates the cause fractions of the group jointly, which is the second reason the
engine runs once over every record rather than once per fold: a record scored inside several
fold-sized populations would get several different vectors.
"""

from __future__ import annotations

from va.pipelines.base import STRUCTURED, Capabilities
from va.pipelines.openva_base import OpenVAArm


class InSilicoVAPipeline(OpenVAArm):
    """P2. One InSilicoVA run over every record, mapped to the study's causes."""

    id = "P2"
    version = "0.1.0"
    capabilities = Capabilities(
        trains=False,
        is_conventional=True,
        consumes=frozenset({STRUCTURED}),
        notes="InSilicoVA through openVA. Bayesian sampler, seeded; no fitting on our labels.",
    )
