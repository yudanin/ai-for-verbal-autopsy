"""P1: InterVA-5 through the openVA engine, mapped to the study's causes.

InterVA-5 carries its own knowledge base and does not train on our labels, so the engine reads
the holdout records' answers and never their labels. Everything else — the cause map, the
mapping rules and the fallback for a record with no row of its own — lives in
:mod:`va.pipelines.openva_base`, which P2 shares.

``va run p1`` converts the data file's answers to WHO 2016 indicators, runs the engine once over
every record, and stores the run. The anchor study does not publish its HIV and malaria levels,
so each run records the levels it used (docs/openva-engine.md).
"""

from __future__ import annotations

from va.pipelines.base import STRUCTURED, Capabilities
from va.pipelines.openva_base import OpenVAArm


class InterVA5Pipeline(OpenVAArm):
    """P1. One InterVA-5 run over every record, mapped to the study's causes."""

    id = "P1"
    version = "0.1.0"
    capabilities = Capabilities(
        trains=False,
        is_conventional=True,
        consumes=frozenset({STRUCTURED}),
        notes="InterVA-5 through openVA. Built-in knowledge base, no fitting on our labels.",
    )
