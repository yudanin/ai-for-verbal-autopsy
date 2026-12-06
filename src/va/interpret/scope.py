"""The pipelines in scope (plan §2.2), pinned to the stored runs H1–H5 were decided on.

A pipeline is named here by a short role name and pinned to its stored model id and config hash,
so an analysis can never pick up a re-run silently: a run that is not in the store under exactly
this hash is an error, not a fallback.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PinnedRun:
    """One stored run: the model id it is stored under and its full config hash."""

    model_id: str
    config_hash: str


#: Role name -> stored run. The role names are the ones the plan and the outputs use.
SCOPE: dict[str, PinnedRun] = {
    "P3": PinnedRun("P3", "875545e6b916cc29"),
    "P6.1.4": PinnedRun("P6.1.4", "cb632187defd14cc"),
    "P6.2.1": PinnedRun("P6.2.1-gemma4-26b-a4b", "5d65c01db72367cf"),
    "P4.2": PinnedRun("P4.2", "30fe195d7fdfcecf"),
    "P6.1.0-trained": PinnedRun("P6.1.0-trained", "c1ab2cbcb70102ec"),
    "P1": PinnedRun("P1", "d640e3bed3ef8e46"),
    "P2": PinnedRun("P2", "b8a8efac9317d22e"),
    "P3.2-claude": PinnedRun("P3.2-claude-opus-5-5", "696c2c20066d8cf2"),
    "P3.2-gemma": PinnedRun("P3.2-gemma4-26b-a4b", "1d1e8bf02bbb9b65"),
    "P3.2-medgemma": PinnedRun("P3.2-medgemma-27b", "5911d61b85f09bbe"),
    "P3.2-ministral": PinnedRun("P3.2-ministral3-14b", "841bcfdbedda418e"),
}

#: P6.1.4's inputs, in the order its stored configuration lists them.
FUSION_INPUTS: dict[str, tuple[str, ...]] = {
    "P6.1.4": ("P3", "P4.2", "P6.2.1"),
    "P6.1.0-trained": ("P3",),
}

#: The comparator every difference is measured against.
COMPARATOR = "P3"
