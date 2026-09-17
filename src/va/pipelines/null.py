"""Null pipelines — the arms that must lose.

Two of them, both emitting valid contract output and neither looking at the input:

* :class:`NullUniform` — flat probability over every cause.
* :class:`NullRandom` — a seeded random point on the simplex per record.

They exist to make the harness falsifiable. A metric layer that reports a flattering number
for these is broken, and the acceptance test says so in numbers: averaged over many simulated
true CSMFs, an uninformative arm must sit at ~0 chance-corrected CSMF accuracy and ~1/C
individual agreement.

Note what that acceptance test is *not*. Raw CSMF accuracy of an uninformative arm is not
0.632 on any particular dataset — it is 1.00 against a uniform truth and ~0.03 against a truth
concentrated on one cause. 0.632 is the expectation over random true CSMFs in the limit of
many causes. See :mod:`va.metrics.csmf`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from va.contract import PredictionSet, Stage
from va.labels import LabelSpace
from va.pipelines.base import STRUCTURED, Capabilities, Pipeline


def _record_ids(data: Any) -> tuple[str, ...]:
    """Accept anything that names records: a sequence of ids, or an object with ``record_ids``."""
    if hasattr(data, "record_ids"):
        return tuple(str(r) for r in data.record_ids)
    if isinstance(data, Sequence) and not isinstance(data, str | bytes):
        return tuple(str(r) for r in data)
    raise TypeError(
        f"cannot read record ids from {type(data).__name__}; pass a sequence of ids or an "
        "object with a .record_ids attribute"
    )


class NullUniform(Pipeline):
    """Uniform probability over the label space. Deterministic, input-independent."""

    id = "P0_null_uniform"
    version = "1.0.0"
    capabilities = Capabilities(
        trains=False,
        is_conventional=False,
        consumes=frozenset({STRUCTURED}),
        notes="Floor arm. Emits 1/n_causes for every record.",
    )

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        self._require_fitted()
        ids = _record_ids(data)
        n_causes = len(self.label_space)
        probs = np.full((len(ids), n_causes), 1.0 / n_causes, dtype=np.float64)
        return PredictionSet(
            record_ids=ids,
            probs=probs,
            provenance=self.provenance(stage, fold_id),
        )


class NullRandom(Pipeline):
    """A seeded random point on the simplex per record.

    Seeded from ``(seed, record_id)`` rather than from a single stream, so a record gets
    the same vector whichever fold or batch it arrives in — the same reproducibility
    property the real arms have to satisfy.
    """

    id = "P0_null_random"
    version = "1.0.0"
    capabilities = Capabilities(
        trains=False,
        is_conventional=False,
        consumes=frozenset({STRUCTURED}),
        notes="Floor arm. Dirichlet(1) draw per record, seeded per record id.",
    )

    def __init__(
        self, label_space: LabelSpace, *, seed: int = 0, config_hash: str = "unset"
    ) -> None:
        super().__init__(label_space, config_hash=config_hash)
        self.seed = seed

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        self._require_fitted()
        ids = _record_ids(data)
        n_causes = len(self.label_space)
        probs = np.empty((len(ids), n_causes), dtype=np.float64)
        for i, record_id in enumerate(ids):
            rng = np.random.default_rng(_record_seed(self.seed, record_id))
            draw = rng.dirichlet(np.ones(n_causes))
            probs[i] = draw / draw.sum()  # renormalise; dirichlet can land a ulp off
        return PredictionSet(
            record_ids=ids,
            probs=probs,
            provenance=self.provenance(stage, fold_id),
        )


def _record_seed(seed: int, record_id: str) -> int:
    """Stable per-record seed. Hash-randomisation-proof, unlike hash()."""
    import hashlib

    digest = hashlib.sha256(f"{seed}:{record_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")
