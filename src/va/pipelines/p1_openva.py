"""P1: InterVA-5 through the openVA engine, mapped to the study's causes.

InterVA-5 carries its own knowledge base and does not train on our labels
(``trains=False``), so it cannot leak: one engine run covers every record, and each fold's
prediction is a slice of that run (HARNESS.md §2). The engine reads the holdout records'
answers, never their labels.

Three rules live here, not in the engine:

* **Mapping before any cutoff.** InterVA-5 returns its own 61 causes; the harness scores the
  study's 34. The probabilities of every engine cause that maps to the same study cause are
  added, and the abstention policy sees the mapped vector (HARNESS.md §4). The map is
  hash-pinned in ``label_spaces/interva5_to_rakai_study34.yaml`` and comes from the anchor
  study's S1 and S3 tables.
* **Causes outside the study population.** InterVA-5's list holds neonatal and stillbirth
  causes. The study population is adults 15+, so that probability cannot belong to a record
  here. Those columns are dropped and the rest renormalised, and the mass dropped is reported
  rather than hidden.
* **A record with nothing to go on.** A record the engine dropped, or whose row holds no
  probability after mapping, gets the run's own cause fractions — the prior, with nothing read
  from that death — and the count is reported (decision D1, 2026-09-16).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from va.contract import PredictionSet, Stage
from va.engines.openva import EngineOutput
from va.labels import LabelSpace
from va.paths import REPO_ROOT
from va.pipelines.base import STRUCTURED, Capabilities, Pipeline, PipelineError

#: Cause maps live in their own directory: they are not label spaces, and `va labels list`
#: reads every file in ``label_spaces/``.
CAUSE_MAP_DIR = REPO_ROOT / "cause_maps"

#: The map from InterVA-5's causes to the study's.
CAUSE_MAP_FILE = "interva5_to_rakai_study34.yaml"


@dataclass(frozen=True)
class CauseMap:
    """A hash-pinned map from one engine's causes to a label space's causes."""

    id: str
    version: str
    verified: bool
    to_label_space: str
    map: dict[str, str]
    out_of_study_population: tuple[str, ...]
    source: dict[str, Any]

    @property
    def hash(self) -> str:
        """Stable hash over the pairs and the out-of-population list."""
        payload = json.dumps(
            [sorted(self.map.items()), sorted(self.out_of_study_population)],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def load(cls, name: str = CAUSE_MAP_FILE, directory: Path = CAUSE_MAP_DIR) -> CauseMap:
        path = Path(directory) / name
        try:
            content = yaml.safe_load(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise PipelineError(f"cannot read the cause map {path}: {exc}") from exc
        if not isinstance(content, dict) or not isinstance(content.get("map"), dict):
            raise PipelineError(f"{path} is not a cause map")
        return cls(
            id=str(content.get("id", path.stem)),
            version=str(content.get("version", "unset")),
            verified=bool(content.get("verified", False)),
            to_label_space=str(content.get("to_label_space", {}).get("id", "")),
            map={str(k): str(v) for k, v in content["map"].items()},
            out_of_study_population=tuple(content.get("out_of_study_population", ())),
            source=dict(content.get("source", {})),
        )

    def check_against(self, label_space: LabelSpace) -> None:
        """Every target must be a cause of the label space this arm predicts over."""
        unknown = sorted({t for t in self.map.values() if t not in set(label_space.causes)})
        if unknown:
            raise PipelineError(
                f"{self.id} maps to causes that are not in {label_space.id}: {unknown}"
            )
        if self.to_label_space and self.to_label_space != label_space.id:
            raise PipelineError(
                f"{self.id} maps to {self.to_label_space!r}, not to {label_space.id!r}"
            )


@dataclass(frozen=True)
class MappingReport:
    """What mapping one engine run cost, as counts only."""

    records: int
    dropped_by_engine: int
    without_probability: int
    out_of_population_mass_mean: float
    out_of_population_mass_max: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "records": self.records,
            "dropped_by_engine": self.dropped_by_engine,
            "without_probability": self.without_probability,
            "out_of_population_mass_mean": self.out_of_population_mass_mean,
            "out_of_population_mass_max": self.out_of_population_mass_max,
        }


def map_probabilities(
    output: EngineOutput, cause_map: CauseMap, label_space: LabelSpace
) -> tuple[np.ndarray, MappingReport]:
    """Map an engine run's probabilities onto the label space, one row per returned record."""
    cause_map.check_against(label_space)
    out_of_population = set(cause_map.out_of_study_population)
    unknown = [c for c in output.causes if c not in cause_map.map and c not in out_of_population]
    if unknown:
        raise PipelineError(
            f"the engine returned causes the map does not cover: {sorted(unknown)[:5]}. "
            f"Update {CAUSE_MAP_FILE} rather than guessing a target."
        )
    index = {cause: i for i, cause in enumerate(label_space.causes)}
    mapped = np.zeros((len(output.record_ids), len(label_space)), dtype=np.float64)
    outside = np.zeros(len(output.record_ids), dtype=np.float64)
    for column, cause in enumerate(output.causes):
        if cause in out_of_population:
            outside += output.probs[:, column]
        else:
            mapped[:, index[cause_map.map[cause]]] += output.probs[:, column]
    totals = mapped.sum(axis=1)
    empty = totals <= 0
    mapped[~empty] /= totals[~empty, None]
    report = MappingReport(
        records=len(output.record_ids),
        dropped_by_engine=len(output.dropped),
        without_probability=int(empty.sum()),
        out_of_population_mass_mean=float(outside.mean()) if len(outside) else 0.0,
        out_of_population_mass_max=float(outside.max()) if len(outside) else 0.0,
    )
    return mapped, report


class InterVA5Pipeline(Pipeline):
    """P1. One engine run, mapped to the study's causes; every fold is a slice of it."""

    id = "P1"
    version = "0.1.0"
    capabilities = Capabilities(
        trains=False,
        is_conventional=True,
        consumes=frozenset({STRUCTURED}),
        notes="InterVA-5 through openVA. Built-in knowledge base, no fitting on our labels.",
    )

    def __init__(
        self,
        label_space: LabelSpace,
        *,
        rows: dict[str, np.ndarray],
        fallback: np.ndarray,
        report: MappingReport,
        config_hash: str = "unset",
    ) -> None:
        super().__init__(label_space, config_hash=config_hash)
        self._rows = rows
        self._fallback = fallback
        self.report = report

    @classmethod
    def from_engine(
        cls, output: EngineOutput, cause_map: CauseMap, label_space: LabelSpace
    ) -> InterVA5Pipeline:
        """Build the arm from one finished engine run."""
        mapped, report = map_probabilities(output, cause_map, label_space)
        present = mapped.sum(axis=1) > 0
        # A row with no probability is not kept: that record falls back like a dropped one.
        rows = {record: mapped[i] for i, record in enumerate(output.record_ids) if present[i]}
        # Decision D1: a record with no probability of its own gets the run's cause fractions.
        fallback = (
            mapped[present].mean(axis=0)
            if present.any()
            else np.full(len(label_space), 1.0 / len(label_space))
        )
        fallback = fallback / fallback.sum()
        return cls(
            label_space,
            rows=rows,
            fallback=fallback,
            report=report,
            config_hash=config_hash_for(output, cause_map, cls.version),
        )

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        self._require_fitted()
        ids = tuple(data.record_ids)
        probs = (
            np.stack([self._rows.get(record, self._fallback) for record in ids])
            if ids
            else (np.zeros((0, len(self.label_space))))
        )
        return PredictionSet(
            record_ids=ids, probs=probs, provenance=self.provenance(stage, fold_id)
        )

    def records_without_a_row(self, record_ids: tuple[str, ...]) -> tuple[str, ...]:
        """Which of these records have no row of their own: dropped by the engine, or left with
        no probability after mapping. Each gets the run's cause fractions; the count is logged."""
        return tuple(record for record in record_ids if record not in self._rows)


def config_hash_for(output: EngineOutput, cause_map: CauseMap, version: str) -> str:
    """One hash over the engine's configuration, the cause map and this arm's version."""
    payload = json.dumps(
        {
            "arm": "P1",
            "version": version,
            "engine_config": output.meta.get("config_hash"),
            "engine_scripts": output.meta.get("scripts_sha256"),
            "cause_map": cause_map.hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
