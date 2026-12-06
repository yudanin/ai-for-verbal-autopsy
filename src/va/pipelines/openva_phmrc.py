"""P1 and P2 on the PHMRC questionnaire: openVA's PHMRC mode, fitted per fold.

On PHMRC input openVA does not use InterVA-5's built-in knowledge base. ``codeVA`` requires
training records and, for ``model = "InterVA"``, calls ``interVA_train``: it learns the
symptom-to-cause probabilities from the records it is given. That is the toolkit's own supported
path for this data, and every PHMRC-native method (Tariff, InSilicoVA, NBC) trains for the same
reason — so on PHMRC these arms are **conventional but trained**
(docs/decisions.md, ``phmrc-conventional-arms-train``).

What follows from that:

* ``Capabilities.trains`` is True, so the runner treats them like any other trained arm: a fit per
  outer fold, inner fits for the out-of-fold matrix, and one fit for the holdout — 31 engine runs
  for a 5x5 scheme. ``interVA_train`` itself takes a fraction of a second, so the cost is the
  container and the conversion: 1.6 minutes for all 31 on the 5,650-record PHMRC file. A sampler
  is slower.
* An engine run happens inside :meth:`predict`, not :meth:`fit`, because openVA converts the
  training and test records **together**: the thresholds that turn durations into symptoms come
  from the training set (``convert.type``). A fit therefore holds its records until it is asked to
  predict, and the adapter refuses a run whose two frames share a record.
* The engine answers with the training data's own cause names, which are the label space's, so no
  cause map is involved.
* A record the engine returns nothing for gets the fit's training cause frequencies, as every
  trained arm here does (``no-narrative-prior``), rather than the whole run's fractions.

The questionnaire is read with the gold-standard columns and the ``word_*`` narrative stems
removed, so no fit and no prediction can see a label or the narrative it was taken from.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from va.contract import PredictionSet, Stage
from va.engines.openva import (
    DEFAULT_IMAGE,
    EngineConfig,
    EngineError,
    Runner,
    reusable_run,
    run_engine,
    scripts_sha256,
)
from va.labels import LabelSpace
from va.pipelines.base import STRUCTURED, Capabilities, FitContext, Pipeline, PipelineError

#: The id column the engine needs, and the cause column both frames carry.
ID_COLUMN = "ID"
CAUSE_COLUMN = "Cause"
#: What stands in the cause column of the records being scored. Not a cause of the label space, so
#: a label cannot reach the engine for a record it is about to answer for.
WITHHELD = "(withheld)"

#: Columns that are not questionnaire answers and are never written into a frame the engine reads:
#: the gold-standard cause in its three cause lists, and the narrative's word stems.
LABEL_PREFIXES = ("gs_", "va34", "va46", "va55")
NARRATIVE_PREFIX = "word_"


@dataclass(frozen=True)
class Questionnaire:
    """The PHMRC questionnaire's own answers, keyed by record id, with the labels left out."""

    name: str
    sha256: str
    columns: tuple[str, ...]
    answers: Mapping[str, tuple[str, ...]]
    #: How many columns were left out, by kind, so a run can report what the engine never saw.
    left_out: Mapping[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.answers)

    def missing(self, record_ids: Sequence[str]) -> tuple[str, ...]:
        return tuple(record for record in record_ids if record not in self.answers)

    def as_dict(self) -> dict[str, Any]:
        return {
            "file": self.name,
            "sha256": self.sha256,
            "records": len(self.answers),
            "columns": len(self.columns),
            "columns_left_out": dict(self.left_out),
        }


def read_questionnaire(
    path: str | Path, *, id_column: str = "newid", encoding: str = "utf-8"
) -> Questionnaire:
    """Read a PHMRC questionnaire file, dropping every column that is not an answer.

    The gold-standard columns and the ``word_*`` stems are removed here, once, so that nothing
    downstream has to remember to do it. ``id_column`` may sit anywhere in the file; the engine
    needs it first, and this is where it moves.
    """
    from va.synth.provenance import sha256_file

    source = Path(path)
    with source.open(encoding=encoding, errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        if id_column not in header:
            raise PipelineError(f"{source.name} has no {id_column!r} column")
        left_out: Counter[str] = Counter()
        keep: list[int] = []
        for i, name in enumerate(header):
            if name == id_column:
                continue
            if name.startswith(LABEL_PREFIXES):
                left_out["gold standard"] += 1
            elif name.startswith(NARRATIVE_PREFIX):
                left_out["narrative word stems"] += 1
            else:
                keep.append(i)
        id_at = header.index(id_column)
        answers: dict[str, tuple[str, ...]] = {}
        for line, row in enumerate(reader, start=2):
            if not row:
                continue
            record = row[id_at].strip()
            if not record:
                raise PipelineError(f"{source.name} line {line}: a record has no id")
            if record in answers:
                raise PipelineError(f"{source.name}: record id {record!r} appears twice")
            answers[record] = tuple(row[i] if i < len(row) else "" for i in keep)
    if not answers:
        raise PipelineError(f"{source.name} holds no records")
    return Questionnaire(
        name=source.name,
        sha256=sha256_file(source),
        columns=tuple(header[i] for i in keep),
        answers=answers,
        left_out=dict(left_out),
    )


@dataclass
class FoldRun:
    """What one fit-and-predict cost and reported, for the run's log."""

    fold_id: str
    stage: str
    training_records: int
    training_causes: int
    scored_records: int
    records_without_a_row: int
    seconds: float
    converged: bool | None
    work_dir: str
    #: For a sampler that may extend its chain: how many times it doubled, and the length it ended
    #: up running. None for a model that draws nothing.
    chain_extensions: int | None = None
    nsim_effective: int | None = None
    #: Causes accepted as imprecise by name for this fit: their half-width alone failed, and the
    #: caller allowed them (``--allow-imprecise``). Empty when the fit converged outright.
    imprecise_causes: tuple[str, ...] = ()
    #: True when the fit was not run again but read back from an earlier run of exactly this
    #: configuration on exactly these records (``--reuse``).
    reused: bool = False

    def as_dict(self) -> dict[str, Any]:
        out = {
            "fold_id": self.fold_id,
            "stage": self.stage,
            "training_records": self.training_records,
            "training_causes": self.training_causes,
            "scored_records": self.scored_records,
            "records_without_a_row": self.records_without_a_row,
            "seconds": self.seconds,
            "converged": self.converged,
        }
        if self.chain_extensions is not None:
            out["chain_extensions"] = self.chain_extensions
            out["nsim_effective"] = self.nsim_effective
        if self.imprecise_causes:
            out["imprecise_causes"] = list(self.imprecise_causes)
        if self.reused:
            out["reused"] = True
        return out


class PhmrcOpenVAArm(Pipeline):
    """One openVA model, trained on a fold's records and predicting that fold's test records.

    Subclasses set ``id``, ``version`` and ``capabilities``. What separates P1 from P2 is the
    engine configuration the caller passes, not the behaviour here.
    """

    def __init__(
        self,
        label_space: LabelSpace,
        *,
        questionnaire: Questionnaire,
        config: EngineConfig,
        work_root: str | Path,
        image: str = DEFAULT_IMAGE,
        runner: Runner | None = None,
        require_convergence: bool = True,
        allow_imprecise: Sequence[str] = (),
        overwrite: bool = False,
        reuse: bool = False,
    ) -> None:
        if not config.trains:
            raise PipelineError(
                f"{self.id} on PHMRC data needs a PHMRC engine configuration; "
                "EngineConfig.for_phmrc() makes one"
            )
        self._questionnaire = questionnaire
        self._config = config
        self._work_root = Path(work_root)
        self._image = image
        self._runner = runner
        self._require_convergence = require_convergence
        self._allow_imprecise = tuple(sorted(set(allow_imprecise)))
        self._overwrite = overwrite
        self._reuse = reuse
        self._train_ids: tuple[str, ...] = ()
        self._train_labels: tuple[str, ...] = ()
        self._prior = np.full(len(label_space), 1.0 / len(label_space))
        self.fold_runs: list[FoldRun] = []
        #: False as soon as any fold's sampler fails to converge; None when nothing samples.
        self.converged: bool | None = None
        super().__init__(label_space, config_hash=self._hash())

    # -- identity ----------------------------------------------------------------

    def _hash(self) -> str:
        payload = json.dumps(
            {
                "arm": self.id,
                "version": self.version,
                "engine_config": self._config.hash(scripts_sha256()),
                "questionnaire": self._questionnaire.sha256,
                "label_space": self.label_space.hash if hasattr(self, "label_space") else None,
                # Only when a cause is named, so every run stored without an allowance keeps
                # the hash it was stored under.
                **(
                    {"allow_imprecise": list(self._allow_imprecise)}
                    if self._allow_imprecise
                    else {}
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def config(self) -> dict[str, Any]:
        """What the card and the stored run record about this arm."""
        return {
            "pipeline": self.id,
            "version": self.version,
            "engine": self._config.as_dict(),
            "engine_config_hash": self._config.hash(scripts_sha256()),
            "questionnaire": self._questionnaire.as_dict(),
            "trains": True,
            # Causes accepted as imprecise by name (--allow-imprecise): part of the identity of a
            # run, because a run accepted under an allowance is not the same run as one without.
            "allow_imprecise": list(self._allow_imprecise),
            "no_row": "training-cause-frequencies",
            "cause_map": "none: the engine answers in the label space's own causes",
        }

    # -- lifecycle ---------------------------------------------------------------

    def _fit(self, data: Any, labels: Sequence[str], context: FitContext) -> None:
        ids = tuple(data.record_ids)
        if len(ids) != len(labels):
            raise PipelineError(f"{self.id} was given {len(ids)} records and {len(labels)} labels")
        unknown = sorted(set(labels) - set(self.label_space.causes))
        if unknown:
            raise PipelineError(f"{self.id} was given label(s) outside its label space: {unknown}")
        absent = self._questionnaire.missing(ids)
        if absent:
            raise PipelineError(
                f"{self.id}: the questionnaire has no answers for {len(absent)} of the "
                f"{len(ids)} training records, the first being {absent[0]}"
            )
        self._train_ids = ids
        self._train_labels = tuple(labels)
        self._fold_id = context.fold_id
        counts = Counter(labels)
        prior = np.array([counts.get(c, 0) for c in self.label_space.causes], dtype=np.float64)
        self._prior = prior / prior.sum() if prior.sum() else self._prior

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        self._require_fitted()
        ids = tuple(data.record_ids)
        if not ids:
            return PredictionSet(
                record_ids=(),
                probs=np.zeros((0, len(self.label_space))),
                provenance=self.provenance(stage, fold_id),
            )
        absent = self._questionnaire.missing(ids)
        if absent:
            raise PipelineError(
                f"{self.id}: the questionnaire has no answers for {len(absent)} of the "
                f"{len(ids)} records to score, the first being {absent[0]}"
            )
        rows, run = self._run_fold(ids, stage, fold_id)
        probs = np.stack([rows.get(record, self._prior) for record in ids])
        self.fold_runs.append(run)
        return PredictionSet(
            record_ids=ids, probs=probs, provenance=self.provenance(stage, fold_id)
        )

    # -- one engine run ----------------------------------------------------------

    def _run_fold(
        self, ids: Sequence[str], stage: Stage, fold_id: str | None
    ) -> tuple[dict[str, np.ndarray], FoldRun]:
        name = (fold_id or self._fold_id or "fit").replace("/", "-")
        work = self._work_root / f"{name}-{stage.value}"
        work.parent.mkdir(parents=True, exist_ok=True)
        inputs = work.parent / f"{work.name}-input"
        inputs.mkdir(parents=True, exist_ok=True)
        train_file = self._write_frame(inputs / "train.csv", self._train_ids, self._train_labels)
        test_file = self._write_frame(inputs / "test.csv", ids, None)
        kwargs: dict[str, Any] = {
            "image": self._image,
            "overwrite": self._overwrite,
            "reuse": self._reuse,
            "require_convergence": self._require_convergence,
            "allow_imprecise": self._allow_imprecise,
            "train": train_file,
            "cause_column": CAUSE_COLUMN,
        }
        if self._runner is not None:
            kwargs["runner"] = self._runner
        reused = self._reuse and (
            reusable_run(work, self._config, test_file, train_file) is not None
        )
        output = run_engine(test_file, self._config, work, **kwargs)
        rows = self._align(output)
        # A fit accepted as imprecise by name counts as converged for the run: every cause the
        # model can pin down passed, and the named ones are declared in the fold record.
        settled = output.converged is True or bool(output.accepted_imprecise)
        if output.converged is False and not settled:
            self.converged = False
        elif settled and self.converged is None:
            self.converged = True
        convergence = (output.meta.get("r_session") or {}).get("convergence") or {}
        return rows, FoldRun(
            fold_id=fold_id or self._fold_id or "fit",
            stage=stage.value,
            training_records=len(self._train_ids),
            training_causes=len(set(self._train_labels)),
            scored_records=len(ids),
            records_without_a_row=len(ids) - len(rows),
            seconds=float(output.meta.get("r_session", {}).get("seconds") or 0.0),
            converged=output.converged,
            work_dir=str(work),
            chain_extensions=convergence.get("chain_extensions"),
            nsim_effective=convergence.get("nsim_effective"),
            imprecise_causes=output.accepted_imprecise,
            reused=reused,
        )

    def _write_frame(self, path: Path, ids: Sequence[str], labels: Sequence[str] | None) -> Path:
        """Write one frame for the engine: ID first, then the cause, then the answers.

        Both frames carry the cause column, because ``phmrc_adult_convert`` stops unless the two
        have identical column names, and it takes the first column as the record id unless that
        column is ``site``. The test frame's causes are :data:`WITHHELD`, never a real cause: the
        converter reads the column but only the training rows' causes are used, and nothing that
        crosses into the container may carry a label for a record about to be scored.
        """
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow([ID_COLUMN, CAUSE_COLUMN, *self._questionnaire.columns])
            for i, record in enumerate(ids):
                cause = labels[i] if labels is not None else WITHHELD
                writer.writerow([record, cause, *self._questionnaire.answers[record]])
        return path

    def _align(self, output: Any) -> dict[str, np.ndarray]:
        """The engine's rows in the label space's order, refusing a cause it does not hold."""
        unknown = sorted(set(output.causes) - set(self.label_space.causes))
        if unknown:
            raise EngineError(
                f"{self.id}: the engine answered with cause(s) the label space does not hold: "
                f"{unknown[:5]}. In PHMRC mode the causes come from the training records, so this "
                "means the labels and the label space disagree."
            )
        column = {cause: i for i, cause in enumerate(self.label_space.causes)}
        rows: dict[str, np.ndarray] = {}
        for i, record in enumerate(output.record_ids):
            row = np.zeros(len(self.label_space))
            for j, cause in enumerate(output.causes):
                row[column[cause]] = output.probs[i, j]
            total = row.sum()
            if total > 0:
                rows[record] = row / total
        return rows


class InterVA5PhmrcPipeline(PhmrcOpenVAArm):
    """P1 on PHMRC: InterVA's algorithm, trained on the fold, through openVA's PHMRC mode."""

    id = "P1"
    version = "0.2.0"
    capabilities = Capabilities(
        trains=True,
        is_conventional=True,
        consumes=frozenset({STRUCTURED}),
        notes=(
            "InterVA through openVA's PHMRC mode. Conventional, but trained: PHMRC input makes "
            "codeVA call interVA_train rather than the built-in knowledge base. One engine run "
            "per fit, no configuration selected."
        ),
    )


class InSilicoVAPhmrcPipeline(PhmrcOpenVAArm):
    """P2 on PHMRC: InSilicoVA, trained on the fold, through openVA's PHMRC mode."""

    id = "P2"
    version = "0.2.0"
    capabilities = Capabilities(
        trains=True,
        is_conventional=True,
        consumes=frozenset({STRUCTURED}),
        notes=(
            "InSilicoVA through openVA's PHMRC mode. Conventional, but trained. Its sampler's "
            "convergence is checked per fold, and a fold that fails fails the run."
        ),
    )
