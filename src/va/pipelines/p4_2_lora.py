"""P4.2 and P6.3: Gemma 4 fine-tuned with LoRA, with a classification layer over the cause list
(docs/pipelines.md §5; docs/decisions.md ``finetune-gemma4-lora16``,
``finetune-classification-head``, ``p6-3-arm``, ``p6-3-no-oof``).

**The two arms differ only in what they read.** P4.2 reads the narrative. P6.3 reads what
P6.2.1 writes under rule V3: the demographics, every coded question with its answer, and the
narrative. Both train on a GPU pod through :mod:`va.finetune`; the 34 probabilities come from a
classification layer on the last token's hidden state, in one forward pass.

**The search** (§5, capped in advance): LoRA rank 8 or 16 × learning rate, four candidates, on
one selection split — the fit's first selection fold. Each candidate trains on that fold's fit
records and stops early on the validation loss of its score records; the candidate with the
highest agreement there wins (a tie keeps the earlier one), and its best epoch count is reused
by every later fit of this arm in this fold. The holdout model searches the same way on its first
selection fold (outer fold 0's split, HARNESS.md §2).

**The final fit is trained when the runner asks for predictions.** The pod keeps no model
between jobs, so the fit of the chosen candidate on all the fit's records is one job with the
records to predict: the outer fold's test records, or the holdout. :meth:`predict` therefore
takes the time a fit takes, and the runner's "fitted in" line covers the search only.

**The out-of-fold set (P4.2 only).** The chosen candidate, with the fixed epoch count, is fit on
each selection fold's fit records and predicts its score records — inner fold 0 included, refit,
so no out-of-fold prediction comes from a fit that stopped early on its own rows. These jobs are
started as soon as the search ends, so they run beside the final fit. P6.3 makes no out-of-fold
set (``makes_oof=False``): nothing is trained on its outputs.

**A record with nothing to read** — P4.2's records without a narrative — is predicted by its
fit's training cause frequencies, as in P4.1 (``no-narrative-prior``); in the out-of-fold set, by
those of the selection fold that scored it. Such records take no part in any job. Every P6.3
record has a questionnaire, so P6.3 has none.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from va.contract import PredictionSet, Stage
from va.cv import HOLDOUT_MODEL_FIT
from va.finetune import (
    MODEL,
    REVISION,
    SEARCH_GRID,
    Candidate,
    FitRunner,
    Job,
    TextSet,
    TrainSettings,
    build_spec,
    result_summary,
)
from va.labels import LabelSpace
from va.pipelines.base import (
    NARRATIVE,
    PROGRESS,
    SELECTION_FOLDS,
    STRUCTURED,
    Capabilities,
    FitContext,
    Pipeline,
    PipelineError,
)
from va.verbalize import FULL, Verbaliser

#: What the classification layer is, in words, for run records and reports.
HEAD = (
    "a linear classification layer over the cause list on the last token's hidden state, "
    "trained with the adapters; one forward pass gives every cause's probability"
)

#: What a record with nothing to read is predicted.
NO_TEXT_RULE = "training-cause-frequencies"


class LoraClassifier(Pipeline):
    """The shared base: search, final fit, out-of-fold set, records with nothing to read."""

    template = ""
    inputs = ""
    #: What a record with nothing to read is predicted.
    no_text = NO_TEXT_RULE

    def __init__(
        self,
        label_space: LabelSpace,
        *,
        runner: FitRunner,
        texts: TextSet,
        settings: TrainSettings,
        candidates: Sequence[Candidate] = SEARCH_GRID,
        trainer: str = "unsloth",
        model: str = MODEL,
        revision: str = REVISION,
    ) -> None:
        if texts.template.split("+")[0] != self.template:
            raise PipelineError(
                f"{self.id} reads texts under template {self.template!r}, not {texts.template!r}"
            )
        if not candidates:
            raise PipelineError(f"{self.id} needs at least one candidate")
        self.runner = runner
        self.texts = texts
        self.settings = settings
        self.candidates = tuple(candidates)
        self.trainer = trainer
        self.model = model
        self.revision = revision
        runner.register(texts)
        super().__init__(label_space, config_hash=self._config_hash())
        self.fold_id: str | None = None
        self.chosen: Candidate | None = None
        self.epochs: int | None = None
        self.prior: np.ndarray | None = None
        self.search: list[dict[str, Any]] = []
        self.final: dict[str, Any] | None = None
        self.oof_fits: list[dict[str, Any]] = []
        self.seconds: dict[str, float] = {}
        self._train: dict[str, str] = {}
        self._fit_ids: tuple[str, ...] = ()
        self._oof_jobs: list[Job] = []
        self._oof_parts: list[tuple[tuple[str, ...], dict[str, str]]] = []
        self._progress: Callable[[str], None] | None = None

    # -- identity ----------------------------------------------------------------

    def config(self) -> dict[str, Any]:
        return {
            "pipeline": self.id,
            "version": self.version,
            "model": self.model,
            "revision": self.revision,
            "trainer": self.trainer,
            "framework": "Unsloth, 16-bit LoRA on the language layers (attention and MLP)",
            "head": HEAD,
            "template": self.texts.template,
            "inputs": self.inputs,
            "settings": self.settings.as_dict(),
            "candidates": [c.as_dict() for c in self.candidates],
            "selection": (
                "On the fit's first selection fold: each candidate stops early on the validation "
                "loss; the highest agreement wins, a tie keeps the earlier candidate; its best "
                "epoch count is reused by every later fit"
            ),
            "makes_oof": self.capabilities.makes_oof,
            "no_text": self.no_text,
        }

    def _config_hash(self) -> str:
        payload = json.dumps(self.config(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    # -- lifecycle ---------------------------------------------------------------

    def _say(self, line: str) -> None:
        if self._progress is not None:
            self._progress(line)

    def _fit(self, data: Any, labels: Sequence[str], context: FitContext) -> None:
        folds = context.extras.get(SELECTION_FOLDS)
        if not folds:
            raise PipelineError(f"{self.id} searches on a selection fold, and this fit has none")
        self._progress = context.extras.get(PROGRESS) or self.runner.progress
        self.fold_id = context.fold_id
        ids = tuple(data.record_ids)
        truth = dict(zip(ids, labels, strict=True))
        self.prior = self._frequencies(labels)
        self._fit_ids = ids
        self._train = {r: truth[r] for r in ids if r in self.texts}

        # The search, on the first selection fold.
        specs = self.search_specs(truth, folds)
        train0 = specs[0]["train"]
        val0 = {r: truth[r] for r in folds[0][1] if r in self.texts}
        started = time.perf_counter()
        self._say(
            f"{self.fold_id}: searching {len(specs)} candidates on {len(train0)} records, "
            f"validating on {len(val0)}"
        )
        results = self.runner.run(specs, [f"{self.fold_id} {c.name}" for c in self.candidates])
        index = {cause: i for i, cause in enumerate(self.label_space.causes)}
        best: tuple[float, int] | None = None
        self.search = []
        for i, (candidate, result) in enumerate(zip(self.candidates, results, strict=True)):
            probs = np.asarray(result["probs"], dtype=float)
            truth_idx = np.array([index[val0[r]] for r in result["score"]])
            agreement = float(np.mean(np.argmax(probs, axis=1) == truth_idx)) if len(probs) else 0.0
            self.search.append(
                {
                    **candidate.as_dict(),
                    "agreement": agreement,
                    "best_epoch": result.get("best_epoch"),
                    "fit": result_summary(result),
                }
            )
            if best is None or agreement > best[0]:
                best = (agreement, i)
        assert best is not None
        self.chosen = self.candidates[best[1]]
        self.epochs = int(results[best[1]]["best_epoch"] or 1)
        self.seconds["search"] = time.perf_counter() - started
        self._say(
            f"{self.fold_id}: chose {self.chosen.name} (agreement {best[0]:.3f} on the "
            f"validation records), {self.epochs} epoch(s)"
        )

        # The out-of-fold fits start now, so they run beside the final fit.
        # The holdout model's fit is never asked for one (HARNESS.md §2), so it starts none.
        self._oof_jobs, self._oof_parts = [], []
        if self.capabilities.makes_oof and self.fold_id != HOLDOUT_MODEL_FIT:
            specs, labels_ = [], []
            for j, (fit_ids, score_ids) in enumerate(folds):
                train_j = {r: truth[r] for r in fit_ids if r in self.texts}
                specs.append(self._fixed_spec(train_j, [r for r in score_ids if r in self.texts]))
                labels_.append(f"{self.fold_id} out-of-fold {j}")
                self._oof_parts.append((tuple(score_ids), {r: truth[r] for r in fit_ids}))
            self._oof_jobs = self.runner.start(specs, labels_)

    def search_specs(
        self, truth: Mapping[str, str], folds: Sequence[tuple[Sequence[str], Sequence[str]]]
    ) -> list[dict[str, Any]]:
        """The search jobs of a fit with these selection folds: one per candidate, on the first
        fold. ``truth`` must cover that fold's records, and nothing else is read from it.
        ``va run`` builds these for every fit up front, so the pod is never idle while one fit's
        final job runs alone; the fits then find them already queued or done."""
        fit0, score0 = folds[0]
        train0 = {r: truth[r] for r in fit0 if r in self.texts}
        val0 = {r: truth[r] for r in score0 if r in self.texts}
        return [
            build_spec(
                texts=self.texts,
                causes=self.label_space.causes,
                train=train0,
                val=val0,
                score=val0,
                config=self.settings.job_config(c),
                mode="search",
                trainer=self.trainer,
                model=self.model,
                revision=self.revision,
            )
            for c in self.candidates
        ]

    def _fixed_spec(self, train: dict[str, str], score: Sequence[str]) -> dict[str, Any]:
        assert self.chosen is not None and self.epochs is not None
        return build_spec(
            texts=self.texts,
            causes=self.label_space.causes,
            train=train,
            score=score,
            config=self.settings.job_config(self.chosen, epochs=self.epochs),
            mode="fixed",
            trainer=self.trainer,
            model=self.model,
            revision=self.revision,
        )

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        self._require_fitted()
        assert self.prior is not None
        ids = tuple(data.record_ids)
        readable = [r for r in ids if r in self.texts]
        started = time.perf_counter()
        probs = np.tile(self.prior, (len(ids), 1))
        if readable:
            self._say(
                f"{self.fold_id}: final fit on {len(self._train)} records, predicting "
                f"{len(readable)}"
            )
            [result] = self.runner.run(
                [self._fixed_spec(self._train, readable)], [f"{self.fold_id} final fit"]
            )
            row = {r: i for i, r in enumerate(ids)}
            for r, p in zip(result["score"], result["probs"], strict=True):
                probs[row[r]] = p
            self.final = {"stage": stage.value, "fit": result_summary(result)}
        self.seconds[f"final ({stage.value})"] = time.perf_counter() - started
        return PredictionSet(
            record_ids=ids, probs=probs, provenance=self.provenance(stage, fold_id)
        )

    def out_of_fold(self) -> PredictionSet | None:
        if not self.capabilities.makes_oof:
            return None
        self._require_fitted()
        started = time.perf_counter()
        results = self.runner.wait(self._oof_jobs)
        ids = self._fit_ids
        row = {r: i for i, r in enumerate(ids)}
        probs = np.zeros((len(ids), len(self.label_space)))
        covered = np.zeros(len(ids), dtype=bool)
        self.oof_fits = []
        for (score_ids, fit_truth), result in zip(self._oof_parts, results, strict=True):
            prior = self._frequencies(list(fit_truth.values()))
            for r in score_ids:
                probs[row[r]] = prior
                covered[row[r]] = True
            for r, p in zip(result["score"], result["probs"], strict=True):
                probs[row[r]] = p
            self.oof_fits.append(result_summary(result))
        if not covered.all():
            raise PipelineError(f"{self.id}: the selection folds do not cover the fit's records")
        self.seconds["out-of-fold"] = time.perf_counter() - started
        return PredictionSet(
            record_ids=ids, probs=probs, provenance=self.provenance(Stage.OOF, self.fold_id)
        )

    def _frequencies(self, labels: Sequence[str]) -> np.ndarray:
        counts = Counter(labels)
        total = max(len(labels), 1)
        return np.array([counts.get(c, 0) / total for c in self.label_space.causes], dtype=float)

    # -- records -----------------------------------------------------------------

    def selection_summary(self) -> dict[str, Any]:
        """What this fit chose, for the selection log (``selection.json``)."""
        if self.chosen is None:
            raise PipelineError(f"{self.id} has not been fitted")
        scores = {s["name"]: s["agreement"] for s in self.search}
        return {
            "fold_id": self.fold_id,
            "chosen": {**self.chosen.as_dict(), "epochs": self.epochs},
            "chosen_agreement": scores[self.chosen.name],
            "scores": scores,
            "seconds": {k: round(v, 1) for k, v in self.seconds.items()},
        }

    def run_summary(self) -> dict[str, Any]:
        """Everything this fit's jobs reported, for the run record (``finetune.json``)."""
        return {
            **self.selection_summary(),
            "search": self.search,
            "final": self.final,
            "out_of_fold": self.oof_fits,
        }


class LoraNarrative(LoraClassifier):
    """P4.2: Gemma 4, LoRA-tuned on the narrative, with a classification layer."""

    id = "P4.2"
    version = "0.1.0"
    template = "p4.2-narrative-v1"
    inputs = "the narrative only"
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({NARRATIVE}),
        notes="Gemma 4 26B-A4B, 16-bit LoRA through Unsloth, classification layer over the "
        "causes; capped search over rank and learning rate (docs/pipelines.md §5).",
    )


class LoraFusion(LoraClassifier):
    """P6.3: Gemma 4, LoRA-tuned on the demographics, the full questionnaire (V3) and the
    narrative, with a classification layer. Makes no out-of-fold set."""

    id = "P6.3"
    version = "0.1.0"
    template = "p6.3-v3-v1"
    inputs = (
        "demographics (age, sex, site), every coded question with its answer (rule V3), and the "
        "narrative, in P6.2.1's order"
    )
    no_text = "none: every record has a questionnaire, so every record is read"
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({STRUCTURED, NARRATIVE}),
        makes_oof=False,
        notes="Fine-tuned data-level fusion: P6.2.1's V3 text, Gemma 4 with 16-bit LoRA and a "
        "classification layer. Secondary, outside H1. No out-of-fold set (p6-3-no-oof).",
    )


class LoraStructured(LoraClassifier):
    """P3.3: Gemma 4, LoRA-tuned on the demographics and the full questionnaire (V3), with no
    narrative, and a classification layer. P6.3 without the narrative (docs/decisions.md
    ``p3-2-p3-3-arms``). Makes no out-of-fold set; never the H1 comparator."""

    id = "P3.3"
    version = "0.1.0"
    template = "p3.3-v3-v1"
    inputs = "demographics (age, sex, site) and every coded question with its answer (rule V3)"
    no_text = "none: every record has a questionnaire, so every record is read"
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({STRUCTURED}),
        makes_oof=False,
        notes="Fine-tuned questionnaire classifier: P6.2.1's V3 text without the narrative, "
        "Gemma 4 with 16-bit LoRA and a classification layer. Secondary A3, never the H1 "
        "comparator.",
    )


# -- text sets -----------------------------------------------------------------------------------


def narrative_texts(dataset: Any, ids: Sequence[str]) -> TextSet:
    """P4.2's text set: each record's narrative, for the records that have one."""
    records = dataset.subset(ids)
    texts = {
        r: f"NARRATIVE:\n{narrative.strip()}"
        for r, narrative in zip(records.record_ids, records.narratives(), strict=True)
        if narrative and narrative.strip()
    }
    return TextSet(LoraNarrative.template, texts)


def fusion_texts(dataset: Any, ids: Sequence[str], verbaliser: Verbaliser) -> TextSet:
    """P6.3's text set: P6.2.1's user message under V3, for every record."""
    if verbaliser.rule != FULL:
        raise PipelineError(f"P6.3 reads rule {FULL} (p6-3-arm), not {verbaliser.rule}")
    records = dataset.subset(ids).records
    texts = {
        record.record_id: verbaliser.render(
            record.answers,
            narrative=record.narrative,
            sex=record.sex,
            age_years=record.age_years,
            site=record.site,
        )
        for record in records
    }
    template = f"{LoraFusion.template}+{verbaliser.hash}"
    return TextSet(template, texts)


def structured_texts(dataset: Any, ids: Sequence[str], verbaliser: Verbaliser) -> TextSet:
    """P3.3's text set: P6.2.1's user message under V3 without the narrative, for every record."""
    if verbaliser.rule != FULL:
        raise PipelineError(f"P3.3 reads rule {FULL} (p3-2-p3-3-arms), not {verbaliser.rule}")
    records = dataset.subset(ids).records
    texts = {
        record.record_id: verbaliser.render(
            record.answers,
            narrative=None,
            sex=record.sex,
            age_years=record.age_years,
            site=record.site,
            include_narrative=False,
        )
        for record in records
    }
    return TextSet(f"{LoraStructured.template}+{verbaliser.hash}", texts)


__all__ = [
    "LoraStructured",
    "structured_texts",
    "HEAD",
    "LoraClassifier",
    "LoraFusion",
    "LoraNarrative",
    "fusion_texts",
    "narrative_texts",
]
