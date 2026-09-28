"""P4.1: frozen narrative embeddings plus the selected classifier (docs/pipelines.md).

Each narrative is embedded once by e5-large-v2, which never changes during training
(:mod:`va.embeddings`). In each fit, the shared selector (:mod:`va.classifiers`) chooses one of
four classifier families by random search on the selection folds the runner passes: an outer
fold's inner folds, or for the holdout model the outer folds. The chosen candidate is then refit
on all the fit's records.

**A record with no narrative** is predicted by its fit's training cause frequencies. That covers
the out-of-fold set too: such a record gets the cause frequencies of the selection fold that
scored it. Records without a narrative take no part in fitting a classifier.

The out-of-fold set comes from selection itself (:meth:`out_of_fold`), so the runner does not
refit anything to get it.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

from va.classifiers import (
    FAMILIES,
    SEARCH_SEED,
    Candidate,
    FittedModel,
    Selection,
    draw_candidates,
    fit_model,
    fit_seed,
    select,
)
from va.contract import PredictionSet, Stage
from va.embeddings import Embedder, EmbeddingCache
from va.labels import LabelSpace
from va.pipelines.base import (
    NARRATIVE,
    PROGRESS,
    SELECTION_FOLDS,
    Capabilities,
    FitContext,
    Pipeline,
    PipelineError,
)

#: What a record with no narrative is predicted.
NO_NARRATIVE_RULE = "training-cause-frequencies"


class FrozenEmbeddingClassifier(Pipeline):
    """P4.1: a classifier, selected by random search, on frozen e5-large-v2 narrative embeddings."""

    id = "P4.1"
    version = "0.1.0"
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({NARRATIVE}),
        notes="Frozen e5-large-v2 narrative embeddings; one of four classifier families, "
        "selected by random search inside each fold.",
    )

    def __init__(
        self,
        label_space: LabelSpace,
        *,
        embedder: Embedder,
        cache: EmbeddingCache,
        candidates: Sequence[Candidate] | None = None,
        search_seed: int = SEARCH_SEED,
        n_jobs: int = 1,
    ) -> None:
        self.embedder = embedder
        self.cache = cache
        self.search_seed = search_seed
        self.candidates = (
            draw_candidates(seed=search_seed) if candidates is None else tuple(candidates)
        )
        self.n_jobs = n_jobs
        super().__init__(label_space, config_hash=_hash(self.config()))
        self.selection: Selection | None = None
        self.model: FittedModel | None = None
        self.prior: np.ndarray | None = None
        self.fold_id: str | None = None
        self._oof: PredictionSet | None = None

    def config(self) -> dict[str, Any]:
        """Everything pre-registered about this arm. Its hash is the provenance config hash."""
        return {
            "pipeline": self.id,
            "version": self.version,
            "embedder": asdict(self.embedder.spec),
            "families": list(FAMILIES),
            "search_seed": self.search_seed,
            "candidates": [candidate.as_dict() for candidate in self.candidates],
            "no_narrative": NO_NARRATIVE_RULE,
        }

    def _fit(self, data: Any, labels: Sequence[str], context: FitContext) -> None:
        folds = context.extras.get(SELECTION_FOLDS)
        if not folds:
            raise PipelineError(
                f"{self.id} selects its classifier on selection folds, and this fit was given none"
            )
        ids = tuple(data.record_ids)
        truth = dict(zip(ids, labels, strict=True))
        self.n_selection_folds = len(folds)
        text = {r: n for r, n in zip(ids, data.narratives(), strict=True) if n}
        text_ids = tuple(r for r in ids if r in text)
        vectors = self.cache.vectors([text[r] for r in text_ids], self.embedder)
        with_text = tuple(
            (tuple(r for r in fit if r in text), tuple(r for r in score if r in text))
            for fit, score in folds
        )
        causes = self.label_space.causes
        started = time.perf_counter()
        self.selection = select(
            vectors,
            [truth[r] for r in text_ids],
            text_ids,
            with_text,
            causes,
            candidates=self.candidates,
            search_seed=self.search_seed,
            n_jobs=self.n_jobs,
            progress=context.extras.get(PROGRESS),
            name=f"{context.fold_id}: selection",
        )
        selection_seconds = time.perf_counter() - started

        row = {r: i for i, r in enumerate(ids)}
        text_row = {r: i for i, r in enumerate(text_ids)}
        oof = np.zeros((len(ids), len(causes)))
        for fit, score in folds:
            fold_prior = self._cause_frequencies([truth[r] for r in fit])
            for r in score:
                oof[row[r]] = self.selection.oof[text_row[r]] if r in text else fold_prior

        self.prior = self._cause_frequencies(labels)
        chosen = self.selection.chosen
        started = time.perf_counter()
        self.model = fit_model(
            chosen,
            vectors,
            [truth[r] for r in text_ids],
            causes,
            fit_seed(self.search_seed, chosen, f"refit/{context.fold_id}"),
        )
        # Wall-clock per fit, for the selection log: what a run costs is part of its record.
        self.seconds = {
            "selection": round(selection_seconds, 1),
            "refit": round(time.perf_counter() - started, 1),
        }
        self.fold_id = context.fold_id
        self._oof = PredictionSet(
            record_ids=ids, probs=oof, provenance=self.provenance(Stage.OOF, context.fold_id)
        )

    def out_of_fold(self) -> PredictionSet | None:
        return self._oof

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        self._require_fitted()
        ids = tuple(data.record_ids)
        narratives = data.narratives()
        probs = np.tile(self.prior, (len(ids), 1))
        rows = [i for i, narrative in enumerate(narratives) if narrative]
        if rows:
            vectors = self.cache.vectors([narratives[i] for i in rows], self.embedder)
            probs[rows] = self.model.predict_proba(vectors)
        return PredictionSet(
            record_ids=ids, probs=probs, provenance=self.provenance(stage, fold_id)
        )

    def selection_summary(self) -> dict[str, Any]:
        """What this fit chose and how the best candidates scored, for the selection log."""
        if self.selection is None:
            raise PipelineError(f"{self.id} has not been fitted")
        ranked = sorted(self.selection.scores.items(), key=lambda item: -item[1])
        best_by_family: dict[str, dict[str, Any]] = {}
        for candidate in self.candidates:  # in tie-break order, so a tie keeps the earlier one
            score = self.selection.scores.get(candidate.name)
            best = best_by_family.get(candidate.family)
            if score is not None and (best is None or score > best["agreement"]):
                best_by_family[candidate.family] = {"name": candidate.name, "agreement": score}
        return {
            "fold_id": self.fold_id,
            "chosen": self.selection.chosen.as_dict(),
            "chosen_agreement": self.selection.scores[self.selection.chosen.name],
            "best_by_family": best_by_family,
            "scores": dict(self.selection.scores),
            "best_five": ranked[:5],
            "failures": self.selection.failures,
            "warnings": self.selection.warning_counts,
            "selection_fits": self._selection_fits(),
            "seconds": dict(getattr(self, "seconds", {})),
            "candidates": len(self.candidates),
        }

    def _selection_fits(self) -> int:
        """Candidates times selection folds: the fits the selection log's seconds paid for."""
        return len(self.candidates) * int(getattr(self, "n_selection_folds", 0))

    def _cause_frequencies(self, labels: Sequence[str]) -> np.ndarray:
        counts = Counter(labels)
        frequencies = np.array([counts.get(c, 0) for c in self.label_space.causes], dtype=float)
        return frequencies / frequencies.sum()


def _hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]
