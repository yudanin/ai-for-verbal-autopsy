"""P3: the supervised baseline on the coded responses (docs/pipelines.md).

P3 is P4.1 with different features. The shared selector (:mod:`va.classifiers`) chooses one of
four classifier families by random search on the selection folds the runner passes — an outer
fold's inner folds, or the outer folds for the holdout model — and refits the winner on all of
the fit's records. Same families, same budget and same seed as P4.1, so the two arms differ in
what they read and in nothing else.

What it reads is :mod:`va.features`: every question as three indicator columns, plus sex and the
study's age bands. Columns that do not vary inside a fit are dropped **for that fit**, never
across the whole dataset, because a decision taken over all records would look at the holdout.

**A record with no answered question** is predicted by its fit's training cause frequencies,
exactly as P4.1 treats a record with no narrative. That covers the out-of-fold set too, and such
a record takes no part in fitting a classifier.

The out-of-fold set comes from selection itself (:meth:`out_of_fold`), so the runner refits
nothing to get it, and P6.1 gets its out-of-fold matrix with no extra pass.

:meth:`feature_view` lets the runner measure what a fit leaned on, question by question, on the
records that fit was scored against (:mod:`va.explain`).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Sequence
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
from va.explain import FeatureView
from va.features import STATES, encode_answers, informative_columns
from va.labels import LabelSpace
from va.pipelines.base import (
    PROGRESS,
    SELECTION_FOLDS,
    STRUCTURED,
    Capabilities,
    FitContext,
    Pipeline,
    PipelineError,
)

#: What a record with no answered question is predicted.
NO_ANSWERS_RULE = "training-cause-frequencies"

#: Coefficients are reported for this many features per cause, largest absolute value first.
COEFFICIENTS_PER_CAUSE = 5


class StructuredSupervised(Pipeline):
    """P3: a classifier, selected by random search, on the coded responses."""

    id = "P3"
    version = "0.1.0"
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({STRUCTURED}),
        notes="The coded responses as indicators; one of four classifier families, selected by "
        "random search inside each fold.",
    )

    def __init__(
        self,
        label_space: LabelSpace,
        *,
        candidates: Sequence[Candidate] | None = None,
        search_seed: int = SEARCH_SEED,
        n_jobs: int = 1,
    ) -> None:
        self.search_seed = search_seed
        self.candidates = (
            draw_candidates(seed=search_seed) if candidates is None else tuple(candidates)
        )
        self.n_jobs = n_jobs
        super().__init__(label_space, config_hash=_hash(self.config()))
        self.selection: Selection | None = None
        self.model: FittedModel | None = None
        self.prior: np.ndarray | None = None
        self.columns: tuple[str, ...] = ()
        self.question_columns: np.ndarray = np.array([], dtype=int)
        self.keep: np.ndarray | None = None
        self.fold_id: str | None = None
        self._oof: PredictionSet | None = None

    def config(self) -> dict[str, Any]:
        """Everything pre-registered about this arm. Its hash is the provenance config hash."""
        return {
            "pipeline": self.id,
            "version": self.version,
            "features": {
                "questions": f"three indicators per question ({', '.join(STATES)})",
                "context": ["sex", "age band"],
                "excluded": ["site", "year"],
                "dropped_per_fit": "columns that do not vary in the fit's records",
            },
            "families": list(FAMILIES),
            "search_seed": self.search_seed,
            "candidates": [candidate.as_dict() for candidate in self.candidates],
            "no_answers": NO_ANSWERS_RULE,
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
        matrix = encode_answers(data)
        self.columns = matrix.columns
        self.question_columns = matrix.question_columns
        answered = _answered(matrix.values, self.question_columns)
        self.keep = informative_columns(matrix.values[answered]) if answered.any() else None
        if self.keep is None or not self.keep.any():
            raise PipelineError(
                f"{self.id} was given no record with an answered question to fit on"
            )
        answered_ids = tuple(r for r, ok in zip(ids, answered, strict=True) if ok)
        has_answers = set(answered_ids)
        features = matrix.values[answered][:, self.keep]
        with_answers = tuple(
            (
                tuple(r for r in fit if r in has_answers),
                tuple(r for r in score if r in has_answers),
            )
            for fit, score in folds
        )
        causes = self.label_space.causes
        started = time.perf_counter()
        self.selection = select(
            features,
            [truth[r] for r in answered_ids],
            answered_ids,
            with_answers,
            causes,
            candidates=self.candidates,
            search_seed=self.search_seed,
            n_jobs=self.n_jobs,
            progress=context.extras.get(PROGRESS),
            name=f"{context.fold_id}: selection",
        )
        selection_seconds = time.perf_counter() - started

        row = {r: i for i, r in enumerate(ids)}
        answered_row = {r: i for i, r in enumerate(answered_ids)}
        oof = np.zeros((len(ids), len(causes)))
        for fit, score in folds:
            fold_prior = self._cause_frequencies([truth[r] for r in fit])
            for r in score:
                oof[row[r]] = (
                    self.selection.oof[answered_row[r]] if r in answered_row else fold_prior
                )

        self.prior = self._cause_frequencies(labels)
        chosen = self.selection.chosen
        started = time.perf_counter()
        self.model = fit_model(
            chosen,
            features,
            [truth[r] for r in answered_ids],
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
        probs = self._probabilities(encode_answers(data).values)
        return PredictionSet(
            record_ids=ids, probs=probs, provenance=self.provenance(stage, fold_id)
        )

    def feature_view(self, data: Any) -> FeatureView | None:
        """The fold's encoded answers, its question groups, and a way back to probabilities."""
        self._require_fitted()
        matrix = encode_answers(data)
        return FeatureView(
            values=matrix.values,
            groups=matrix.groups,
            predict=self._probabilities,
            extras=self._coefficients(),
        )

    def selection_summary(self) -> dict[str, Any]:
        """What this fit chose and how the candidates scored, for the selection log."""
        if self.selection is None:
            raise PipelineError(f"{self.id} has not been fitted")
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
            "failures": self.selection.failures,
            "warnings": self.selection.warning_counts,
            "selection_fits": self._selection_fits(),
            "seconds": dict(getattr(self, "seconds", {})),
            "features": int(self.keep.sum()) if self.keep is not None else 0,
            "candidates": len(self.candidates),
        }

    # -- inside ------------------------------------------------------------------

    def _probabilities(self, values: np.ndarray) -> np.ndarray:
        """Probabilities for a full-width matrix: the model where a record answered, else the
        fit's cause frequencies."""
        if self.model is None or self.prior is None or self.keep is None:
            raise PipelineError(f"{self.id} has not been fitted")
        probs = np.tile(self.prior, (len(values), 1))
        answered = _answered(values, self.question_columns)
        if answered.any():
            probs[answered] = self.model.predict_proba(values[answered][:, self.keep])
        return probs

    def _coefficients(self) -> dict[str, Any]:
        """The chosen model's coefficients, per cause, when the chosen family is regression."""
        if self.model is None or self.keep is None:
            return {}
        estimator = _final_estimator(self.model.estimator)
        if self.model.candidate.family != "logistic" or estimator is None:
            return {}
        weights = np.asarray(getattr(estimator, "coef_", []), dtype=np.float64)
        if weights.ndim != 2:
            return {}
        names = [name for name, keep in zip(self.columns, self.keep, strict=True) if keep]
        per_cause = {}
        for code, cause in enumerate(self.model.present):
            if code >= len(weights):
                break
            row = weights[code]
            order = np.argsort(-np.abs(row))[:COEFFICIENTS_PER_CAUSE]
            per_cause[cause] = [
                {"feature": names[i], "coefficient": float(row[i])} for i in order if row[i] != 0.0
            ]
        return {
            "coefficients": {
                "family": "logistic",
                # The family fits the columns as they are, and every column is an indicator, so a
                # coefficient is the log-odds difference between that answer and its absence.
                "scale": "per indicator, 0 to 1",
                "per_cause": per_cause,
            }
        }

    def _selection_fits(self) -> int:
        """Candidates times selection folds: the fits the selection log's seconds paid for."""
        return len(self.candidates) * int(getattr(self, "n_selection_folds", 0))

    def _cause_frequencies(self, labels: Sequence[str]) -> np.ndarray:
        counts = Counter(labels)
        causes = self.label_space.causes
        prior = np.array([counts.get(cause, 0) for cause in causes], dtype=np.float64)
        total = prior.sum()
        return prior / total if total else np.full(len(causes), 1.0 / len(causes))


def _final_estimator(estimator: Any) -> Any:
    """The estimator itself, or the last step when the family wraps it in a scaling pipeline."""
    steps = getattr(estimator, "steps", None)
    return steps[-1][1] if steps else estimator


def _answered(values: np.ndarray, question_columns: np.ndarray) -> np.ndarray:
    """Which records answered at least one question. Sex and age alone are not an answer."""
    return values[:, question_columns].sum(axis=1) > 0


def _hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
