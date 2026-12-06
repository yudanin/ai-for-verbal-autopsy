"""P6.2.1: data-level LLM fusion — the questionnaire written as text, with the narrative, in one
prompt to the pinned model.

The arm is P5 with two differences. The user message carries the demographics, the
questionnaire under a verbalisation rule (:mod:`va.verbalize`) and the narrative; and the rule
is **selected** — V1 (positives only) or V3 (full questionnaire) — by the A6 selection rule
(HARNESS.md; docs/decisions.md ``a6-selection-rule``, ``a6-csmf-constraint-figure``):

    on the fit's selection folds, the rule with the highest individual-level agreement, among the
    rules whose CSMF accuracy (resampled compositions) is no more than 5 points below the
    comparator's on the same records.

That selection reads the development records' labels, so the arm declares ``trains=True``: the
only thing it learns is which of two rules to use, but a choice made on labels is a fit, and the
runner then hands it labels and selection folds and treats its predictions as those of a fitted
model (HARNESS.md §2). Nothing else is trained: the model, the prompt and the decoding are pinned
as for P5.

The out-of-fold set comes from the selection itself: each selection fold's records are predicted
by the rule chosen on the other selection folds, so no record's out-of-fold prediction was chosen
on its own label. The outer prediction uses the rule chosen on all of the fit's development
records. Every record is asked once per rule and cached, so the inner-fold scoring costs nothing
after the two passes.

A record with no narrative is still asked — it has a questionnaire — with the narrative line
saying so; P5's "no narrative" fallback does not apply.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from va.contract import PredictionSet, Stage
from va.labels import LabelSpace
from va.llm import DEFAULT_MODEL, DEFAULT_REVISION, AnswerCache, ChatBackend, Decoding, Prompt
from va.metrics import individual_agreement
from va.pipelines.base import (
    NARRATIVE,
    PROGRESS,
    SELECTION_FOLDS,
    STRUCTURED,
    Capabilities,
    FitContext,
    PipelineError,
)
from va.pipelines.p5_prompted import PromptedLLM, _hash
from va.select_a6 import CSMF_MARGIN, Constraint, constraint_passes, csmf_resampled
from va.verbalize import (
    RawVerbaliser,
    Verbaliser,
    demographics_line,
    narrative_text,
    sample_prompt,
    sample_raw_prompt,
)

#: The selection log calls every rule a candidate of this family.
FAMILY = "verbalisation"


class DataLevelFusion(PromptedLLM):
    """P6.2.1: the harness's coded questionnaire, verbalised, with the narrative, in one prompt."""

    base_id = "P6.2.1"
    id = "P6.2.1"
    version = "0.1.0"
    #: Whether the prompt carries the narrative: P6.2 does, P3.2 does not.
    uses_narrative = True
    #: The fields are checked here, against ``uses_narrative``, not by P5's check.
    prompt_fields: tuple[str, ...] = ()
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({STRUCTURED, NARRATIVE}),
        notes="Data-level fusion: the questionnaire written as text under a pinned rule, with the "
        "narrative, in one prompt to the pinned model. The only learning is the choice of rule, "
        "made on the selection folds by the A6 rule.",
    )

    def __init__(
        self,
        label_space: LabelSpace,
        *,
        backend: ChatBackend,
        prompt: Prompt,
        cache: AnswerCache,
        verbalisers: Sequence[Verbaliser | RawVerbaliser],
        constraints: Mapping[str, Constraint] | None = None,
        csmf_margin: float = CSMF_MARGIN,
        model: str = DEFAULT_MODEL,
        revision: str | None = DEFAULT_REVISION,
        decoding: Decoding | None = None,
        concurrency: int = 16,
        repeat: int = 0,
        progress: Callable[[str], None] | None = None,
        thinking: bool | None = None,
        effort: str | None = None,
    ) -> None:
        if not verbalisers:
            raise PipelineError(f"{self.id} needs at least one verbalisation rule")
        if len({v.rule for v in verbalisers}) != len(verbalisers):
            raise PipelineError(f"{self.id} was given the same rule twice")
        fields = ("{demographics}", "{questionnaire}") + (
            ("{narrative}",) if self.uses_narrative else ()
        )
        for field in fields:
            if field not in prompt.user_template:
                raise PipelineError(
                    f"{self.id} needs a prompt whose user template carries {field}; "
                    f"{prompt.path} does not (P5's prompt is not P6.2's)"
                )
        if not self.uses_narrative and "{narrative}" in prompt.user_template:
            raise PipelineError(
                f"{self.id} reads the questionnaire alone, and {prompt.path} has a narrative "
                "field (P6.2's prompt is not P3.2's)"
            )
        self.verbalisers = {v.rule: v for v in verbalisers}
        self.constraints = dict(constraints or {})
        self.csmf_margin = csmf_margin
        self.chosen: str | None = None
        self.selection: dict[str, Any] | None = None
        self._oof: PredictionSet | None = None
        super().__init__(
            label_space,
            backend=backend,
            prompt=prompt,
            cache=cache,
            model=model,
            revision=revision,
            decoding=decoding,
            concurrency=concurrency,
            repeat=repeat,
            progress=progress,
            thinking=thinking,
            effort=effort,
        )

    # -- identity ----------------------------------------------------------------

    def config(self) -> dict[str, Any]:
        base = super().config()
        base["version"] = self.version
        base["inputs"] = (
            "demographics (age, sex, site), the coded questionnaire verbalised, and the narrative"
        )
        base["no_narrative"] = "asked anyway, with the narrative line saying none was recorded"
        base["verbalisation"] = {
            "rules": [v.as_dict() for v in self.verbalisers.values()],
            "selection": (
                "the rule with the highest agreement on the selection folds, among rules whose "
                f"resampled CSMF accuracy is within {self.csmf_margin:.2f} of the comparator's"
            ),
            "order": "demographics, questionnaire, narrative",
        }
        return base

    def sample_prompts(self) -> dict[str, str]:
        """The user message each rule writes for the fabricated sample record — no real data."""
        return {
            rule: sample_raw_prompt(v)
            if isinstance(v, RawVerbaliser)
            else sample_prompt(v, include_narrative=self.uses_narrative)
            for rule, v in self.verbalisers.items()
        }

    # -- lifecycle ---------------------------------------------------------------

    def _fit(self, data: Any, labels: Sequence[str], context: FitContext) -> None:
        folds = context.extras.get(SELECTION_FOLDS)
        if not folds:
            raise PipelineError(
                f"{self.id} selects its verbalisation rule on selection folds, and this fit was "
                "given none"
            )
        if context.extras.get(PROGRESS) is not None and self._progress is None:
            self._progress = context.extras[PROGRESS]
        ids = tuple(data.record_ids)
        truth = dict(zip(ids, labels, strict=True))
        row = {r: i for i, r in enumerate(ids)}
        started = time.perf_counter()

        # Every rule answers every development record once (cached after the first pass).
        probs_by_rule = {
            rule: self._predict_rule(data, rule, f"{context.fold_id} {rule}")
            for rule in self.verbalisers
        }
        constraint = self.constraints.get(context.fold_id or "")

        # The fold's pick: on all its development records.
        scores = {rule: self._score(ids, probs, truth) for rule, probs in probs_by_rule.items()}
        self.chosen, fallback = self._choose(scores, constraint)

        # The out-of-fold set: each selection fold predicted by the rule chosen without it.
        oof = np.zeros((len(ids), len(self.label_space)))
        picks = []
        for fit_ids, score_ids in folds:
            fit_rows = [row[r] for r in fit_ids]
            fold_scores = {
                rule: self._score(fit_ids, probs[fit_rows], truth)
                for rule, probs in probs_by_rule.items()
            }
            pick, _ = self._choose(fold_scores, constraint)
            picks.append(pick)
            for r in score_ids:
                oof[row[r]] = probs_by_rule[pick][row[r]]
        self._oof = PredictionSet(
            record_ids=ids, probs=oof, provenance=self.provenance(Stage.OOF, context.fold_id)
        )
        self.fold_id = context.fold_id
        self.selection = {
            "fold_id": context.fold_id,
            "chosen": {
                "name": self.chosen,
                "family": FAMILY,
                "hash": self.verbalisers[self.chosen].hash,
            },
            "chosen_agreement": scores[self.chosen]["agreement"],
            "best_by_family": {
                FAMILY: {
                    "name": self.chosen,
                    "agreement": scores[self.chosen]["agreement"],
                }
            },
            "scores": {rule: s["agreement"] for rule, s in scores.items()},
            "csmf_resampled": {rule: s["csmf_resampled"] for rule, s in scores.items()},
            "constraint": constraint.as_dict() if constraint else None,
            "csmf_margin": self.csmf_margin,
            "constraint_fallback": fallback,
            "selection_fold_picks": picks,
            "failures": {},
            "warnings": {},
            "seconds": {"selection": round(time.perf_counter() - started, 1)},
            "candidates": len(self.verbalisers),
        }
        if fallback:
            self._say(
                f"{context.fold_id}: no rule met the CSMF constraint; using the rule with the "
                f"highest CSMF accuracy ({self.chosen})"
            )
        else:
            self._say(
                f"{context.fold_id}: chose {self.chosen} "
                f"(agreement {scores[self.chosen]['agreement']:.3f})"
            )

    def out_of_fold(self) -> PredictionSet | None:
        return self._oof

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        self._require_fitted()
        if self.chosen is None:
            raise PipelineError(f"{self.id} has not chosen a rule; fit it first")
        probs = self._predict_rule(data, self.chosen, f"{fold_id or 'fit'} {stage.value}")
        return PredictionSet(
            record_ids=tuple(data.record_ids),
            probs=probs,
            provenance=self.provenance(stage, fold_id),
        )

    def selection_summary(self) -> dict[str, Any]:
        if self.selection is None:
            raise PipelineError(f"{self.id} has not been fitted")
        return dict(self.selection)

    def run_summary(self) -> dict[str, Any]:
        return {**super().run_summary(), "chosen": self.chosen}

    # -- the pieces --------------------------------------------------------------

    def _predict_rule(self, data: Any, rule: str, stage_name: str) -> np.ndarray:
        """Every record of ``data`` answered under one rule: a uniform row where no answer."""
        verbaliser = self.verbalisers[rule]
        if isinstance(verbaliser, Verbaliser) and tuple(data.questions) != verbaliser.questions:
            raise PipelineError(
                f"{self.id}: the data's questions differ from the ones rule {rule} was built on"
            )
        n_causes = len(self.label_space)
        probs = np.full((len(data.records), n_causes), 1.0 / n_causes)
        messages = []
        for i, record in enumerate(data.records):
            fields = {
                "demographics": demographics_line(
                    sex=record.sex, age_years=record.age_years, site=record.site
                ),
                "questionnaire": verbaliser.questionnaire_of(record),
            }
            if self.uses_narrative:
                fields["narrative"] = narrative_text(record.narrative)
            user = self.prompt.fill(**fields)
            messages.append((i, record.record_id, user))
        self._answer_rows(messages, probs, stage_name, inputs_hash=verbaliser.hash)
        return probs

    def _score(
        self, ids: Sequence[str], probs: np.ndarray, truth: Mapping[str, str]
    ) -> dict[str, float]:
        reference = [truth[r] for r in ids]
        top = [self.label_space.causes[j] for j in np.argmax(probs, axis=1)]
        return {
            "agreement": individual_agreement(top, reference).agreement,
            "csmf_resampled": csmf_resampled(probs, reference, self.label_space),
        }

    def _choose(
        self, scores: Mapping[str, Mapping[str, float]], constraint: Constraint | None
    ) -> tuple[str, bool]:
        """The A6 rule over these scores: ``(rule, fallback used)``. Ties keep the earlier rule."""
        allowed = [
            rule
            for rule in self.verbalisers
            if constraint_passes(scores[rule]["csmf_resampled"], constraint, self.csmf_margin)
        ]
        if allowed:
            return max(allowed, key=lambda rule: scores[rule]["agreement"]), False
        return max(self.verbalisers, key=lambda rule: scores[rule]["csmf_resampled"]), True


class RawDataLevelFusion(DataLevelFusion):
    """P6.2.2: the raw PHMRC questionnaire — durations, categories, counts and short texts as
    the family gave them — verbalised with the narrative. Same prompt, model, decoding and
    selection as P6.2.1; the structured input is the raw export, not the binarised symptoms."""

    base_id = "P6.2.2"
    id = "P6.2.2"
    version = "0.1.0"
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({STRUCTURED, NARRATIVE}),
        notes="Data-level fusion on the raw questionnaire: the family's answers as given, "
        "written as text under a pinned rule, with the narrative, in one prompt. The only "
        "learning is the choice of rule, made on the selection folds by the A6 rule.",
    )

    def config(self) -> dict[str, Any]:
        base = super().config()
        base["inputs"] = (
            "demographics (age, sex, site), the raw questionnaire verbalised, and the narrative"
        )
        base["verbalisation"]["source"] = "raw questionnaire (export codebook)"
        return base


class StructuredPrompted(DataLevelFusion):
    """P3.2: the coded questionnaire alone, verbalised, in one prompt to the pinned model.

    P6.2.1 without the narrative (docs/decisions.md ``p3-2-p3-3-arms``): the same rules, model,
    decoding, cache and selection, so P6.2.1 − P3.2 is what the narrative adds. The prompt must
    have no narrative field, and the user message says nothing about a narrative. A secondary
    A3 arm that is never the H1 comparator (``select_a6.COMPARATOR_ARMS`` names P1–P3 only).
    """

    base_id = "P3.2"
    id = "P3.2"
    version = "0.1.0"
    uses_narrative = False
    capabilities = Capabilities(
        trains=True,
        is_conventional=False,
        consumes=frozenset({STRUCTURED}),
        notes="The coded questionnaire written as text under a pinned rule, with the deceased's "
        "age, sex and site, in one prompt to the pinned model; no narrative. The only learning "
        "is the choice of rule, made on the selection folds by P6.2.1's rule.",
    )

    def config(self) -> dict[str, Any]:
        base = super().config()
        base["inputs"] = "demographics (age, sex, site) and the coded questionnaire verbalised"
        base["no_narrative"] = "not applicable: the arm never reads the narrative"
        base["verbalisation"]["order"] = "demographics, questionnaire"
        return base


__all__ = ["FAMILY", "DataLevelFusion", "RawDataLevelFusion", "StructuredPrompted", "_hash"]
