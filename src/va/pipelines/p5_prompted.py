"""P5: a prompted language model reads the narrative and names causes with probabilities.

Nothing is trained (``trains=False``), so every record is asked exactly once per configuration:
the runner's out-of-fold set for an untrained arm is a prediction on the training records, and
the answer cache makes that second pass free. What the arm pins, and hashes into its
configuration: the prompt (file, version and the hash of the filled text), the model and its
revision, the decoding settings, and the answer schema. What it records per run: how many
records were asked, answered from the cache, retried with a larger budget, or failed; tokens;
seconds inside the backend; the server's fingerprint.

Two rules with no learning behind them (docs/decisions.md, ``p5-prompt-v1``):

* **A record with no narrative** gets a uniform vector — P5 has no labels to take frequencies
  from — and is counted.
* **A failed answer** — cut off at the token budget — is retried once with the larger budget;
  a second cut-off, or content that is not a complete answer, gets a uniform vector and is
  counted. The server enforces the schema, so an answer outside the cause list cannot occur.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from va.contract import PredictionSet, Stage
from va.labels import LabelSpace
from va.llm import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    HOSTED_MODELS,
    MAX_CAUSES,
    MODELS,
    AnswerCache,
    CacheKey,
    ChatBackend,
    Decoding,
    LLMError,
    Prompt,
    Reply,
    answer_mode,
    answer_schema,
    model_tag,
    parse_answer,
    schema_hash,
    thinking_request_extra,
)
from va.pipelines.base import NARRATIVE, Capabilities, Pipeline, PipelineError

#: What a record with no narrative, or no complete answer, is predicted.
NO_NARRATIVE_RULE = "uniform"
FAILED_ANSWER_RULE = "retry once at retry_max_tokens, then uniform"

#: A run stops once this share of its answers has failed, after at least
#: :data:`FAILURE_GUARD_MIN_ANSWERS` answers: it is a budget or a server fault, not the
#: model's judgement, and every further answer would be a uniform vector paid for. The worst
#: run so far lost 5.5% (P5 v1 on Gemma 4).
FAILURE_GUARD_SHARE = 0.25
FAILURE_GUARD_MIN_ANSWERS = 50


@dataclass
class AnswerStats:
    """Counts for one arm instance's predictions. Aggregates only."""

    asked: int = 0
    cached: int = 0
    retried: int = 0
    failed: int = 0
    no_narrative: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    backend_seconds: float = 0.0
    fingerprints: set[str] = field(default_factory=set)
    served_models: set[str] = field(default_factory=set)

    def as_dict(self) -> dict[str, Any]:
        return {
            "asked": self.asked,
            "cached": self.cached,
            "retried": self.retried,
            "failed": self.failed,
            "no_narrative": self.no_narrative,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "backend_seconds": round(self.backend_seconds, 1),
            "fingerprints": sorted(self.fingerprints),
            "served_models": sorted(self.served_models),
        }

    def add(self, other: AnswerStats) -> AnswerStats:
        return AnswerStats(
            asked=self.asked + other.asked,
            cached=self.cached + other.cached,
            retried=self.retried + other.retried,
            failed=self.failed + other.failed,
            no_narrative=self.no_narrative + other.no_narrative,
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            backend_seconds=self.backend_seconds + other.backend_seconds,
            fingerprints=self.fingerprints | other.fingerprints,
            served_models=self.served_models | other.served_models,
        )

    __add__ = add


class PromptedLLM(Pipeline):
    """P5: locked prompt, pinned model, fixed decoding; no training."""

    #: The arm's id without the model: the instance id is ``<base_id>-<model tag>``, so each
    #: model the arm runs on is its own pipeline in the store and the viewer.
    base_id = "P5"
    #: The user-template fields this arm needs; the data-level arms check their own.
    prompt_fields: tuple[str, ...] = ("{narrative}",)
    id = "P5"
    version = "0.1.0"
    capabilities = Capabilities(
        trains=False,
        is_conventional=False,
        consumes=frozenset({NARRATIVE}),
        notes="A pinned open-weight model, prompted with a locked prompt and the narrative only; "
        "the server enforces the cause list on the answer.",
    )

    def __init__(
        self,
        label_space: LabelSpace,
        *,
        backend: ChatBackend,
        prompt: Prompt,
        cache: AnswerCache,
        model: str = DEFAULT_MODEL,
        revision: str | None = DEFAULT_REVISION,
        decoding: Decoding | None = None,
        concurrency: int = 16,
        repeat: int = 0,
        progress: Callable[[str], None] | None = None,
        thinking: bool | None = None,
        effort: str | None = None,
    ) -> None:
        if concurrency < 1:
            raise PipelineError("concurrency must be at least 1")
        self.backend = backend
        if type(self).prompt_fields and not all(
            f in prompt.user_template for f in self.prompt_fields
        ):
            raise PipelineError(
                f"{self.base_id} needs a prompt whose user template carries "
                f"{', '.join(self.prompt_fields)}; {prompt.path} does not"
            )
        self.prompt = prompt
        self.cache = cache
        self.model = model
        self.revision = revision
        self.model_tag = model_tag(model)
        self.id = f"{self.base_id}-{self.model_tag}"
        served = MODELS.get(self.model_tag)
        hosted = HOSTED_MODELS.get(self.model_tag)
        if hosted is not None:
            # A hosted model always thinks (adaptive); its effort level is pinned explicitly.
            if thinking is False:
                raise PipelineError(f"{self.model_tag} always thinks; it cannot be turned off")
            try:
                self.request_extra = hosted.request_extra(effort)
            except LLMError as exc:
                raise PipelineError(f"{self.base_id}-{self.model_tag}: {exc}") from exc
        else:
            if effort is not None:
                raise PipelineError(f"{self.model_tag} takes no effort level (hosted models do)")
            self.request_extra = dict(served.request_extra) if served else {}
            if thinking is not None:
                if not (served and served.thinking_switch):
                    raise PipelineError(f"{self.model_tag} has no thinking switch")
                self.request_extra.update(thinking_request_extra(thinking))
        #: Separates a thinking run's cached answers from a plain run's, and a hosted run's at
        #: one effort level from another's: same prompt, same decoding, a different way of
        #: answering.
        self.cache_mode = answer_mode(self.request_extra)
        self.decoding = Decoding() if decoding is None else decoding
        self.concurrency = concurrency
        #: Which repeat pass this is: 0 for a run, 1.. for the repeatability check, which asks the
        #: same question again on purpose and must not read the run's cached answer.
        self.repeat = repeat
        self._progress = progress
        self.schema = answer_schema(label_space.causes, prompt.answer_fields)
        self.stats = AnswerStats()
        super().__init__(label_space, config_hash=_hash(self.config()))

    # -- identity ----------------------------------------------------------------

    def config(self) -> dict[str, Any]:
        """Everything pre-registered about this arm. Its hash is the provenance config hash."""
        return {
            "pipeline": self.id,
            "version": self.version,
            "prompt": {
                "file": self.prompt.path,
                "version": self.prompt.version,
                "hash": self.prompt.hash,
            },
            "model": self.model,
            "model_tag": self.model_tag,
            "revision": self.revision,
            "request_extra": self.request_extra,
            "decoding": self.decoding.as_dict(),
            "schema_hash": schema_hash(self.schema),
            "max_causes": MAX_CAUSES,
            "no_narrative": NO_NARRATIVE_RULE,
            "failed_answer": FAILED_ANSWER_RULE,
            "inputs": "narrative only",
        }

    def check_backend(self) -> list[str]:
        """The models the server offers; the pinned one must be among them."""
        served = self.backend.models()
        if self.model not in served:
            raise PipelineError(
                f"{self.id} is pinned to {self.model!r}, but the server offers {served}"
            )
        return served

    # -- lifecycle ---------------------------------------------------------------

    def fit(self, data: Any, labels: Sequence[str] | None = None, *, context: Any = None):
        """Nothing to learn; the fold id is kept so the run record can name the fit."""
        self.fold_id = context.fold_id if context is not None else None
        return super().fit(data, labels, context=context)

    def predict(self, data: Any, *, stage: Stage, fold_id: str | None = None) -> PredictionSet:
        self._require_fitted()
        ids = tuple(data.record_ids)
        narratives = data.narratives()
        n_causes = len(self.label_space)
        probs = np.full((len(ids), n_causes), 1.0 / n_causes)
        todo = [(i, r, text) for i, (r, text) in enumerate(zip(ids, narratives, strict=True))]
        # Records with no narrative get the uniform row and are counted; nothing is asked.
        asked = []
        for i, r, text in todo:
            if text is None or not str(text).strip():
                self.stats.no_narrative += 1
            else:
                asked.append((i, r, str(text)))
        stage_name = f"{fold_id or 'fit'} {stage.value}"
        messages = [(i, r, self.prompt.user(text)) for i, r, text in asked]
        self._answer_rows(messages, probs, stage_name)
        return PredictionSet(
            record_ids=ids, probs=probs, provenance=self.provenance(stage, fold_id)
        )

    def _answer_rows(
        self,
        messages: Sequence[tuple[int, str, str]],
        probs: np.ndarray,
        stage_name: str,
        *,
        inputs_hash: str = "",
    ) -> None:
        """Ask ``(row, record id, user message)`` items, writing each answer's vector into
        ``probs[row]`` and leaving the row as it is when there is no complete answer."""
        if not messages:
            return
        self._say(f"{stage_name}: asking the model for {len(messages)} records")
        done = 0
        next_mark = 10
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            try:
                for i, listed in pool.map(
                    lambda item: (
                        item[0],
                        self._answer(item[1], item[2], inputs_hash=inputs_hash),
                    ),
                    messages,
                ):
                    if listed is not None:
                        probs[i] = _vector(listed, self.label_space)
                    done += 1
                    percent = done * 100 // len(messages)
                    if percent >= next_mark:
                        elapsed = time.perf_counter() - started
                        left = elapsed * (len(messages) - done) / done
                        self._say(
                            f"{stage_name}: {done} of {len(messages)} answers ({percent}%), "
                            f"{elapsed / 60:.1f} min so far, about {left / 60:.0f} min left"
                        )
                        next_mark = (percent // 10 + 1) * 10
            except BaseException:
                # A stopped run sends nothing more: the requests still queued are dropped, and
                # only those already in flight finish.
                pool.shutdown(wait=True, cancel_futures=True)
                raise

    def _answer(
        self, record_id: str, user: str, *, inputs_hash: str = ""
    ) -> dict[str, float] | None:
        """The listed causes for one record: from the cache, or from the backend, retried once
        with the larger budget when cut off. ``None`` when no complete answer was obtained."""
        key = CacheKey(
            model=self.model,
            revision=self.revision,
            prompt_hash=self.prompt.hash,
            schema_hash=schema_hash(self.schema),
            decoding=self.decoding,
            record_id=record_id,
            repeat=self.repeat,
            inputs_hash=inputs_hash,
            mode=self.cache_mode,
        )
        cached = self.cache.get(key)
        if cached is not None and cached.final is not None:
            self.stats.cached += 1
            replies = [Reply(**reply) for reply in cached.replies]
        else:
            try:
                replies = self._ask(user)
            except PipelineError as exc:
                # Name the record: one that fails every time is a different fault from a
                # server that went away, and only the id tells them apart.
                raise PipelineError(f"{exc} (record {record_id})") from exc
            self.cache.put(key, replies)
        self.stats.asked += 1
        final = replies[-1]
        self.stats.fingerprints.add(final.system_fingerprint or "")
        self.stats.served_models.add(final.model)
        if len(replies) > 1:
            self.stats.retried += 1
        listed = parse_answer(final.content, self.label_space.causes)
        if listed is None or final.finish_reason == "length":
            self.stats.failed += 1
            self._check_failures()
            return None
        return listed

    def _check_failures(self) -> None:
        """Stop the run when too many answers fail (:data:`FAILURE_GUARD_SHARE`)."""
        asked, failed = self.stats.asked, self.stats.failed
        if asked >= FAILURE_GUARD_MIN_ANSWERS and failed > FAILURE_GUARD_SHARE * asked:
            raise PipelineError(
                f"{self.id}: {failed} of {asked} answers failed (cut off or unreadable). That "
                "is a budget or server fault, not the model's judgement; the run stops. Check "
                "--max-tokens (a thinking model spends its budget on thinking first) and the "
                "smoke test. Answers so far are cached."
            )

    def _ask(self, user: str) -> list[Reply]:
        replies = []
        budgets = [self.decoding.max_tokens]
        if self.decoding.retry_max_tokens > self.decoding.max_tokens:
            # A retry at the same budget would only repeat a cut-off answer; a run that sets them
            # equal (one generous budget, as the thinking runs do) asks once.
            budgets.append(self.decoding.retry_max_tokens)
        for budget in budgets:
            try:
                reply = self.backend.chat(
                    self.model,
                    self.prompt.system,
                    user,
                    decoding=self.decoding,
                    max_tokens=budget,
                    schema=self.schema,
                    **({"extra": self.request_extra} if self.request_extra else {}),
                )
            except LLMError as exc:
                raise PipelineError(f"{self.id}: {exc}") from exc
            self.stats.prompt_tokens += reply.prompt_tokens
            self.stats.completion_tokens += reply.completion_tokens
            self.stats.backend_seconds += reply.seconds
            replies.append(reply)
            if reply.finish_reason != "length":
                break
        return replies

    def feature_view(self, data: Any) -> None:
        """No named features: the explanation layer reports the pseudo-R² only."""
        return None

    def run_summary(self) -> dict[str, Any]:
        """What this instance did, for the run record: counts, tokens, seconds — never a record."""
        return {"fold_id": getattr(self, "fold_id", None), **self.stats.as_dict()}

    def _say(self, line: str) -> None:
        if self._progress is not None:
            self._progress(line)


def _vector(listed: dict[str, float], label_space: LabelSpace) -> np.ndarray:
    """The listed causes' probabilities, normalised, at their positions; zero elsewhere."""
    out = np.zeros(len(label_space))
    total = sum(listed.values())
    for cause, probability in listed.items():
        out[label_space.index(cause)] = probability / total
    return out


def _hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]
