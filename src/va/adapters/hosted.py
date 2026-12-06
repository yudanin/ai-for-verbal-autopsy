"""The ``hosted-prompt`` component kind: P6.2.2, one hosted model reading the raw questionnaire and
the narrative, with the user's own key.

Everything the evaluated run fixed is fixed here: the provider and model, the request extras
(adaptive thinking and the effort level), the decoding, the prompt file, the answer schema, and
the verbalisation rule the run chose for its final model. The prompt and the raw-answers codebook
are files in the package (hashed with it); on load the prompt's, the schema's and the rule's hashes
are recomputed from them and must equal the run's. Any other model is refused.

Each record's message is built exactly as P6.2.2 built it (``DataLevelFusion._predict_rule``):
the demographics line, the raw questionnaire under the chosen rule, the narrative.

**A failed call gives no result (D8).** The record gets no probabilities, an error message, and the
error the service returned (its status, type and message, and the request id); there is no
fallback. A cut-off answer is retried once only when the run's retry budget is larger. Before any
record is sent, the key is checked with a request that carries no record (the list of models the
key may use). A refused key (401 or 403), there or later, stops the run: every record says
:data:`KEY_REFUSED`, and nothing more is sent. The key is passed in, used for the requests only,
and never written anywhere.

**Live or batch (D7).** Small files are asked live; large ones through the provider's batch API,
at half the price, where an answer can take up to a day (most within an hour).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from va.package import Component, Package, PackageError, register_adapter

KIND = "hosted-prompt"
ADAPTER_VERSION = 1
PROVIDERS = ("anthropic",)
#: From this many records up, the run uses the batch API unless the caller says otherwise.
BATCH_FROM = 100
LIVE_CONCURRENCY = 4
BATCH_CONCURRENCY = 1000
_KEYS = {
    "adapter_version",
    "pipeline",
    "pipeline_version",
    "config_hash",
    "provider",
    "model",
    "effort",
    "request_extra",
    "decoding",
    "prompt_file",
    "prompt_version",
    "prompt_hash",
    "schema_hash",
    "codebook_file",
    "rule",
    "verbaliser_hash",
}


def _fail(component: Component, message: str) -> PackageError:
    return PackageError(f"component {component.id!r} ({KIND}): {message}")


def write_p6_2_2(
    config: Mapping[str, Any],
    rule: str,
    *,
    config_hash: str,
    prompt: Path,
    codebook: Path,
    folder: Path,
    component_id: str,
) -> Component:
    """The component for a stored P6.2.2 run: its ``config`` (from its selection log), the rule
    its final model chose, and copies of its prompt and raw codebook."""
    from va.pipelines.p6_2_fusion import RawDataLevelFusion

    directory = folder / component_id
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    prompt_file, codebook_file = f"{component_id}/prompt.txt", f"{component_id}/raw_codebook.csv"
    shutil.copyfile(prompt, folder / prompt_file)
    shutil.copyfile(codebook, folder / codebook_file)
    for name in (prompt_file, codebook_file):
        (folder / name).chmod(0o600)
    rules = {r["rule"]: r["hash"] for r in config["verbalisation"]["rules"]}
    if rule not in rules:
        raise PackageError(f"the run has no verbalisation rule {rule!r}")
    effort = config["request_extra"].get("output_config", {}).get("effort")
    return Component(
        id=component_id,
        kind=KIND,
        files={prompt_file: "", codebook_file: ""},
        settings={
            "adapter_version": ADAPTER_VERSION,
            "pipeline": config["pipeline"],
            "pipeline_version": RawDataLevelFusion.version,
            "config_hash": config_hash,
            "provider": "anthropic",
            "model": config["model"],
            "effort": effort,
            "request_extra": dict(config["request_extra"]),
            "decoding": dict(config["decoding"]),
            "prompt_file": prompt_file,
            "prompt_version": config["prompt"]["version"],
            "prompt_hash": config["prompt"]["hash"],
            "schema_hash": config["schema_hash"],
            "codebook_file": codebook_file,
            "rule": rule,
            "verbaliser_hash": rules[rule],
        },
        reads=("main", "raw"),
    )


@dataclass(frozen=True)
class Frozen:
    """What a component fixes, rebuilt from its files: the prompt, schema and verbaliser."""

    prompt: Any
    schema: dict[str, Any]
    questions: tuple[Any, ...]
    decoding: Any


def _rebuild(package: Package, component: Component) -> Frozen:
    from va.llm import Decoding, answer_schema, load_prompt, schema_hash
    from va.verbalize import RawVerbaliser, read_raw_codebook

    s = component.settings
    prompt = load_prompt(package.path(component, s["prompt_file"]), package.label_space.causes)
    if prompt.hash != s["prompt_hash"]:
        raise _fail(component, f"the prompt's hash is {prompt.hash}, the run's {s['prompt_hash']}")
    schema = answer_schema(package.label_space.causes, prompt.answer_fields)
    if schema_hash(schema) != s["schema_hash"]:
        raise _fail(component, "the answer schema differs from the run's")
    questions = read_raw_codebook(package.path(component, s["codebook_file"]))
    verbaliser = RawVerbaliser(s["rule"], questions, {})
    if verbaliser.hash != s["verbaliser_hash"]:
        raise _fail(component, f"rule {s['rule']} over this codebook differs from the run's")
    return Frozen(prompt, schema, questions, Decoding(**s["decoding"]))


def check(package: Package, component: Component) -> None:
    from va.llm import HOSTED_MODELS, LLMError, model_tag
    from va.pipelines.p6_2_fusion import RawDataLevelFusion

    s = component.settings
    unknown, missing = sorted(set(s) - _KEYS), sorted(_KEYS - set(s))
    if unknown or missing:
        raise _fail(component, f"settings have unknown keys {unknown} or lack {missing}")
    if s["adapter_version"] != ADAPTER_VERSION:
        raise _fail(component, f"made for adapter version {s['adapter_version']}")
    if s["pipeline_version"] != RawDataLevelFusion.version:
        raise _fail(component, f"made by P6.2.2 {s['pipeline_version']}")
    if s["provider"] not in PROVIDERS:
        raise _fail(component, f"provider {s['provider']!r} is not one this tool calls")
    hosted = HOSTED_MODELS.get(model_tag(s["model"]))
    if hosted is None:
        raise _fail(component, f"{s['model']} is not a hosted model this tool knows")
    try:
        extra = hosted.request_extra(s["effort"])
    except LLMError as exc:
        raise _fail(component, str(exc)) from exc
    if extra != s["request_extra"]:
        raise _fail(component, "the request settings differ from the model's at this effort")
    if set(component.files) != {s["prompt_file"], s["codebook_file"]}:
        raise _fail(component, "it lists other files than its prompt and codebook")
    if component.reads != ("main", "raw") or component.uses:
        raise _fail(component, "it reads the main and the raw-answers inputs, and nothing else")
    _rebuild(package, component)


@dataclass
class HostedResult:
    """Each record's probabilities, or no result and the error (D8)."""

    record_ids: tuple[str, ...]
    #: One row per record; a row of NaN where the record has no result.
    probs: np.ndarray
    errors: dict[str, str] = field(default_factory=dict)
    #: The service's answer for each record that got one: what it said, for the results folder.
    answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    batch: bool = False


class _Stop(Exception):
    """The key was refused: nothing more is sent."""


#: What every record says when the service refuses the key.
KEY_REFUSED = (
    "Anthropic did not accept the key: check that it is your Anthropic key, the one that starts "
    "with sk-ant-"
)


def _refused(message: str) -> bool:
    return "(401)" in message or "(403)" in message


def predict(
    package: Package,
    component: Component,
    dataset: Any,
    raw_answers: Mapping[str, Mapping[str, str]],
    *,
    api_key: str | None,
    batch: bool | None = None,
    backend: Any = None,
    progress: Callable[[str], None] = lambda line: None,
) -> HostedResult:
    """Ask the hosted model about every record of ``dataset``; never falls back on failure."""
    from va.llm import AnthropicBackend, LLMError, parse_answer
    from va.pipelines.p5_prompted import _vector
    from va.verbalize import RawVerbaliser, demographics_line, narrative_text

    s = component.settings
    frozen = _rebuild(package, component)
    records = list(dataset.records)
    ids = tuple(r.record_id for r in records)
    verbaliser = RawVerbaliser(s["rule"], frozen.questions, raw_answers)
    verbaliser.check_covers(ids)
    use_batch = len(records) >= BATCH_FROM if batch is None else batch
    if backend is None:
        if not api_key:
            raise _fail(component, "a key for the hosted model is needed")
        backend = AnthropicBackend(api_key, label_space=package.label_space.id, batch=use_batch)
    result = HostedResult(ids, np.full((len(ids), len(package.label_space)), np.nan))
    result.batch = use_batch
    budgets = [frozen.decoding.max_tokens]
    if frozen.decoding.retry_max_tokens > frozen.decoding.max_tokens:
        budgets.append(frozen.decoding.retry_max_tokens)
    stopped: list[str] = []

    # The key, checked before any record is sent (the request carries none).
    check_key = getattr(backend, "models", None)
    if callable(check_key):
        try:
            check_key()
        except LLMError as exc:
            if _refused(str(exc)):
                progress(KEY_REFUSED)
                for rid in ids:
                    result.errors[rid] = f"{KEY_REFUSED} ({exc})"
                return result
            # Anything else (the network, the service): the calls themselves will say.

    def ask(index: int) -> tuple[int, dict[str, Any] | None, str | None]:
        record = records[index]
        if stopped:
            return index, None, f"not asked: {stopped[0]}"
        user = frozen.prompt.fill(
            demographics=demographics_line(
                sex=record.sex, age_years=record.age_years, site=record.site
            ),
            questionnaire=verbaliser.questionnaire_of(record),
            narrative=narrative_text(record.narrative),
        )
        reply = None
        for budget in budgets:
            try:
                reply = backend.chat(
                    s["model"],
                    frozen.prompt.system,
                    user,
                    decoding=frozen.decoding,
                    max_tokens=budget,
                    schema=frozen.schema,
                    extra=s["request_extra"],
                )
            except LLMError as exc:
                message = str(exc)
                if _refused(message):
                    stopped.append(KEY_REFUSED)
                    raise _Stop(f"{KEY_REFUSED} ({message})") from exc
                return index, None, message
            if reply.finish_reason != "length":
                break
        answer = {
            "content": reply.content,
            "finish_reason": reply.finish_reason,
            "model": reply.model,
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
        }
        if reply.finish_reason == "length":
            return index, answer, f"the answer was cut off at {budgets[-1]} tokens"
        listed = parse_answer(reply.content, package.label_space.causes)
        if listed is None:
            return index, answer, "the answer could not be read as a list of causes"
        answer["causes"] = listed
        return index, answer, None

    workers = min(len(records), BATCH_CONCURRENCY if use_batch else LIVE_CONCURRENCY) or 1
    progress(
        f"asking {s['model']} about {len(records)} records ({'batch' if use_batch else 'live'})"
    )
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(ask, i) for i in range(len(records))]
        for future in futures:
            if future.cancelled():  # a refused key stopped the run; marked "not asked" below
                continue
            try:
                index, answer, error = future.result()
            except _Stop as exc:
                for other in futures:
                    other.cancel()
                result.errors.setdefault(ids[futures.index(future)], str(exc))
                continue
            rid = ids[index]
            if answer is not None:
                result.answers[rid] = answer
            if error is None:
                result.probs[index] = _vector(answer["causes"], package.label_space)
            else:
                result.errors[rid] = error
            done += 1
            if done % max(1, len(records) // 10) == 0:
                progress(f"{done} of {len(records)} answered")
    for index, future in enumerate(futures):
        if future.cancelled():
            result.errors.setdefault(ids[index], f"not asked: {KEY_REFUSED}")
    if hasattr(backend, "usage"):
        result.usage = backend.usage()
    return result


register_adapter(KIND, check)
