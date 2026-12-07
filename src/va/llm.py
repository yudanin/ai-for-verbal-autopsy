"""Talking to a prompted language model: the backend, the prompt, the answer schema, the cache.

P5 (and later P6.2) ask a model to read a narrative and return causes with probabilities. This
module holds everything that is not the arm itself:

* :class:`ChatBackend` speaks the OpenAI chat protocol to any server that offers it — vLLM on a
  rented GPU today, another server or a hosted API later — through the standard library, so the
  harness gains no dependency. The address and the key come from the environment
  (:func:`backend_from_env`); the key is never written anywhere by this code.
* :class:`AnthropicBackend` offers the same interface for the P5 card's hosted backend (Claude,
  :data:`HOSTED_MODELS`). It is off unless ``VA_ALLOW_HOSTED_LLM=yes``: whether a hosted model
  may read the narratives is the data owner's ruling, still open
  (``partner-processing-environment``).
* :func:`load_prompt` reads a prompt file with ``[system]`` and ``[user]`` sections and fills its
  placeholders — the cause list from the label space, the redaction tokens the data pack uses —
  so the hash of the filled prompt (:func:`prompt_hash`) covers the exact names the model saw.
* :func:`answer_schema` is the JSON schema the server enforces at decoding time (vLLM's structured
  output), with the label space's causes as an enum: an answer outside the list cannot occur.
* :class:`AnswerCache` keeps every answer outside the repository, keyed by model, revision, prompt
  hash, decoding settings and record id, so a record is asked once per configuration, a
  pre-empted pass resumes, and a repeated pass costs nothing. Answers are record-level data
  (they reason about one death) and never enter the repository or a report.

Decoding is pinned (:class:`Decoding`): temperature 0, seed 0, a token budget, and one retry with
a larger budget when the answer was cut off (docs/decisions.md, ``p5-prompt-v1``).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from va.paths import refuse_inside_repository

#: Environment variables the backend is configured from. The key is read, never printed.
BASE_URL_VAR = "VA_LLM_BASE_URL"
API_KEY_VAR = "VA_LLM_API_KEY"

#: The pinned checkpoint for P5: Mistral's Hugging Face-format copy of Ministral 3 14B Instruct
#: (docs/decisions.md, ``p5-model-pinned``). The revision is the repository commit the pod loads.
DEFAULT_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
DEFAULT_REVISION = "3cea74c1ebaf5ce5f5a2553de470e2ceab825142"


@dataclass(frozen=True)
class ServedModel:
    """One pinned open-weight model the prompted arms may run on (docs/decisions.md,
    ``p5-three-models``). The tag names the arm variant (``P5-<tag>``); the image is the vLLM
    container that serves it; ``request_extra`` goes into every chat request (Gemma 4's thinking
    mode is pinned off this way); ``gated`` means the pod needs a Hugging Face token."""

    tag: str
    model: str
    revision: str
    image: str
    note: str
    request_extra: Mapping[str, Any] = field(default_factory=dict)
    gated: bool = False
    max_model_len: int = 8192
    #: The model can reason privately before it answers (Gemma 4's thinking mode): a run may ask
    #: for it with ``thinking=True``; the server then needs ``reasoning_parser`` so the JSON
    #: schema is enforced on the answer, after the reasoning.
    thinking_switch: bool = False
    reasoning_parser: str | None = None


#: The request fields that switch thinking on or off for a model that has the switch.
def thinking_request_extra(on: bool) -> dict[str, Any]:
    return {"chat_template_kwargs": {"enable_thinking": bool(on)}}


def thinking_mode(request_extra: Mapping[str, Any] | None) -> str | None:
    """``"on"``, ``"off"`` or ``None`` (the model has no switch), read from a run's request
    extras — the one place a run records it. A hosted model's ``thinking`` field (Anthropic's
    form) counts too: adaptive thinking is on."""
    extra = request_extra or {}
    hosted = extra.get("thinking")
    if isinstance(hosted, Mapping):
        return "off" if hosted.get("type") == "disabled" else "on"
    kwargs = extra.get("chat_template_kwargs") or {}
    if "enable_thinking" not in kwargs:
        return None
    return "on" if kwargs["enable_thinking"] else "off"


def effort_of(request_extra: Mapping[str, Any] | None) -> str | None:
    """The effort level a hosted run pinned (``output_config.effort``), or ``None``."""
    output = (request_extra or {}).get("output_config") or {}
    return output.get("effort") if isinstance(output, Mapping) else None


def answer_mode(request_extra: Mapping[str, Any] | None) -> str:
    """The cache's ``mode`` for a run: ``""`` without thinking, ``"thinking"`` for an
    open-weight thinking run (the key every earlier thinking answer was stored under), and
    ``"thinking-<effort>"`` for a hosted run, so answers given at one effort level are never
    read back for another."""
    if thinking_mode(request_extra) != "on":
        return ""
    effort = effort_of(request_extra)
    return f"thinking-{effort}" if effort else "thinking"


#: The three models of the P5 / P6.2 comparison, by tag.
MODELS: dict[str, ServedModel] = {
    "ministral3-14b": ServedModel(
        tag="ministral3-14b",
        model=DEFAULT_MODEL,
        revision=DEFAULT_REVISION,
        image="vllm/vllm-openai:v0.29.0",
        note="the pinned baseline: Mistral's Ministral 3 14B Instruct, Apache 2.0",
    ),
    "medgemma-27b": ServedModel(
        tag="medgemma-27b",
        model="google/medgemma-27b-text-it",
        revision="5b667cf2ddcf064085bc90952edb35a0edbfb79c",
        image="vllm/vllm-openai:v0.29.0",
        note="the knowledge arm: Google's MedGemma 27B (Gemma 3 base) tuned on medical text; "
        "Health AI Developer Foundations terms; public data only",
        gated=True,
    ),
    "gemma4-26b-a4b": ServedModel(
        tag="gemma4-26b-a4b",
        model="google/gemma-4-26B-A4B-it",
        revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        image="vllm/vllm-openai:v0.30.0",
        note="the reasoning arm: Google's Gemma 4 26B mixture of experts (3.8B active), "
        "Apache 2.0; thinking mode off unless a run asks for it",
        request_extra={"chat_template_kwargs": {"enable_thinking": False}},
        thinking_switch=True,
        reasoning_parser="gemma4",
    ),
}
DEFAULT_LLM = "ministral3-14b"


def model_tag(model: str) -> str:
    """The tag of a registered model id, or a safe tag made from the id."""
    for tag, served in MODELS.items():
        if served.model == model:
            return tag
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model.rsplit("/", 1)[-1]).lower()


#: The data pack's canonical redaction tokens (harness_export/README.md, "Narrative tokens").
#: A partner's de-identification tokens are mapped onto the same five, so every model sees one set.
REDACTION_TOKENS = ("[PERSON]", "[HOSPITAL]", "[DOCTOR]", "[PLACE]", "[DATE]")

#: Most causes an answer may list. Chen et al. (2025, LAVA) ask for up to five.
MAX_CAUSES = 5

#: Where answers are cached unless the caller says otherwise: outside every repository.
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "va" / "llm"

#: Attempts at one request on a connection error or a server error, with growing pauses
#: (2, 4, 8, 16, 32 s: about a minute in all, so a short network break does not end a long run).
ATTEMPTS = 6
BACKOFF_SECONDS = 2.0

#: Sent with every request. Hosting proxies (RunPod's is Cloudflare) answer the standard
#: library's default ``Python-urllib/3.x`` agent with 403 before the request reaches vLLM.
USER_AGENT = "va-harness/0.1"


class LLMError(RuntimeError):
    """The backend could not be reached, refused the request, or answered in a shape not ours."""


@dataclass(frozen=True)
class Decoding:
    """The pinned decoding settings. Part of the cache key and of the arm's configuration."""

    temperature: float = 0.0
    seed: int = 0
    max_tokens: int = 1000
    #: The budget of the single retry when the first answer was cut off (``finish_reason``
    #: ``length``). After that the record gets a uniform vector and is counted.
    retry_max_tokens: int = 2000
    #: Nucleus and top-k truncation for sampled decoding (Google's setting for Gemma 4 is
    #: temperature 1.0, top_p 0.95, top_k 64). ``None`` means the server's default, i.e. no
    #: truncation, and leaves the field out of the cache key, so every earlier key is unchanged.
    top_p: float | None = None
    top_k: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


#: The answer's JSON fields when a prompt file names none: v1's written reasoning, the
#: one-sentence rationale, and the causes. ``causes`` is always last and always required.
DEFAULT_ANSWER_FIELDS = ("reasoning", "rationale", "causes")
ANSWER_FIELDS = {"reasoning": {"type": "string"}, "rationale": {"type": "string"}}


@dataclass(frozen=True)
class Prompt:
    """A prompt file, read and filled: the system message, and the user template with
    ``{narrative}`` still to fill."""

    path: str
    version: str
    system: str
    user_template: str
    #: The JSON fields the server enforces, in order (the ``[answer]`` section; v1's default).
    answer_fields: tuple[str, ...] = DEFAULT_ANSWER_FIELDS

    def user(self, narrative: str) -> str:
        return self.user_template.replace("{narrative}", narrative)

    def fill(self, **fields: str) -> str:
        """The user message with every ``{name}`` in the template replaced by ``fields[name]``."""
        text = self.user_template
        for name, value in fields.items():
            text = text.replace("{" + name + "}", value)
        return text

    @property
    def hash(self) -> str:
        return prompt_hash(self.system, self.user_template)


def prompt_hash(system: str, user_template: str) -> str:
    """The hash a run records: over the filled system message and the user template."""
    payload = json.dumps({"system": system, "user": user_template}, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_prompt(
    path: str | Path,
    causes: Sequence[str],
    *,
    redaction_tokens: Sequence[str] = REDACTION_TOKENS,
) -> Prompt:
    """Read a prompt file and fill ``{cause_list}`` and ``{redaction_tokens}``.

    The file has ``[system]`` and ``[user]`` sections and an optional ``[answer]`` section; lines
    starting with ``#`` are notes and are not part of the prompt. The user section must contain
    ``{narrative}`` or ``{questionnaire}`` (each arm checks the fields it needs: P5 the narrative,
    P6.2 both, P3.2 the questionnaire and not the narrative); nothing is filled there at load, so
    no record enters the hash. The version is the file's stem (``p5_v1``).

    ``{cause_list}`` on a line of its own becomes one cause per line (v1); after other text on
    the line it becomes one line, the causes separated by semicolons (LA-VA's form). The
    ``[answer]`` section names the JSON fields the server enforces, in order, from ``reasoning``,
    ``rationale`` and ``causes``; ``causes`` must be last. Without it the fields are v1's three.
    """
    path = Path(path)
    if not path.exists():
        raise LLMError(f"prompt file not found: {path}")
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        header = re.fullmatch(r"\[(system|user|answer)\]", line.strip())
        if header:
            current = header.group(1)
            sections[current] = []
            continue
        if current is not None:
            sections[current].append(line)
    if "system" not in sections or "user" not in sections:
        raise LLMError(f"{path} needs a [system] and a [user] section")
    system = "\n".join(sections["system"]).strip()
    user = "\n".join(sections["user"]).strip()
    if "{narrative}" not in user and "{questionnaire}" not in user:
        raise LLMError(
            f"{path}: the [user] section must contain {{narrative}} or {{questionnaire}}"
        )
    if "{cause_list}" not in system:
        raise LLMError(f"{path}: the [system] section must contain {{cause_list}}")
    tokens = list(redaction_tokens)
    token_text = ", ".join(tokens[:-1]) + f" and {tokens[-1]}" if len(tokens) > 1 else tokens[0]
    inline = any(
        "{cause_list}" in line and line.strip() != "{cause_list}" for line in system.splitlines()
    )
    cause_text = "; ".join(causes) if inline else "\n".join(causes)
    system = system.replace("{cause_list}", cause_text).replace("{redaction_tokens}", token_text)
    fields = DEFAULT_ANSWER_FIELDS
    if "answer" in sections:
        fields = tuple(" ".join(sections["answer"]).split())
        unknown = [f for f in fields if f not in ANSWER_FIELDS and f != "causes"]
        if unknown or not fields or fields[-1] != "causes" or len(set(fields)) != len(fields):
            raise LLMError(
                f"{path}: the [answer] section names the JSON fields in order, from "
                f"{', '.join(ANSWER_FIELDS)} and causes, with causes last; got {fields}"
            )
    return Prompt(
        path=_display_path(path),
        version=path.stem,
        system=system,
        user_template=user,
        answer_fields=fields,
    )


def _display_path(path: Path) -> str:
    """The path as the run records it: relative to the repository when it lies inside it."""
    from va.paths import REPO_ROOT

    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def answer_schema(
    causes: Sequence[str], fields: Sequence[str] = DEFAULT_ANSWER_FIELDS
) -> dict[str, Any]:
    """The JSON schema the server enforces: the prompt's answer fields in order (by default
    reasoning, a one-sentence rationale, and the causes), with one to :data:`MAX_CAUSES` causes
    from the list, each with a probability."""
    return {
        "type": "object",
        "properties": {
            **{name: ANSWER_FIELDS[name] for name in fields if name != "causes"},
            "causes": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_CAUSES,
                "items": {
                    "type": "object",
                    "properties": {
                        "cause": {"type": "string", "enum": list(causes)},
                        "probability": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                    "required": ["cause", "probability"],
                    "additionalProperties": False,
                },
            },
        },
        "required": list(fields),
        "additionalProperties": False,
    }


def schema_hash(schema: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Reply:
    """One answer from the backend, as the arm needs it."""

    content: str
    finish_reason: str | None
    model: str
    system_fingerprint: str | None
    prompt_tokens: int
    completion_tokens: int
    seconds: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


#: ``(url, headers, body, timeout) -> (status, body)``: the one thing the backend needs from HTTP.
Transport = Callable[[str, Mapping[str, str], bytes, float], tuple[int, bytes]]


def _urllib_transport(url: str, headers: Mapping[str, str], body: bytes, timeout: float):
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except http.client.HTTPException as exc:
        # A stream that breaks off mid-answer (IncompleteRead) is a connection error: retried.
        raise OSError(f"{type(exc).__name__}: {exc}") from exc


class _BrokenStream(Exception):
    """A streamed answer that did not arrive whole; the request is sent again."""


def read_stream(raw: bytes) -> dict[str, Any]:
    """A streamed chat completion (server-sent events) put back into the shape of an unstreamed
    one: the content joined, the finish reason, the model, the fingerprint and the usage.

    A stream is whole only when it carries a finish reason and ends with ``[DONE]``; anything
    less is a broken stream, never a short answer."""
    content: list[str] = []
    answer: dict[str, Any] = {}
    finish = None
    done = False
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        try:
            chunk = json.loads(data)
        except ValueError as exc:
            raise _BrokenStream(f"a stream chunk is not JSON: {exc}") from exc
        if chunk.get("error"):
            raise _BrokenStream(f"the stream carries an error: {str(chunk['error'])[:300]}")
        for key in ("model", "system_fingerprint", "usage"):
            if chunk.get(key):
                answer[key] = chunk[key]
        for choice in chunk.get("choices") or []:
            if choice.get("index", 0) != 0:
                continue
            content.append((choice.get("delta") or {}).get("content") or "")
            finish = choice.get("finish_reason") or finish
    if not done or finish is None:
        raise _BrokenStream("the stream ended before the answer did")
    answer["choices"] = [{"message": {"content": "".join(content)}, "finish_reason": finish}]
    return answer


class ChatBackend:
    """An OpenAI-compatible chat server, spoken to with the standard library.

    Retries connection errors and 5xx answers :data:`ATTEMPTS` times with a growing pause; a 4xx
    answer is the caller's mistake and is raised at once, with the server's message and never
    the key.

    With ``stream`` the answer is asked for as a stream and joined here. The request and the
    answer are the same; only the transport differs. A proxy in front of the server (RunPod's)
    drops a request that stays silent for about 100 seconds, which a long answer does when many
    requests share the GPU; a stream is never silent. A stream that breaks off is sent again.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        *,
        timeout: float = 180.0,
        transport: Transport = _urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        stream: bool = False,
    ) -> None:
        if not base_url:
            raise LLMError(f"no backend address; set {BASE_URL_VAR}")
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.timeout = timeout
        self.stream = stream
        self._transport = transport
        self._sleep = sleep

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _post(
        self,
        path: str,
        payload: Mapping[str, Any],
        parse: Callable[[bytes], dict[str, Any]] = lambda raw: json.loads(raw.decode("utf-8")),
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}{path}"
        last = "no attempt made"
        for attempt in range(ATTEMPTS):
            try:
                status, raw = self._transport(url, self._headers(), body, self.timeout)
            except OSError as exc:
                last = f"{type(exc).__name__}: {exc}"
                self._sleep(BACKOFF_SECONDS * (2**attempt))
                continue
            if 200 <= status < 300:
                try:
                    return parse(raw)
                except _BrokenStream as exc:
                    last = f"broken stream: {exc}"
                    self._sleep(BACKOFF_SECONDS * (2**attempt))
                    continue
                except ValueError as exc:
                    raise LLMError(
                        f"the backend answered {status} with something not JSON: {exc}"
                    ) from exc
            text = raw.decode("utf-8", errors="replace")[:500]
            if 400 <= status < 500:
                raise LLMError(f"the backend refused the request ({status}): {text}")
            last = f"HTTP {status}: {text}"
            self._sleep(BACKOFF_SECONDS * (2**attempt))
        raise LLMError(f"the backend did not answer after {ATTEMPTS} attempts; last: {last}")

    def models(self) -> list[str]:
        """The model ids the server offers (``GET /models``, sent as an empty POST-free call)."""
        # A GET through the same transport: an empty body on the models endpoint is answered by
        # vLLM the same way, and keeping one code path keeps one retry policy.
        request = urllib.request.Request(
            f"{self.base_url}/models", headers=self._headers(), method="GET"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise LLMError(f"the backend refused the models request ({exc.code})") from exc
        except OSError as exc:
            raise LLMError(
                f"the backend could not be reached: {type(exc).__name__}: {exc}"
            ) from exc
        return [item.get("id", "") for item in payload.get("data", [])]

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        *,
        decoding: Decoding,
        max_tokens: int | None = None,
        schema: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Reply:
        """One chat completion, with the schema enforced by the server when one is given.
        ``extra`` are request fields a model needs (Gemma 4's thinking switch)."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": decoding.temperature,
            "seed": decoding.seed,
            "max_tokens": decoding.max_tokens if max_tokens is None else max_tokens,
        }
        if decoding.top_p is not None:
            payload["top_p"] = decoding.top_p
        if decoding.top_k is not None:
            payload["top_k"] = decoding.top_k
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "va_answer", "schema": dict(schema), "strict": True},
            }
        if extra:
            payload.update(extra)
        started = time.perf_counter()
        if self.stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
            answer = self._post("/chat/completions", payload, parse=read_stream)
        else:
            answer = self._post("/chat/completions", payload)
        seconds = time.perf_counter() - started
        try:
            choice = answer["choices"][0]
            content = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"the backend's answer has no message: {exc}") from exc
        usage = answer.get("usage") or {}
        return Reply(
            content=content,
            finish_reason=choice.get("finish_reason"),
            model=str(answer.get("model", model)),
            system_fingerprint=answer.get("system_fingerprint"),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            seconds=seconds,
        )


class CacheOnlyBackend:
    """A backend that answers nothing: for re-running an arm from its cached answers alone.

    A record whose answer is not cached raises, so a cache-only run can never silently ask a
    server — or silently fall back to the uniform vector."""

    base_url = "cache-only"

    def __init__(self, models: Sequence[str]) -> None:
        self._models = list(models)

    def models(self) -> list[str]:
        return list(self._models)

    def chat(self, model: str, system: str, user: str, **kwargs: Any) -> Reply:
        raise LLMError(
            "cache-only run: this record's answer is not in the cache (model "
            f"{model}); run against the server first"
        )


def backend_from_env(environ: Mapping[str, str] | None = None, **kwargs: Any) -> ChatBackend:
    """The backend the environment names, streaming its answers (see :class:`ChatBackend`).
    Fails clearly when the address is missing."""
    env = os.environ if environ is None else environ
    base_url = env.get(BASE_URL_VAR, "")
    if not base_url:
        raise LLMError(
            f"{BASE_URL_VAR} is not set; it names the model server (for example "
            "https://<pod>-8000.proxy.runpod.net/v1), and "
            f"{API_KEY_VAR} its key. See docs/running.md."
        )
    kwargs.setdefault("stream", True)
    return ChatBackend(base_url, env.get(API_KEY_VAR) or None, **kwargs)


# -- hosted models: Anthropic's Claude, behind the same interface ------------------------------

#: Hosted processing of a label space that is not public waits on the data owner's ruling
#: (``partner-processing-environment``); this variable, set to ``yes``, is the switch for that day.
#: Public label spaces (:data:`va.folds.PUBLIC_LABEL_SPACES`) need no switch
#: (``hosted-llm-phmrc``, 2026-10-08).
ALLOW_HOSTED_VAR = "VA_ALLOW_HOSTED_LLM"
ANTHROPIC_KEY_VAR = "ANTHROPIC_API_KEY"
ANTHROPIC_BASE_URL_VAR = "VA_ANTHROPIC_BASE_URL"
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
#: The Messages API version header every request carries.
ANTHROPIC_VERSION = "2023-06-01"

#: JSON-schema keywords Anthropic's structured outputs do not accept. They are removed from the
#: schema the server enforces; :func:`parse_answer` still checks the probabilities, and the arm
#: keeps the hash of the full schema, so the configuration is the same one P5 pre-registered.
UNSUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "minItems",
        "maxItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "multipleOf",
    }
)

#: The effort levels the Messages API accepts (``output_config.effort``).
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

#: Attempts for one hosted request (connection errors, 429, 5xx), and the longest single wait.
#: A rate-limited hosted run waits rather than stops: a stop throws away nothing (the cache
#: keeps every answer) but needs someone to restart it.
HOSTED_ATTEMPTS = 10
HOSTED_MAX_WAIT_SECONDS = 120.0

#: Prompt-cache price multipliers on the input price (Anthropic's pricing page, 2026-10-08):
#: a 5-minute cache write costs 1.25x, a 1-hour write 2x; a read costs the model's own share.
#: The Batch API halves everything.
CACHE_WRITE_5M = 1.25
CACHE_WRITE_1H = 2.0
BATCH_DISCOUNT = 0.5


@dataclass(frozen=True)
class HostedModel:
    """One hosted model the prompted arms may run on.

    There is no checkpoint to pin: the API model id is the pin (``revision`` stays ``None``;
    every Claude id from the 4.6 generation on is a fixed snapshot). These models think before
    every answer and cannot be told not to, and the thinking counts against ``max_tokens``, so
    each carries its own budget, and its effort level is pinned explicitly (``default_effort``
    is the API's own default, written down). ``fixed_sampling``: the model accepts no sampling
    settings but the default (temperature 1.0, no top-p or top-k), so a run on it must say
    ``--temperature 1`` and is not greedy. Prices are US dollars per million tokens."""

    tag: str
    model: str
    provider: str
    note: str
    default_effort: str
    max_tokens: int
    input_price: float
    output_price: float
    cache_read_share: float
    fixed_sampling: bool = True
    revision: str | None = None
    #: Thinking is always on; there is no switch to turn it off.
    thinking_switch: bool = False

    def request_extra(self, effort: str | None = None) -> dict[str, Any]:
        """What every request on this model carries: adaptive thinking, said out loud, and the
        effort level. Both enter the arm's configuration hash and the cache key."""
        level = self.default_effort if effort is None else effort
        if level not in EFFORT_LEVELS:
            raise LLMError(f"effort must be one of {', '.join(EFFORT_LEVELS)}; got {level!r}")
        return {"thinking": {"type": "adaptive"}, "output_config": {"effort": level}}


#: The hosted models of the P5 card's "hosted" backend, by tag. Budgets: thinking plus the
#: answer; a run pays only for what the model writes.
HOSTED_MODELS: dict[str, HostedModel] = {
    "claude-opus-5-5": HostedModel(
        tag="claude-opus-5-5",
        model="claude-opus-5-5",
        provider="anthropic",
        note="the hosted arm: Anthropic's Claude Opus 5.5 (adaptive thinking, always on)",
        default_effort="medium",
        max_tokens=16000,
        input_price=4.0,
        output_price=20.0,
        cache_read_share=0.05,
    ),
    "claude-fable-5-1": HostedModel(
        tag="claude-fable-5-1",
        model="claude-fable-5-1",
        provider="anthropic",
        note="the hosted alternative: Anthropic's Claude Fable 5.1 (adaptive thinking, always on)",
        default_effort="high",
        max_tokens=32000,
        input_price=10.0,
        output_price=50.0,
        cache_read_share=0.025,
    ),
}


def hosted_model(model: str) -> HostedModel | None:
    """The registered hosted model with this API id, or ``None``."""
    return next((m for m in HOSTED_MODELS.values() if m.model == model), None)


def hosted_allowed(environ: Mapping[str, str] | None = None) -> bool:
    """Whether the switch for label spaces that are not public is on."""
    env = os.environ if environ is None else environ
    return env.get(ALLOW_HOSTED_VAR, "").strip().lower() == "yes"


def anthropic_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """The answer schema as Anthropic's structured outputs accept it: the keywords in
    :data:`UNSUPPORTED_SCHEMA_KEYWORDS` removed, everything else (the cause enum, the required
    fields, ``additionalProperties: false``) kept."""

    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k not in UNSUPPORTED_SCHEMA_KEYWORDS}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    return strip(dict(schema))


#: Anthropic's stop reasons in the vocabulary the arm reads: ``length`` is a cut-off answer.
STOP_REASONS = {"end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop"}

#: ``(method, url, headers, body or None, timeout) -> (status, body)`` or
#: ``(status, body, response headers)``; the headers carry ``retry-after``.
MethodTransport = Callable[[str, str, Mapping[str, str], bytes | None, float], tuple[Any, ...]]


def _urllib_method_transport(
    method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
):
    request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), dict(response.headers.items())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers.items()) if exc.headers else {}
    except http.client.HTTPException as exc:
        raise OSError(f"{type(exc).__name__}: {exc}") from exc


def _retry_after(headers: Mapping[str, str]) -> float | None:
    for name, value in headers.items():
        if name.lower() == "retry-after":
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                return None
    return None


class AnthropicBackend:
    """Anthropic's Messages API, behind the interface :class:`ChatBackend` offers the arms:
    ``models()``, and ``chat()`` returning a :class:`Reply`. Standard library only.

    **Which records may go.** ``chat()`` sends a record only for a public label space
    (:data:`va.folds.PUBLIC_LABEL_SPACES`, ``hosted-llm-phmrc``), or for any label space once
    ``allow_hosted`` is set (:data:`ALLOW_HOSTED_VAR`, for after the data owner's ruling). A
    backend made without a label space sends nothing. ``models()`` sends no record and needs only
    the key.

    **Decoding.** The pinned decoding is honoured or refused, never changed in silence: a model
    with fixed sampling refuses any temperature but 1.0, and any top-p or top-k. There is no
    seed. The arm's request extras (adaptive thinking and the effort level) are merged key by
    key: ``output_config`` holds both the answer format and the effort, and no extra may replace
    the format or a core field.

    **Cost.** The system message, the same for every record, is marked for the prompt cache.
    :meth:`usage` tallies the tokens and an estimated price. With ``batch=True`` every request
    goes through the Message Batches API (half price; most batches end within an hour):
    requests made at the same time from the arm's threads are collected into one batch, and with
    a ``journal`` a restarted run collects the batches an earlier run left out (:class:`_Batcher`).

    **Retries.** Connection errors, 429 and 5xx answers are retried :data:`HOSTED_ATTEMPTS`
    times, waiting as long as the server's ``retry-after`` asks (at most
    :data:`HOSTED_MAX_WAIT_SECONDS` a time); any other 4xx fails at once, without the key.
    """

    provider = "anthropic"

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str = ANTHROPIC_BASE_URL,
        allow_hosted: bool = False,
        label_space: str | None = None,
        batch: bool = False,
        timeout: float = 600.0,
        transport: MethodTransport = _urllib_method_transport,
        sleep: Callable[[float], None] = time.sleep,
        fixed_sampling: Callable[[str], bool] | None = None,
        attempts: int = HOSTED_ATTEMPTS,
        poll_seconds: float = 30.0,
        batch_wait_seconds: float = 5.0,
        notify: Callable[[str], None] | None = None,
        journal: str | Path | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.allow_hosted = allow_hosted
        self.label_space = label_space
        self.batch = batch
        self.timeout = timeout
        self._transport = transport
        self._sleep = sleep
        self._fixed_sampling = fixed_sampling or _fixed_sampling
        self.attempts = attempts
        self._notify = notify
        self._lock = threading.Lock()
        self._usage: dict[str, dict[str, int]] = {}
        self._batcher = (
            _Batcher(
                self, poll_seconds=poll_seconds, wait_seconds=batch_wait_seconds, journal=journal
            )
            if batch
            else None
        )

    # -- the gate ---------------------------------------------------------------

    def _require_key(self) -> None:
        if not self._api_key:
            raise LLMError(f"no key for the hosted backend; set {ANTHROPIC_KEY_VAR}")

    def _require_allowed(self) -> None:
        from va.folds import PUBLIC_LABEL_SPACES

        if not (self.allow_hosted or self.label_space in PUBLIC_LABEL_SPACES):
            raise LLMError(
                f"hosted models may read records of a public label space only "
                f"({', '.join(sorted(PUBLIC_LABEL_SPACES))}; docs/decisions.md, "
                f"hosted-llm-phmrc); {self.label_space or 'no label space'} is not one. Other "
                f"data waits on the data owner's ruling (partner-processing-environment); set "
                f"{ALLOW_HOSTED_VAR}=yes only once it allows it."
            )
        self._require_key()

    # -- transport --------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "content-type": "application/json",
            "anthropic-version": ANTHROPIC_VERSION,
            "x-api-key": self._api_key or "",
            "user-agent": USER_AGENT,
        }

    def _send_url(self, method: str, url: str, payload: Mapping[str, Any] | None) -> bytes:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        last = "no attempt made"
        for attempt in range(self.attempts):
            wait = min(BACKOFF_SECONDS * (2**attempt), HOSTED_MAX_WAIT_SECONDS)
            try:
                result = self._transport(method, url, self._headers(), body, self.timeout)
            except OSError as exc:
                last = f"{type(exc).__name__}: {exc}"
                self._sleep(wait)
                continue
            status, raw = result[0], result[1]
            headers = result[2] if len(result) > 2 else {}
            if 200 <= status < 300:
                return raw
            text = raw.decode("utf-8", errors="replace")[:500]
            # The server's id for the request, so a failure can be traced with the provider.
            request_id = next(
                (v for k, v in dict(headers).items() if k.lower() == "request-id"), None
            )
            if request_id:
                text += f" (request id {request_id})"
            # 429 (rate limit) and 529 (overloaded) pass; other 4xx are the caller's mistake.
            if 400 <= status < 500 and status != 429:
                raise LLMError(f"the hosted backend refused the request ({status}): {text}")
            last = f"HTTP {status}: {text}"
            asked = _retry_after(headers)
            if asked is not None:
                wait = min(max(asked, wait), HOSTED_MAX_WAIT_SECONDS)
            self._sleep(wait)
        raise LLMError(
            f"the hosted backend did not answer after {self.attempts} attempts; last: {last}"
        )

    def _send(self, method: str, path: str, payload: Mapping[str, Any] | None) -> dict[str, Any]:
        raw = self._send_url(method, f"{self.base_url}{path}", payload)
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            raise LLMError(f"the hosted backend answered with something not JSON: {exc}") from exc

    # -- the interface ----------------------------------------------------------

    def models(self) -> list[str]:
        """The model ids the API offers this key (``GET /models``). Sends no record."""
        self._require_key()
        payload = self._send("GET", "/models?limit=1000", None)
        return [item.get("id", "") for item in payload.get("data", [])]

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        *,
        decoding: Decoding,
        max_tokens: int | None = None,
        schema: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Reply:
        self._require_allowed()
        params, fingerprint = self._params(
            model,
            system,
            user,
            decoding=decoding,
            max_tokens=max_tokens,
            schema=schema,
            extra=extra,
        )
        started = time.perf_counter()
        if self._batcher is not None:
            answer = self._batcher.ask(params)
        else:
            answer = self._send("POST", "/messages", params)
        seconds = time.perf_counter() - started
        return self._reply(answer, model, fingerprint, seconds)

    def _params(
        self,
        model: str,
        system: str,
        user: str,
        *,
        decoding: Decoding,
        max_tokens: int | None,
        schema: Mapping[str, Any] | None,
        extra: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], str]:
        # The system message is the same for every record: cache it. A batch can take longer
        # than five minutes, so it asks for the one-hour cache.
        cache_control: dict[str, Any] = {"type": "ephemeral"}
        if self.batch:
            cache_control["ttl"] = "1h"
        payload: dict[str, Any] = {
            "model": model,
            "system": [{"type": "text", "text": system, "cache_control": cache_control}],
            "messages": [{"role": "user", "content": user}],
            "max_tokens": decoding.max_tokens if max_tokens is None else max_tokens,
        }
        if self._fixed_sampling(model):
            sampled = decoding.top_p is not None or decoding.top_k is not None
            if decoding.temperature != 1.0 or sampled:
                raise LLMError(
                    f"{model} accepts no sampling settings but the default: run it with "
                    "--temperature 1 and no --top-p or --top-k (it cannot be greedy, and the "
                    "Messages API has no seed)"
                )
        else:
            payload["temperature"] = decoding.temperature
            if decoding.top_p is not None:
                payload["top_p"] = decoding.top_p
            if decoding.top_k is not None:
                payload["top_k"] = decoding.top_k
        fingerprint = f"anthropic-{ANTHROPIC_VERSION}"
        output_config: dict[str, Any] = {}
        if schema is not None:
            sent = anthropic_schema(schema)
            output_config["format"] = {"type": "json_schema", "schema": sent}
            fingerprint += f"-schema-{schema_hash(sent)}"
        for key, value in (extra or {}).items():
            if key == "output_config":
                if not isinstance(value, Mapping) or "format" in value:
                    raise LLMError("a request extra may not replace the answer format")
                output_config.update(value)
            elif key in payload or key in ("temperature", "top_p", "top_k"):
                raise LLMError(f"a request extra may not replace {key!r}")
            else:
                payload[key] = value
        if output_config:
            payload["output_config"] = output_config
        return payload, fingerprint

    def _reply(
        self, answer: Mapping[str, Any], model: str, fingerprint: str, seconds: float
    ) -> Reply:
        blocks = answer.get("content")
        if not isinstance(blocks, list):
            raise LLMError("the hosted backend's answer has no content")
        # Only the text blocks are the answer; thinking blocks are the model's private
        # reasoning and are not parsed.
        content = "".join(
            block.get("text", "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
        stop = answer.get("stop_reason")
        usage = answer.get("usage") or {}
        served = str(answer.get("model", model))
        self._count(served, usage)
        prompt_tokens = sum(
            int(usage.get(k) or 0)
            for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        return Reply(
            content=content,
            finish_reason=STOP_REASONS.get(stop, stop),
            model=served,
            system_fingerprint=fingerprint,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(usage.get("output_tokens") or 0),
            seconds=seconds,
        )

    # -- cost -------------------------------------------------------------------

    def _count(self, model: str, usage: Mapping[str, Any]) -> None:
        with self._lock:
            tally = self._usage.setdefault(
                model,
                {"requests": 0, "input": 0, "cache_write": 0, "cache_read": 0, "output": 0},
            )
            tally["requests"] += 1
            tally["input"] += int(usage.get("input_tokens") or 0)
            tally["cache_write"] += int(usage.get("cache_creation_input_tokens") or 0)
            tally["cache_read"] += int(usage.get("cache_read_input_tokens") or 0)
            tally["output"] += int(usage.get("output_tokens") or 0)

    def usage(self) -> dict[str, Any]:
        """Tokens by model, and the estimated price in US dollars (``None`` for a model whose
        prices are not registered). Answers read from the harness's own cache cost nothing and
        are not counted."""
        with self._lock:
            tallies = {model: dict(t) for model, t in self._usage.items()}
        total: float | None = 0.0
        by_model = {}
        for model, t in tallies.items():
            price = _estimated_usd(model, t, batch=self.batch)
            by_model[model] = {**t, "estimated_usd": price}
            total = None if price is None or total is None else total + price
        return {
            "batch": self.batch,
            "models": by_model,
            "estimated_usd": None if total is None else round(total, 2),
            "prices_as_of": "2026-10-08",
        }

    def notify(self, line: str) -> None:
        if self._notify is not None:
            self._notify(line)


def _estimated_usd(model: str, tally: Mapping[str, int], *, batch: bool) -> float | None:
    hosted = hosted_model(model)
    if hosted is None:
        return None
    per = 1e-6
    write = CACHE_WRITE_1H if batch else CACHE_WRITE_5M
    usd = (
        tally["input"] * hosted.input_price
        + tally["cache_write"] * hosted.input_price * write
        + tally["cache_read"] * hosted.input_price * hosted.cache_read_share
        + tally["output"] * hosted.output_price
    ) * per
    if batch:
        usd *= BATCH_DISCOUNT
    return round(usd, 4)


class _Batcher:
    """Collects the requests the arm's threads make at the same time into one Message Batch,
    sends it, waits for it to end and hands each thread its answer.

    A thread calls :meth:`ask` and blocks. A worker thread sends what has gathered once no new
    request has arrived for ``wait_seconds`` (or 100,000 requests are waiting, the API's
    limit), polls every ``poll_seconds`` until the batch has ended, and reads the results. A
    request that errored or expired inside the batch goes into the next batch once more; a
    second failure fails that request with :class:`LLMError`, which stops the arm.

    **Resuming.** With a ``journal`` file, every batch sent is written down (its id and its
    requests' ids) and so is every batch collected. A request's id is the hash of its content
    (and how many times this process has sent the same content), so a run restarted while a
    batch was still out finds that batch and collects its answers instead of paying for them
    again. A batch already collected is never reused: its answers are in the answer cache, and
    a request asked again on purpose (the repeatability check) must get a new answer."""

    MAX_REQUESTS = 100_000
    #: Attempts for one request across batches.
    TRIES = 2

    def __init__(
        self,
        backend: AnthropicBackend,
        *,
        poll_seconds: float,
        wait_seconds: float,
        journal: str | Path | None = None,
    ):
        self.backend = backend
        self.poll_seconds = poll_seconds
        self.wait_seconds = wait_seconds
        self.journal = Path(journal) if journal else None
        self._cond = threading.Condition()
        self._pending: list[_BatchItem] = []
        self._resumes: dict[str, list[_BatchItem]] = {}
        self._last_added = 0.0
        self._worker: threading.Thread | None = None
        self._batches = 0
        self._seen: dict[str, int] = {}
        #: Request id -> batch id, for batches an earlier run sent and never collected.
        self._open: dict[str, str] = {}
        #: Batch id -> its results, for the batches this process has collected.
        self._collected: dict[str, dict[str, Mapping[str, Any]]] = {}
        self._load_journal()

    # -- the journal ------------------------------------------------------------

    def _load_journal(self) -> None:
        if self.journal is None or not self.journal.exists():
            return
        submitted: dict[str, list[str]] = {}
        collected: set[str] = set()
        for line in self.journal.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "submitted" in row:
                submitted[row["submitted"]] = list(row.get("custom_ids") or [])
            elif "collected" in row:
                collected.add(row["collected"])
        for batch_id, custom_ids in submitted.items():
            if batch_id not in collected:
                for custom_id in custom_ids:
                    self._open[custom_id] = batch_id

    def _write(self, row: Mapping[str, Any]) -> None:
        if self.journal is None:
            return
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _custom_id(self, params: Mapping[str, Any]) -> str:
        """The request's id: its content's hash and how often this process sent that content
        (the API needs ids unique within a batch, of at most 64 characters)."""
        digest = request_digest(params)
        n = self._seen.get(digest, 0)
        self._seen[digest] = n + 1
        return f"{digest}-{n}"

    # -- asking -----------------------------------------------------------------

    def ask(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._cond:
            item = _BatchItem(custom_id=self._custom_id(params), params=params)
            batch_id = self._open.get(item.custom_id)
            done = self._collected.get(batch_id) if batch_id is not None else None
            if done is not None and _succeeded(done.get(item.custom_id)):
                item.succeed(dict(done[item.custom_id]["message"]))
            elif batch_id is not None and done is None:
                self._resumes.setdefault(batch_id, []).append(item)
            else:
                self._pending.append(item)
            if not item.done.is_set():
                self._last_added = time.monotonic()
                # The worker clears this under the same lock when it finds nothing left, so a
                # request added at that moment always gets a worker.
                if self._worker is None:
                    self._worker = threading.Thread(target=self._loop, daemon=True)
                    self._worker.start()
                self._cond.notify_all()
        item.done.wait()
        if item.error is not None:
            raise item.error
        assert item.message is not None
        return item.message

    def _take(self) -> tuple[str, str | None, list[_BatchItem]] | None:
        with self._cond:
            while True:
                if not self._pending and not self._resumes:
                    self._worker = None
                    return None
                quiet = time.monotonic() - self._last_added
                if quiet >= self.wait_seconds or len(self._pending) >= self.MAX_REQUESTS:
                    if self._resumes:
                        batch_id, items = self._resumes.popitem()
                        return "resume", batch_id, items
                    taken = self._pending[: self.MAX_REQUESTS]
                    self._pending = self._pending[self.MAX_REQUESTS :]
                    return "new", None, taken
                self._cond.wait(timeout=self.wait_seconds - quiet)

    def _loop(self) -> None:
        while True:
            taken = self._take()
            if taken is None:
                return
            kind, batch_id, items = taken
            try:
                if kind == "resume":
                    assert batch_id is not None
                    retry = self._resume(batch_id, items)
                else:
                    retry = self._run(items)
            except LLMError as exc:
                for item in items:
                    item.fail(exc)
                continue
            except Exception as exc:  # noqa: BLE001 - a worker must never leave a thread waiting
                for item in items:
                    item.fail(LLMError(f"the batch failed: {type(exc).__name__}: {exc}"))
                continue
            if retry:
                with self._cond:
                    self._pending.extend(retry)
                    self._last_added = time.monotonic() - self.wait_seconds

    # -- one batch --------------------------------------------------------------

    def _run(self, items: list[_BatchItem]) -> list[_BatchItem]:
        backend = self.backend
        requests = [{"custom_id": i.custom_id, "params": i.params} for i in items]
        status = backend._send("POST", "/messages/batches", {"requests": requests})
        self._batches += 1
        batch_id = str(status.get("id"))
        self._write({"submitted": batch_id, "custom_ids": [i.custom_id for i in items]})
        backend.notify(f"hosted batch {batch_id}: {len(items)} requests sent; waiting")
        results = self._collect(batch_id, status)
        return self._hand_out(results, items)

    def _resume(self, batch_id: str, items: list[_BatchItem]) -> list[_BatchItem]:
        """Collect a batch an earlier run sent; what it lacks is sent anew."""
        backend = self.backend
        backend.notify(
            f"hosted batch {batch_id}: {len(items)} requests were sent by an earlier run; "
            "collecting them instead of sending them again"
        )
        try:
            results = self._collect(batch_id, None)
        except LLMError as exc:
            # The batch is gone (expired results, another key): send its requests again.
            backend.notify(f"hosted batch {batch_id} cannot be collected ({exc}); sending anew")
            results = {}
            with self._cond:
                self._collected[batch_id] = results
            self._write({"collected": batch_id})
        retry = []
        for item in items:
            result = results.get(item.custom_id)
            if _succeeded(result):
                item.succeed(dict(result["message"]))
            else:
                retry.append(item)
        return retry

    def _collect(
        self, batch_id: str, status: Mapping[str, Any] | None
    ) -> dict[str, Mapping[str, Any]]:
        backend = self.backend
        if status is None:
            status = backend._send("GET", f"/messages/batches/{batch_id}", None)
        while status.get("processing_status") != "ended":
            backend._sleep(self.poll_seconds)
            status = backend._send("GET", f"/messages/batches/{batch_id}", None)
        url = status.get("results_url")
        if not url:
            raise LLMError(f"batch {batch_id} ended without a results_url")
        raw = backend._send_url("GET", url, None).decode("utf-8")
        results: dict[str, Mapping[str, Any]] = {}
        for line in raw.splitlines():
            if line.strip():
                row = json.loads(line)
                results[row.get("custom_id", "")] = row.get("result") or {}
        counts = status.get("request_counts") or {}
        backend.notify(
            f"hosted batch {batch_id} ended: "
            + ", ".join(f"{k} {v}" for k, v in counts.items() if v)
        )
        with self._cond:
            self._collected[batch_id] = results
        self._write({"collected": batch_id})
        return results

    def _hand_out(
        self, results: Mapping[str, Mapping[str, Any]], items: list[_BatchItem]
    ) -> list[_BatchItem]:
        retry = []
        for item in items:
            result = results.get(item.custom_id, {})
            kind = result.get("type")
            if _succeeded(result):
                item.succeed(dict(result["message"]))
                continue
            item.tries += 1
            detail = json.dumps(result.get("error") or {})[:300]
            if item.tries < self.TRIES and kind in ("errored", "expired", "canceled", None):
                retry.append(item)
            else:
                item.fail(LLMError(f"a batched request {kind or 'went missing'}: {detail}"))
        return retry


def request_digest(params: Mapping[str, Any]) -> str:
    """The hash that names a batched request by its content (48 hex characters)."""
    payload = json.dumps(params, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:48]


def _succeeded(result: Mapping[str, Any] | None) -> bool:
    return bool(
        result and result.get("type") == "succeeded" and isinstance(result.get("message"), Mapping)
    )


@dataclass
class _BatchItem:
    custom_id: str
    params: dict[str, Any]
    tries: int = 0
    message: dict[str, Any] | None = None
    error: LLMError | None = None
    done: threading.Event = field(default_factory=threading.Event)

    def succeed(self, message: dict[str, Any]) -> None:
        self.message = message
        self.done.set()

    def fail(self, error: LLMError) -> None:
        self.error = error
        self.done.set()


def _fixed_sampling(model: str) -> bool:
    """Whether a model accepts only the default sampling settings: the registry says for the
    models it knows; an unknown Claude id is assumed fixed, which refuses rather than sends."""
    hosted = hosted_model(model)
    return hosted.fixed_sampling if hosted is not None else True


def anthropic_backend_from_env(
    environ: Mapping[str, str] | None = None, **kwargs: Any
) -> AnthropicBackend:
    """The hosted backend the environment configures: the key from :data:`ANTHROPIC_KEY_VAR`;
    label spaces that are not public only when :data:`ALLOW_HOSTED_VAR` is ``yes``. Pass the
    run's ``label_space`` (and ``batch``) as keywords."""
    env = os.environ if environ is None else environ
    return AnthropicBackend(
        env.get(ANTHROPIC_KEY_VAR) or None,
        base_url=env.get(ANTHROPIC_BASE_URL_VAR) or ANTHROPIC_BASE_URL,
        allow_hosted=hosted_allowed(env),
        **kwargs,
    )


@dataclass(frozen=True)
class CacheKey:
    """What makes an answer reusable: the same model, revision, prompt, schema, decoding, record
    — and pass, for the repeatability check, which asks the same question again on purpose."""

    model: str
    revision: str | None
    prompt_hash: str
    schema_hash: str
    decoding: Decoding
    record_id: str
    repeat: int = 0
    #: What else shaped the record's message: the verbalisation rule's hash for the fusion arm.
    #: Empty for P5, whose message is the narrative alone — and left out of the digest then, so
    #: P5's cached answers keep their keys.
    inputs_hash: str = ""
    #: How the model was allowed to answer beyond the decoding: ``"thinking"`` when its private
    #: reasoning was switched on. Empty otherwise and left out of the digest, so every earlier
    #: key stays the same.
    mode: str = ""

    def digest(self) -> str:
        fields: dict[str, Any] = {
            "model": self.model,
            "revision": self.revision,
            "prompt": self.prompt_hash,
            "schema": self.schema_hash,
            "decoding": self.decoding.as_dict(),
            "record": self.record_id,
            "repeat": self.repeat,
        }
        if self.inputs_hash:
            fields["inputs"] = self.inputs_hash
        if self.mode:
            fields["mode"] = self.mode
        payload = json.dumps(fields, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CachedAnswer:
    """What the cache keeps of one answer: the replies (first, and the retry if any), never the
    narrative."""

    key: dict[str, Any]
    replies: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""

    @property
    def final(self) -> dict[str, Any] | None:
        return self.replies[-1] if self.replies else None


class AnswerCache:
    """Answers on disk, outside the repository, one file per key."""

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory) if directory else DEFAULT_CACHE_DIR
        refuse_inside_repository(self.directory, "The model-answer cache")

    def path(self, key: CacheKey) -> Path:
        digest = key.digest()
        return self.directory / digest[:2] / f"{digest}.json"

    def get(self, key: CacheKey) -> CachedAnswer | None:
        path = self.path(key)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return CachedAnswer(
            key=raw.get("key", {}),
            replies=raw.get("replies", []),
            created_at=raw.get("created_at", ""),
        )

    def put(self, key: CacheKey, replies: Sequence[Reply]) -> CachedAnswer:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        answer = CachedAnswer(
            key={
                "model": key.model,
                "revision": key.revision,
                "prompt_hash": key.prompt_hash,
                "schema_hash": key.schema_hash,
                "decoding": key.decoding.as_dict(),
                "record_id": key.record_id,
                "repeat": key.repeat,
                "inputs_hash": key.inputs_hash,
                "mode": key.mode,
            },
            replies=[reply.as_dict() for reply in replies],
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(answer), ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return answer


def parse_answer(content: str, causes: Sequence[str]) -> dict[str, float] | None:
    """The listed causes and their probabilities, or ``None`` when the content is not a complete
    answer (not JSON, no causes, a cause outside the list, or no positive probability).

    A cause listed twice has its probabilities added. The server's schema makes most of these
    failures impossible; they remain checked because a truncated answer is not valid JSON, and
    because a cached answer may predate the schema.
    """
    try:
        data = json.loads(content)
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("causes"), list):
        return None
    allowed = set(causes)
    listed: dict[str, float] = {}
    for item in data["causes"]:
        if not isinstance(item, dict):
            return None
        cause, probability = item.get("cause"), item.get("probability")
        if cause not in allowed or not isinstance(probability, (int, float)):
            return None
        if probability < 0:
            return None
        listed[cause] = listed.get(cause, 0.0) + float(probability)
    if not listed or sum(listed.values()) <= 0:
        return None
    return listed
