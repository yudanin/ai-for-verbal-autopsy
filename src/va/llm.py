"""Talking to a prompted language model: the backend, the prompt, the answer schema, the cache.

P5 (and later P6.2) ask a model to read a narrative and return causes with probabilities. This
module holds everything that is not the arm itself:

* :class:`ChatBackend` speaks the OpenAI chat protocol to any server that offers it — vLLM on a
  rented GPU today, another server or a hosted API later — through the standard library, so the
  harness gains no dependency. The address and the key come from the environment
  (:func:`backend_from_env`); the key is never written anywhere by this code.
* :class:`AnthropicBackend` offers the same interface for the P5 card's hosted backend (Claude,
  :data:`HOSTED_MODELS`). It is off unless ``VA_ALLOW_HOSTED_LLM=yes``: whether a hosted model
  may read the narratives is RHSP's ruling, still open (``rhsp-processing-environment``).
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
    extras — the one place a run records it."""
    kwargs = (request_extra or {}).get("chat_template_kwargs") or {}
    if "enable_thinking" not in kwargs:
        return None
    return "on" if kwargs["enable_thinking"] else "off"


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
#: RHSP's de-identification tokens are mapped onto the same five, so every model sees one set.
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

#: The hosted backend is off unless this variable is ``yes``. Whether a hosted model may read the
#: narratives at all is RHSP's ruling (docs/decisions.md, ``rhsp-processing-environment``), still
#: open; until it is made, nothing in this module sends a record to a hosted service.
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


@dataclass(frozen=True)
class HostedModel:
    """One hosted model the prompted arms may run on, once hosted processing is allowed.

    There is no checkpoint to pin: the API model id is the pin (``revision`` stays ``None``).
    ``fixed_sampling`` means the model accepts no sampling settings but the default (Claude
    models newer than Opus 4.6 reject a temperature other than 1.0, and top-p and top-k), so a
    run on it must say ``--temperature 1`` and is not greedy; the repeatability check matters
    more for it, and there is no seed to pin."""

    tag: str
    model: str
    provider: str
    note: str
    fixed_sampling: bool = True
    revision: str | None = None


#: The hosted models of the P5 card's "hosted" backend, by tag.
HOSTED_MODELS: dict[str, HostedModel] = {
    "claude-opus-5-5": HostedModel(
        tag="claude-opus-5-5",
        model="claude-opus-5-5",
        provider="anthropic",
        note="the hosted arm: Anthropic's Claude Opus 5.5; off until RHSP rules on hosted "
        "processing",
    ),
    "claude-fable-5-1": HostedModel(
        tag="claude-fable-5-1",
        model="claude-fable-5-1",
        provider="anthropic",
        note="the hosted alternative: Anthropic's Claude Fable 5.1; off until RHSP rules on "
        "hosted processing",
    ),
}


def hosted_allowed(environ: Mapping[str, str] | None = None) -> bool:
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


#: Anthropic's stop reasons in the vocabulary the arm reads: ``length`` is the one it retries.
STOP_REASONS = {"end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop"}

#: ``(method, url, headers, body or None, timeout) -> (status, body)``.
MethodTransport = Callable[[str, str, Mapping[str, str], bytes | None, float], tuple[int, bytes]]


def _urllib_method_transport(
    method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
):
    request = urllib.request.Request(url, data=body, headers=dict(headers), method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except http.client.HTTPException as exc:
        raise OSError(f"{type(exc).__name__}: {exc}") from exc


class AnthropicBackend:
    """Anthropic's Messages API, behind the interface :class:`ChatBackend` offers the arms:
    ``models()``, and ``chat()`` returning a :class:`Reply`. Standard library only.

    Off by default: every call raises unless the backend was made with ``allow_hosted=True``
    (:func:`anthropic_backend_from_env` sets it from :data:`ALLOW_HOSTED_VAR`). Nothing is sent
    before that check, so a hosted run cannot start by accident.

    The pinned decoding is honoured or refused, never changed in silence: a model with fixed
    sampling refuses any temperature but 1.0, and any top-p or top-k. Anthropic has no seed;
    the ``seed`` in :class:`Decoding` is not sent. The answer schema is enforced by the server
    (``output_config.format``), with the keywords it does not accept removed
    (:func:`anthropic_schema`). The reply's ``system_fingerprint`` records the API version and
    the hash of the schema the server enforced. Retries follow :class:`ChatBackend`: connection
    errors, 429 and 5xx answers :data:`ATTEMPTS` times; any other 4xx at once, without the key.
    """

    provider = "anthropic"

    def __init__(
        self,
        api_key: str | None,
        *,
        base_url: str = ANTHROPIC_BASE_URL,
        allow_hosted: bool = False,
        timeout: float = 180.0,
        transport: MethodTransport = _urllib_method_transport,
        sleep: Callable[[float], None] = time.sleep,
        fixed_sampling: Callable[[str], bool] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.allow_hosted = allow_hosted
        self.timeout = timeout
        self._transport = transport
        self._sleep = sleep
        self._fixed_sampling = fixed_sampling or _fixed_sampling

    def _require_allowed(self) -> None:
        if not self.allow_hosted:
            raise LLMError(
                "hosted models are off: whether a hosted model may read the narratives is "
                "RHSP's ruling (docs/decisions.md, rhsp-processing-environment). Set "
                f"{ALLOW_HOSTED_VAR}=yes only once it allows it."
            )
        if not self._api_key:
            raise LLMError(f"no key for the hosted backend; set {ANTHROPIC_KEY_VAR}")

    def _headers(self) -> dict[str, str]:
        return {
            "content-type": "application/json",
            "anthropic-version": ANTHROPIC_VERSION,
            "x-api-key": self._api_key or "",
            "user-agent": USER_AGENT,
        }

    def _send(self, method: str, path: str, payload: Mapping[str, Any] | None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}{path}"
        last = "no attempt made"
        for attempt in range(ATTEMPTS):
            try:
                status, raw = self._transport(method, url, self._headers(), body, self.timeout)
            except OSError as exc:
                last = f"{type(exc).__name__}: {exc}"
                self._sleep(BACKOFF_SECONDS * (2**attempt))
                continue
            if 200 <= status < 300:
                try:
                    return json.loads(raw.decode("utf-8"))
                except ValueError as exc:
                    raise LLMError(
                        f"the hosted backend answered {status} with something not JSON: {exc}"
                    ) from exc
            text = raw.decode("utf-8", errors="replace")[:500]
            # 429 (rate limit) and 529 (overloaded) pass; other 4xx are the caller's mistake.
            if 400 <= status < 500 and status != 429:
                raise LLMError(f"the hosted backend refused the request ({status}): {text}")
            last = f"HTTP {status}: {text}"
            self._sleep(BACKOFF_SECONDS * (2**attempt))
        raise LLMError(f"the hosted backend did not answer after {ATTEMPTS} attempts; last: {last}")

    def models(self) -> list[str]:
        """The model ids the API offers this key (``GET /models``)."""
        self._require_allowed()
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
        payload: dict[str, Any] = {
            "model": model,
            "system": system,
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
        if schema is not None:
            sent = anthropic_schema(schema)
            payload["output_config"] = {"format": {"type": "json_schema", "schema": sent}}
            fingerprint += f"-schema-{schema_hash(sent)}"
        if extra:
            payload.update(extra)
        started = time.perf_counter()
        answer = self._send("POST", "/messages", payload)
        seconds = time.perf_counter() - started
        blocks = answer.get("content")
        if not isinstance(blocks, list):
            raise LLMError("the hosted backend's answer has no content")
        # Only the text blocks are the answer; thinking blocks, if a run ever asks for them,
        # are the model's private reasoning and are not parsed.
        content = "".join(
            block.get("text", "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
        stop = answer.get("stop_reason")
        usage = answer.get("usage") or {}
        return Reply(
            content=content,
            finish_reason=STOP_REASONS.get(stop, stop),
            model=str(answer.get("model", model)),
            system_fingerprint=fingerprint,
            prompt_tokens=int(usage.get("input_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or 0),
            seconds=seconds,
        )


def _fixed_sampling(model: str) -> bool:
    """Whether a model accepts only the default sampling settings: the registry says for the
    models it knows; an unknown Claude id is assumed fixed, which refuses rather than sends."""
    for served in HOSTED_MODELS.values():
        if served.model == model:
            return served.fixed_sampling
    return True


def anthropic_backend_from_env(
    environ: Mapping[str, str] | None = None, **kwargs: Any
) -> AnthropicBackend:
    """The hosted backend the environment configures: the key from :data:`ANTHROPIC_KEY_VAR`,
    on only when :data:`ALLOW_HOSTED_VAR` is ``yes``. Made off, it refuses every call."""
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
