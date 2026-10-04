"""The hosted backend (Anthropic's Messages API): off by default, the same interface as the
vLLM backend, and the pinned decoding honoured or refused. No request leaves the test."""

from __future__ import annotations

import argparse
import json
import threading

import pytest

from test_p5 import SPACE, dataset, make_arm, prompt  # noqa: F401  (fixtures)
from twin_fixture import CAUSES
from va import cli_llm
from va.contract import Stage, validate
from va.llm import (
    ALLOW_HOSTED_VAR,
    ANTHROPIC_KEY_VAR,
    ANTHROPIC_VERSION,
    HOSTED_MODELS,
    MODELS,
    AnthropicBackend,
    Decoding,
    LLMError,
    answer_schema,
    anthropic_backend_from_env,
    anthropic_schema,
    parse_answer,
)
from va.pipelines.base import FitContext

OPUS = "claude-opus-5-5"
KEY = "sk-test-not-a-real-key"
GREEDY = Decoding()
DEFAULT_SAMPLING = Decoding(temperature=1.0)


def _message(text, stop="end_turn", *, thinking=None, input_tokens=40, output_tokens=12):
    content = [{"type": "text", "text": text}]
    if thinking is not None:
        content.insert(0, {"type": "thinking", "thinking": thinking})
    return {
        "id": "msg_test",
        "type": "message",
        "model": OPUS,
        "role": "assistant",
        "content": content,
        "stop_reason": stop,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


class FakeTransport:
    """Scripted ``(status, payload)`` answers or exceptions; records every request."""

    def __init__(self, responses=()):
        self.responses = list(responses)
        self.requests = []
        self._lock = threading.Lock()

    def __call__(self, method, url, headers, body, timeout):
        with self._lock:
            self.requests.append(
                (method, url, dict(headers), None if body is None else json.loads(body))
            )
            item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        status, payload = item
        return status, json.dumps(payload).encode("utf-8")


def _backend(transport, **kwargs):
    kwargs.setdefault("allow_hosted", True)
    return AnthropicBackend(KEY, transport=transport, sleep=lambda s: None, **kwargs)


def _answer(causes):
    return json.dumps({"reasoning": "r", "rationale": "s", "causes": causes})


# -- the gate -----------------------------------------------------------------------------------


def test_the_hosted_backend_is_off_unless_allowed_and_sends_nothing_then():
    transport = FakeTransport()
    backend = _backend(transport, allow_hosted=False)
    with pytest.raises(LLMError, match="rhsp-processing-environment"):
        backend.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)
    with pytest.raises(LLMError, match=ALLOW_HOSTED_VAR):
        backend.models()
    assert transport.requests == []


def test_the_environment_turns_it_on_only_with_yes_and_a_key_is_still_needed():
    off = anthropic_backend_from_env({ANTHROPIC_KEY_VAR: KEY})
    assert not off.allow_hosted
    for value in ("1", "true", "no", ""):
        assert not anthropic_backend_from_env({ALLOW_HOSTED_VAR: value}).allow_hosted
    on = anthropic_backend_from_env({ALLOW_HOSTED_VAR: "YES", ANTHROPIC_KEY_VAR: KEY})
    assert on.allow_hosted and on.base_url == "https://api.anthropic.com/v1"
    keyless = anthropic_backend_from_env({ALLOW_HOSTED_VAR: "yes"}, transport=FakeTransport())
    with pytest.raises(LLMError, match=ANTHROPIC_KEY_VAR):
        keyless.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)


# -- the request --------------------------------------------------------------------------------


def test_a_request_carries_the_prompt_the_budget_and_the_enforced_schema():
    transport = FakeTransport([(200, _message(_answer([{"cause": "Malaria", "probability": 1}])))])
    schema = answer_schema(CAUSES)
    _backend(transport).chat(
        OPUS, "the system", "the user", decoding=DEFAULT_SAMPLING, max_tokens=700, schema=schema
    )
    method, url, headers, body = transport.requests[0]
    assert (method, url) == ("POST", "https://api.anthropic.com/v1/messages")
    assert headers["x-api-key"] == KEY and headers["anthropic-version"] == ANTHROPIC_VERSION
    assert body["system"] == "the system" and body["max_tokens"] == 700
    assert body["messages"] == [{"role": "user", "content": "the user"}]
    # A fixed-sampling model is sent no sampling settings, and there is no seed to send.
    assert not {"temperature", "top_p", "top_k", "seed"} & set(body)
    sent = body["output_config"]["format"]
    assert sent["type"] == "json_schema" and sent["schema"] == anthropic_schema(schema)


def test_the_schema_keeps_the_cause_list_and_drops_what_anthropic_refuses():
    schema = answer_schema(CAUSES)
    sent = anthropic_schema(schema)
    text = json.dumps(sent)
    for keyword in ("minItems", "maxItems", "minimum", "maximum"):
        assert keyword not in text
    item = sent["properties"]["causes"]["items"]
    assert item["properties"]["cause"]["enum"] == list(CAUSES)
    assert item["additionalProperties"] is False and sent["additionalProperties"] is False
    assert sent["required"] == schema["required"]
    # The arm's own schema is untouched: its hash is still the pre-registered one.
    assert schema["properties"]["causes"]["maxItems"] == 5


@pytest.mark.parametrize(
    "decoding",
    [
        GREEDY,
        Decoding(temperature=0.7),
        Decoding(temperature=1.0, top_p=0.95),
        Decoding(temperature=1.0, top_k=0),
    ],
)
def test_a_fixed_sampling_model_refuses_any_decoding_but_the_default(decoding):
    transport = FakeTransport()
    with pytest.raises(LLMError, match="--temperature 1"):
        _backend(transport).chat(OPUS, "s", "u", decoding=decoding)
    assert transport.requests == []


def test_a_model_that_takes_sampling_settings_is_sent_them():
    transport = FakeTransport([(200, _message("{}"))])
    backend = _backend(transport, fixed_sampling=lambda model: False)
    backend.chat("claude-older", "s", "u", decoding=Decoding(temperature=0.0, top_p=0.9))
    body = transport.requests[0][3]
    assert body["temperature"] == 0.0 and body["top_p"] == 0.9 and "seed" not in body


# -- the reply ----------------------------------------------------------------------------------


def test_the_reply_is_the_text_blocks_with_stop_reasons_in_the_arms_vocabulary():
    answer = _answer([{"cause": "Malaria", "probability": 0.9}])
    transport = FakeTransport(
        [
            (200, _message(answer, thinking="private", input_tokens=50, output_tokens=9)),
            (200, _message('{"causes": [', stop="max_tokens")),
            (200, _message("", stop="refusal")),
        ]
    )
    backend = _backend(transport)
    reply = backend.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING, schema=answer_schema(CAUSES))
    assert reply.content == answer and reply.finish_reason == "stop"
    assert (reply.prompt_tokens, reply.completion_tokens, reply.model) == (50, 9, OPUS)
    assert reply.system_fingerprint.startswith(f"anthropic-{ANTHROPIC_VERSION}-schema-")
    assert parse_answer(reply.content, CAUSES) == {"Malaria": 0.9}
    # Cut off: "length", which the arm retries with the larger budget.
    assert backend.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING).finish_reason == "length"
    # A refusal is not an answer: the arm gives the record the uniform vector and counts it.
    refused = backend.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)
    assert refused.finish_reason == "refusal" and parse_answer(refused.content, CAUSES) is None


def test_overload_and_rate_limits_are_retried_but_a_bad_request_is_not_and_never_shows_the_key():
    ok = _message("{}")
    transport = FakeTransport(
        [(529, {"error": "overloaded"}), (429, {"error": "slow down"}), OSError("reset"), (200, ok)]
    )
    assert _backend(transport).chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING).content == "{}"
    assert len(transport.requests) == 4
    bad = FakeTransport([(400, {"error": {"message": "bad schema"}})])
    with pytest.raises(LLMError, match="refused the request \\(400\\)") as caught:
        _backend(bad).chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)
    assert KEY not in str(caught.value) and len(bad.requests) == 1


def test_models_lists_the_ids_the_key_may_use():
    transport = FakeTransport([(200, {"data": [{"id": OPUS}, {"id": "claude-fable-5-1"}]})])
    assert _backend(transport).models() == [OPUS, "claude-fable-5-1"]
    method, url, _, body = transport.requests[0]
    assert (
        method == "GET" and url.startswith("https://api.anthropic.com/v1/models") and body is None
    )


# -- the registry and the commands --------------------------------------------------------------


def test_hosted_models_are_registered_apart_from_the_served_ones():
    assert set(HOSTED_MODELS) == {"claude-opus-5-5", "claude-fable-5-1"}
    assert not set(HOSTED_MODELS) & set(MODELS)
    for tag, hosted in HOSTED_MODELS.items():
        assert hosted.tag == tag and hosted.provider == "anthropic" and hosted.revision is None
        assert hosted.fixed_sampling
    assert set(cli_llm.LLM_CHOICES) == set(MODELS) | set(HOSTED_MODELS)


def test_the_command_picks_the_hosted_backend_for_a_claude_model(monkeypatch):
    monkeypatch.delenv(ALLOW_HOSTED_VAR, raising=False)
    args = argparse.Namespace(llm=OPUS, model=None, revision=None, cache_only=False)
    cli_llm._resolve_model(args)
    assert (args.model, args.revision) == (OPUS, None)
    backend = cli_llm._backend(args)
    assert isinstance(backend, AnthropicBackend) and not backend.allow_hosted
    # The cache-only path still needs no backend at all.
    args.cache_only = True
    assert type(cli_llm._backend(args)).__name__ == "CacheOnlyBackend"


# -- the arm on the hosted backend --------------------------------------------------------------


class NarrativeTransport:
    """Answers each record with the cause its narrative names; one narrative is cut off once."""

    def __init__(self, cut_off=()):
        self.cut_off = set(cut_off)
        self.bodies = []
        self._lock = threading.Lock()

    def __call__(self, method, url, headers, body, timeout):
        payload = json.loads(body)
        with self._lock:
            self.bodies.append(payload)
        narrative = payload["messages"][0]["content"].split("Narrative:\n", 1)[1]
        if narrative in self.cut_off and payload["max_tokens"] == 1000:
            return 200, json.dumps(_message('{"causes": [', stop="max_tokens")).encode()
        named = next((c for c in CAUSES if c in narrative), "Malaria")
        text = _answer([{"cause": named, "probability": 1.0}])
        return 200, json.dumps(_message(text)).encode()


def test_p5_runs_unchanged_on_the_hosted_backend(prompt, tmp_path, dataset):  # noqa: F811
    ids = [r for r in dataset.labelled_ids if dataset.subset([r]).narratives()[0]][:6]
    subset = dataset.subset(ids).blind()
    transport = NarrativeTransport(cut_off={subset.narratives()[0]})
    arm = make_arm(
        prompt,
        tmp_path,
        backend=_backend(transport),
        model=OPUS,
        revision=None,
        decoding=DEFAULT_SAMPLING,
    )
    assert arm.id == f"P5-{OPUS}" and arm.config()["revision"] is None
    predictions = arm.fit(subset, context=FitContext(fold_id="outer-0")).predict(
        subset, stage=Stage.OUTER, fold_id="outer-0"
    )
    validate(predictions, SPACE)
    for i, r in enumerate(ids):
        assert predictions.probs[i][SPACE.index(dataset.truth[r])] == pytest.approx(1.0)
    summary = arm.run_summary()
    assert summary["asked"] == len(ids) and summary["retried"] == 1 and summary["failed"] == 0
    assert all(f.startswith("anthropic-") for f in summary["fingerprints"])
    # A second pass answers from the cache: nothing more is sent.
    sent = len(transport.bodies)
    arm.predict(subset, stage=Stage.OUTER, fold_id="outer-0")
    assert len(transport.bodies) == sent
