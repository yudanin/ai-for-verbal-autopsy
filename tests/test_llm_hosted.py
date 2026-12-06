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
    answer_mode,
    answer_schema,
    anthropic_backend_from_env,
    anthropic_schema,
    effort_of,
    parse_answer,
    request_digest,
    thinking_mode,
)
from va.pipelines.base import FitContext, PipelineError
from va.pipelines.p5_prompted import FAILURE_GUARD_MIN_ANSWERS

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


def test_a_label_space_that_is_not_public_sends_nothing_without_the_switch():
    transport = FakeTransport([(200, {"data": [{"id": OPUS}]})])
    for label_space in (None, "rakai_study34"):
        backend = _backend(transport, allow_hosted=False, label_space=label_space)
        with pytest.raises(LLMError, match="hosted-llm-phmrc") as caught:
            backend.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)
        assert "rhsp-processing-environment" in str(caught.value) and ALLOW_HOSTED_VAR in str(
            caught.value
        )
    assert transport.requests == []
    # Listing the models sends no record, so it needs the key alone.
    assert _backend(transport, allow_hosted=False).models() == [OPUS]


def test_a_public_label_space_needs_no_switch():
    transport = FakeTransport([(200, _message("{}"))])
    backend = _backend(transport, allow_hosted=False, label_space="phmrc_adult_gs34")
    assert backend.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING).content == "{}"
    assert len(transport.requests) == 1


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
    # The system message, the same for every record, is marked for the prompt cache.
    assert body["system"] == [
        {"type": "text", "text": "the system", "cache_control": {"type": "ephemeral"}}
    ]
    assert body["max_tokens"] == 700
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


# -- the review fixes (2026-10-08) --------------------------------------------------------------


def test_request_extras_merge_into_output_config_and_never_replace_the_format():
    transport = FakeTransport([(200, _message("{}"))])
    extra = HOSTED_MODELS[OPUS].request_extra("low")
    _backend(transport).chat(
        OPUS, "s", "u", decoding=DEFAULT_SAMPLING, schema=answer_schema(CAUSES), extra=extra
    )
    body = transport.requests[0][3]
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    for bad in (
        {"output_config": {"format": {"type": "text"}}},
        {"max_tokens": 5},
        {"system": "other"},
        {"temperature": 0},
    ):
        with pytest.raises(LLMError, match="may not replace"):
            _backend(FakeTransport()).chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING, extra=bad)


def test_a_hosted_arm_pins_thinking_and_effort(prompt, tmp_path):  # noqa: F811
    # Adaptive thinking and the effort level are in the configuration and the cache key.
    medium = make_arm(prompt, tmp_path, backend=FakeTransport(), model=OPUS, revision=None)
    high = make_arm(
        prompt, tmp_path, backend=FakeTransport(), model=OPUS, revision=None, effort="high"
    )
    assert medium.config()["request_extra"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "medium"},
    }
    assert medium.config_hash != high.config_hash
    assert (medium.cache_mode, high.cache_mode) == ("thinking-medium", "thinking-high")
    assert thinking_mode(medium.request_extra) == "on" and effort_of(high.request_extra) == "high"
    # Gemma 4's thinking runs keep the cache key their answers were stored under.
    assert answer_mode({"chat_template_kwargs": {"enable_thinking": True}}) == "thinking"
    assert answer_mode({"chat_template_kwargs": {"enable_thinking": False}}) == ""
    with pytest.raises(PipelineError, match="always thinks"):
        make_arm(prompt, tmp_path, model=OPUS, revision=None, thinking=False)
    with pytest.raises(PipelineError, match="effort must be one of"):
        make_arm(prompt, tmp_path, model=OPUS, revision=None, effort="extreme")
    with pytest.raises(PipelineError, match="takes no effort level"):
        make_arm(prompt, tmp_path, effort="low")


def test_the_command_gives_a_hosted_model_its_own_budget_asked_once_and_fewer_in_flight():
    args = argparse.Namespace(
        llm=OPUS,
        model=None,
        revision=None,
        max_tokens=None,
        retry_max_tokens=None,
        concurrency=None,
        batch=False,
    )
    cli_llm._resolve_model(args)
    assert args.max_tokens == args.retry_max_tokens == HOSTED_MODELS[OPUS].max_tokens
    assert args.concurrency == cli_llm.HOSTED_CONCURRENCY
    args = argparse.Namespace(
        llm=OPUS,
        model=None,
        revision=None,
        max_tokens=None,
        retry_max_tokens=None,
        concurrency=None,
        batch=True,
    )
    cli_llm._resolve_model(args)
    assert args.concurrency == cli_llm.BATCH_CONCURRENCY
    served = argparse.Namespace(
        llm="ministral3-14b",
        model=None,
        revision=None,
        max_tokens=None,
        retry_max_tokens=None,
        concurrency=None,
        batch=False,
    )
    cli_llm._resolve_model(served)
    assert (served.max_tokens, served.retry_max_tokens, served.concurrency) == (
        Decoding().max_tokens,
        Decoding().retry_max_tokens,
        cli_llm.DEFAULT_CONCURRENCY,
    )
    for flag in ({"effort": "low"}, {"batch": True}):
        bad = argparse.Namespace(llm="ministral3-14b", effort=None, batch=False)
        vars(bad).update(flag)
        assert "applies to the hosted models" in cli_llm._hosted_flags_error(bad)


class ThinkingOnlyTransport:
    """Every answer spends the whole budget thinking and is cut off before any text."""

    def __init__(self):
        self.calls = 0

    def __call__(self, method, url, headers, body, timeout):
        self.calls += 1
        payload = json.loads(body)
        cut = {
            "content": [{"type": "thinking", "thinking": "..."}],
            "stop_reason": "max_tokens",
            "model": OPUS,
            "usage": {"input_tokens": 10, "output_tokens": payload["max_tokens"]},
        }
        return 200, json.dumps(cut).encode("utf-8")


def test_a_failing_run_stops(prompt, tmp_path, dataset):  # noqa: F811
    # A run whose answers keep failing stops instead of storing uniform vectors.
    ids = [r for r in dataset.labelled_ids if dataset.subset([r]).narratives()[0]]
    assert len(ids) >= FAILURE_GUARD_MIN_ANSWERS
    subset = dataset.subset(ids).blind()
    transport = ThinkingOnlyTransport()
    arm = make_arm(
        prompt,
        tmp_path,
        backend=_backend(transport),
        model=OPUS,
        revision=None,
        decoding=Decoding(temperature=1.0, max_tokens=900, retry_max_tokens=900),
        concurrency=1,
    )
    arm.fit(subset, context=FitContext(fold_id="outer-0"))
    with pytest.raises(PipelineError, match="answers failed"):
        arm.predict(subset, stage=Stage.OUTER, fold_id="outer-0")
    # It stopped at the guard's minimum: nothing queued was sent, only what one worker had
    # already started.
    assert FAILURE_GUARD_MIN_ANSWERS <= transport.calls <= FAILURE_GUARD_MIN_ANSWERS + 1


def test_retry_after_is_honoured():
    waits = []
    replies = [
        (429, b'{"error": "slow down"}', {"Retry-After": "7"}),
        (200, json.dumps(_message("{}")).encode("utf-8"), {}),
    ]

    def transport(method, url, headers, body, timeout):
        return replies.pop(0)

    backend = AnthropicBackend(KEY, allow_hosted=True, transport=transport, sleep=waits.append)
    assert backend.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING).content == "{}"
    assert waits == [7.0]


def test_usage_tallies_tokens_and_estimates_the_price():
    usage = {
        "input_tokens": 1000,
        "cache_creation_input_tokens": 2000,
        "cache_read_input_tokens": 3000,
        "output_tokens": 500,
    }
    answer = {**_message("{}"), "usage": usage}
    transport = FakeTransport([(200, answer), (200, answer)])
    backend = _backend(transport)
    reply = backend.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)
    backend.chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)
    assert reply.prompt_tokens == 6000 and reply.completion_tokens == 500
    spent = backend.usage()
    tally = spent["models"][OPUS]
    assert (tally["requests"], tally["input"], tally["cache_read"], tally["output"]) == (
        2,
        2000,
        6000,
        1000,
    )
    opus = HOSTED_MODELS[OPUS]
    expected = (
        2000 * opus.input_price
        + 4000 * opus.input_price * 1.25
        + 6000 * opus.input_price * opus.cache_read_share
        + 1000 * opus.output_price
    ) / 1e6
    assert spent["estimated_usd"] == pytest.approx(expected, abs=0.01)
    assert not spent["batch"]


class BatchServer:
    """A fake Message Batches API: one batch in flight, polled once, then ended; the first
    request of the first batch errors, so it goes into the next batch."""

    def __init__(self):
        self.batches = []
        self.polls = 0
        self._lock = threading.Lock()

    def __call__(self, method, url, headers, body, timeout):
        with self._lock:
            if method == "POST" and url.endswith("/messages/batches"):
                requests = json.loads(body)["requests"]
                self.batches.append(requests)
                n = len(self.batches)
                return 200, json.dumps({"id": f"b{n}", "processing_status": "in_progress"}).encode()
            if method == "GET" and "/messages/batches/" in url:
                self.polls += 1
                n = url.rsplit("/b", 1)[1]
                return 200, json.dumps(
                    {
                        "id": f"b{n}",
                        "processing_status": "ended",
                        "results_url": f"https://files.example/b{n}.jsonl",
                        "request_counts": {"succeeded": 1},
                    }
                ).encode()
            if url.startswith("https://files.example/"):
                n = int(url.rsplit("/b", 1)[1].split(".")[0])
                lines = []
                for i, request in enumerate(self.batches[n - 1]):
                    if n == 1 and i == 0:
                        result = {"type": "errored", "error": {"type": "api_error"}}
                    else:
                        user = request["params"]["messages"][0]["content"]
                        result = {"type": "succeeded", "message": _message(user)}
                    lines.append(json.dumps({"custom_id": request["custom_id"], "result": result}))
                return 200, "\n".join(lines).encode()
        raise AssertionError(f"unexpected {method} {url}")


def test_batch_mode_gathers_concurrent_requests_into_one_batch_and_retries_an_errored_one():
    server = BatchServer()
    backend = AnthropicBackend(
        KEY,
        allow_hosted=True,
        batch=True,
        transport=server,
        sleep=lambda s: None,
        poll_seconds=0,
        batch_wait_seconds=0.2,
    )
    users = [f"record {i}" for i in range(5)]
    replies = {}

    def ask(user):
        replies[user] = backend.chat(OPUS, "s", user, decoding=DEFAULT_SAMPLING)

    threads = [threading.Thread(target=ask, args=(u,)) for u in users]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert {u: r.content for u, r in replies.items()} == {u: u for u in users}
    # All five went in one batch; the one that errored went into a second batch of its own.
    assert [len(b) for b in server.batches] == [5, 1]
    params = server.batches[0][0]["params"]
    assert params["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert backend.usage()["batch"] is True


def test_the_viewer_report_names_the_effort(tmp_path):
    from va.report import _llm_record  # noqa: PLC0415

    config = {"request_extra": HOSTED_MODELS[OPUS].request_extra(), "model": OPUS}
    (tmp_path / "p5.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    summary = _llm_record(tmp_path)
    assert summary["thinking"] == "on" and summary["effort"] == "medium"


class ResumeServer:
    """A Message Batches API that already holds batch ``old`` (sent by an earlier run) and
    answers new batches too; records what was sent."""

    def __init__(self, old_ids):
        self.old_ids = list(old_ids)
        self.posted = []
        self._lock = threading.Lock()

    def __call__(self, method, url, headers, body, timeout):
        with self._lock:
            if method == "POST":
                requests = json.loads(body)["requests"]
                self.posted.append(requests)
                return 200, json.dumps({"id": f"new{len(self.posted)}"}).encode()
            if "/messages/batches/" in url:
                batch_id = url.rsplit("/", 1)[1]
                return 200, json.dumps(
                    {
                        "id": batch_id,
                        "processing_status": "ended",
                        "results_url": f"https://files.example/{batch_id}.jsonl",
                    }
                ).encode()
            batch_id = url.rsplit("/", 1)[1].split(".")[0]
            if batch_id == "old":
                ids = self.old_ids
            else:
                ids = [r["custom_id"] for r in self.posted[int(batch_id[3:]) - 1]]
            lines = [
                json.dumps(
                    {
                        "custom_id": i,
                        "result": {"type": "succeeded", "message": _message(f"{batch_id}:{i}")},
                    }
                )
                for i in ids
            ]
            return 200, "\n".join(lines).encode()


def _batched(server, journal):
    return AnthropicBackend(
        KEY,
        allow_hosted=True,
        batch=True,
        transport=server,
        sleep=lambda s: None,
        poll_seconds=0,
        batch_wait_seconds=0.05,
        journal=journal,
    )


def test_a_restarted_batched_run_collects_what_it_already_sent(tmp_path):
    journal = tmp_path / "anthropic-batches.jsonl"
    probe = _batched(ResumeServer([]), None)
    params, _ = probe._params(
        OPUS, "s", "u", decoding=DEFAULT_SAMPLING, max_tokens=None, schema=None, extra=None
    )
    old_id = f"{request_digest(params)}-0"
    journal.write_text(json.dumps({"submitted": "old", "custom_ids": [old_id]}) + "\n")

    server = ResumeServer([old_id])
    reply = _batched(server, journal).chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)
    # Collected from the earlier batch: nothing was sent again.
    assert reply.content == f"old:{old_id}" and server.posted == []
    assert json.loads(journal.read_text().splitlines()[-1]) == {"collected": "old"}

    # Once collected, the batch is not reused: asking the same again (the repeatability
    # check) sends a new request.
    again = ResumeServer([old_id])
    reply = _batched(again, journal).chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)
    assert len(again.posted) == 1 and reply.content.startswith("new1:")


def test_a_resumed_request_missing_from_the_old_batch_is_sent_anew(tmp_path):
    journal = tmp_path / "anthropic-batches.jsonl"
    probe = _batched(ResumeServer([]), None)
    params, _ = probe._params(
        OPUS, "s", "u", decoding=DEFAULT_SAMPLING, max_tokens=None, schema=None, extra=None
    )
    old_id = f"{request_digest(params)}-0"
    journal.write_text(json.dumps({"submitted": "old", "custom_ids": [old_id]}) + "\n")
    server = ResumeServer([])  # the old batch holds no result for it
    reply = _batched(server, journal).chat(OPUS, "s", "u", decoding=DEFAULT_SAMPLING)
    assert len(server.posted) == 1 and reply.content.startswith("new1:")


def test_the_same_request_twice_in_one_batch_gets_two_ids(tmp_path):
    server = ResumeServer([])
    backend = _batched(server, tmp_path / "journal.jsonl")
    replies = []
    threads = [
        threading.Thread(
            target=lambda: replies.append(
                backend.chat(OPUS, "s", "same", decoding=DEFAULT_SAMPLING)
            )
        )
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    [batch] = server.posted
    ids = [r["custom_id"] for r in batch]
    assert len(set(ids)) == 2 and all(len(i) <= 64 for i in ids) and len(replies) == 2
