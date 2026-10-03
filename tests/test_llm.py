"""The model backend, the prompt file, the answer schema and the answer cache."""

from __future__ import annotations

import json

import pytest

from va import llm
from va.llm import (
    AnswerCache,
    CacheKey,
    ChatBackend,
    Decoding,
    LLMError,
    answer_schema,
    backend_from_env,
    load_prompt,
    parse_answer,
    prompt_hash,
)

CAUSES = ("AIDS", "Malaria", "Stroke", "TB")


class FakeTransport:
    """Answers scripted HTTP responses and records every request body sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append((url, dict(headers), json.loads(body.decode("utf-8"))))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        status, payload = item
        return status, json.dumps(payload).encode("utf-8")


def _reply(content, finish="stop", **usage):
    return {
        "model": "m",
        "system_fingerprint": "vllm-0.29.0-abc",
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": usage.get("prompt", 10),
            "completion_tokens": usage.get("completion", 5),
        },
    }


def test_the_prompt_file_is_filled_and_hashed_over_the_causes(tmp_path):
    path = tmp_path / "p5_v9.txt"
    path.write_text(
        "# a note, not part of the prompt\n[system]\nCauses:\n{cause_list}\n"
        "Tokens {redaction_tokens}.\n"
        "[user]\nNarrative:\n{narrative}\n",
        encoding="utf-8",
    )
    prompt = load_prompt(path, CAUSES, redaction_tokens=("[PERSON]", "[DATE]"))
    assert prompt.version == "p5_v9"
    assert "a note" not in prompt.system
    assert "AIDS\nMalaria\nStroke\nTB" in prompt.system
    assert "Tokens [PERSON] and [DATE]." in prompt.system
    assert prompt.user("She fell.") == "Narrative:\nShe fell."
    assert prompt.hash == prompt_hash(prompt.system, prompt.user_template)
    # Another cause list is another prompt.
    assert load_prompt(path, CAUSES[:3], redaction_tokens=("[PERSON]",)).hash != prompt.hash


def test_a_prompt_file_without_its_placeholders_is_refused(tmp_path):
    bad = tmp_path / "p.txt"
    bad.write_text("[system]\nno list\n[user]\n{narrative}\n", encoding="utf-8")
    with pytest.raises(LLMError, match="cause_list"):
        load_prompt(bad, CAUSES)
    bad.write_text("[system]\n{cause_list}\n[user]\nnothing\n", encoding="utf-8")
    with pytest.raises(LLMError, match="narrative"):
        load_prompt(bad, CAUSES)
    with pytest.raises(LLMError, match="not found"):
        load_prompt(tmp_path / "missing.txt", CAUSES)


def test_the_repository_prompt_loads_with_the_phmrc_causes():
    from va.labels import get_label_space
    from va.paths import REPO_ROOT

    space = get_label_space("phmrc_adult_gs34")
    prompt = load_prompt(REPO_ROOT / "prompts" / "p5_v1.txt", space.causes)
    assert prompt.version == "p5_v1"
    assert all(cause in prompt.system for cause in space.causes)
    assert "[PERSON], [HOSPITAL], [DOCTOR], [PLACE] and [DATE]" in prompt.system
    assert "{" not in prompt.system.replace('{"reasoning"', "").replace(
        '{"cause"', ""
    )  # only the JSON example
    assert prompt.user_template == "Narrative:\n{narrative}"


def test_the_schema_restricts_causes_to_the_list_and_at_most_five():
    schema = answer_schema(CAUSES)
    items = schema["properties"]["causes"]
    assert items["minItems"] == 1 and items["maxItems"] == llm.MAX_CAUSES
    assert items["items"]["properties"]["cause"]["enum"] == list(CAUSES)
    assert schema["required"] == ["reasoning", "rationale", "causes"]


def test_chat_sends_the_pinned_decoding_and_the_schema_and_reads_the_reply():
    transport = FakeTransport([(200, _reply('{"causes": []}', prompt=40, completion=12))])
    backend = ChatBackend("https://host/v1/", "secret", transport=transport, sleep=lambda s: None)
    reply = backend.chat(
        "m", "sys", "usr", decoding=Decoding(max_tokens=1000), schema=answer_schema(CAUSES)
    )
    url, headers, body = transport.requests[0]
    assert url == "https://host/v1/chat/completions"
    assert headers["Authorization"] == "Bearer secret"
    # The proxy in front of the pod answers urllib's default agent with 403.
    assert headers["User-Agent"] == llm.USER_AGENT
    assert body["temperature"] == 0.0 and body["seed"] == 0 and body["max_tokens"] == 1000
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]
    assert body["response_format"]["json_schema"]["schema"]["properties"]["causes"]["maxItems"] == 5
    assert (reply.content, reply.finish_reason, reply.system_fingerprint) == (
        '{"causes": []}',
        "stop",
        "vllm-0.29.0-abc",
    )
    assert (reply.prompt_tokens, reply.completion_tokens) == (40, 12)
    # A larger budget for the retry is passed through.
    backend_retry = ChatBackend(
        "https://host/v1", None, transport=FakeTransport([(200, _reply("x"))])
    )
    backend_retry.chat("m", "s", "u", decoding=Decoding(), max_tokens=2000)


def test_the_backend_retries_server_errors_and_connection_errors_but_not_client_errors():
    pauses = []
    transport = FakeTransport([(503, {"error": "busy"}), OSError("reset"), (200, _reply("ok"))])
    backend = ChatBackend("https://host/v1", None, transport=transport, sleep=pauses.append)
    assert backend.chat("m", "s", "u", decoding=Decoding()).content == "ok"
    assert pauses == [llm.BACKOFF_SECONDS, llm.BACKOFF_SECONDS * 2]

    refused = ChatBackend(
        "https://host/v1",
        "k",
        transport=FakeTransport([(401, {"error": "bad key"})]),
        sleep=pauses.append,
    )
    with pytest.raises(LLMError, match=r"refused the request \(401\)"):
        refused.chat("m", "s", "u", decoding=Decoding())

    down = ChatBackend(
        "https://host/v1",
        None,
        transport=FakeTransport([OSError("x")] * llm.ATTEMPTS),
        sleep=lambda s: None,
    )
    with pytest.raises(LLMError, match="did not answer"):
        down.chat("m", "s", "u", decoding=Decoding())


def test_the_backend_comes_from_the_environment_and_names_the_variable_when_missing():
    with pytest.raises(LLMError, match=llm.BASE_URL_VAR):
        backend_from_env({})
    backend = backend_from_env({llm.BASE_URL_VAR: "https://x/v1", llm.API_KEY_VAR: "k"})
    assert backend.base_url == "https://x/v1"


def test_parse_answer_reads_causes_and_refuses_anything_outside_the_list():
    assert parse_answer(
        '{"causes": [{"cause": "TB", "probability": 0.7}, {"cause": "AIDS", "probability": 0.3}]}',
        CAUSES,
    ) == {"TB": 0.7, "AIDS": 0.3}
    # A cause listed twice adds up.
    assert parse_answer(
        '{"causes": [{"cause": "TB", "probability": 0.5}, {"cause": "TB", "probability": 0.25}]}',
        CAUSES,
    ) == {"TB": 0.75}
    for bad in (
        "not json",
        '{"causes": [{"cause": "Cholera", "probability": 1}]}',
        '{"causes": []}',
        '{"causes": [{"cause": "TB", "probability": 0}]}',
        '{"causes": [{"cause": "TB", "probability": "high"}]}',
        '{"causes": [{"cause": "TB", "probability": -1}]}',
        '{"reasoning": "cut off',
    ):
        assert parse_answer(bad, CAUSES) is None, bad


def test_the_cache_keys_on_everything_that_could_change_the_answer(tmp_path):
    cache = AnswerCache(tmp_path / "cache")
    key = CacheKey("m", "rev", "p1", "s1", Decoding(), "r001")
    assert cache.get(key) is None
    reply = llm.Reply("{}", "stop", "m", "fp", 10, 5, 0.1)
    cache.put(key, [reply])
    stored = cache.get(key)
    assert (
        stored is not None and stored.final == reply.as_dict() and stored.key["record_id"] == "r001"
    )
    for other in (
        CacheKey("m2", "rev", "p1", "s1", Decoding(), "r001"),
        CacheKey("m", "rev2", "p1", "s1", Decoding(), "r001"),
        CacheKey("m", "rev", "p2", "s1", Decoding(), "r001"),
        CacheKey("m", "rev", "p1", "s2", Decoding(), "r001"),
        CacheKey("m", "rev", "p1", "s1", Decoding(max_tokens=1001), "r001"),
        CacheKey("m", "rev", "p1", "s1", Decoding(), "r002"),
        CacheKey("m", "rev", "p1", "s1", Decoding(), "r001", repeat=1),
    ):
        assert cache.get(other) is None
    # The narrative is never written.
    assert "narrative" not in cache.path(key).read_text(encoding="utf-8")


def test_the_cache_refuses_to_live_inside_the_repository():
    from va.paths import REPO_ROOT

    with pytest.raises(Exception, match="repository|working tree"):
        AnswerCache(REPO_ROOT / "cache")


def test_the_model_registry_pins_three_models_and_tags_ids():
    from va.llm import DEFAULT_LLM, MODELS, model_tag

    assert DEFAULT_LLM == "ministral3-14b" and set(MODELS) == {
        "ministral3-14b",
        "medgemma-27b",
        "gemma4-26b-a4b",
    }
    for tag, served in MODELS.items():
        assert served.tag == tag and len(served.revision) == 40 and served.image.startswith("vllm/")
    assert MODELS["medgemma-27b"].gated and not MODELS["gemma4-26b-a4b"].gated
    assert MODELS["gemma4-26b-a4b"].request_extra == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert model_tag(MODELS["medgemma-27b"].model) == "medgemma-27b"
    assert model_tag("someone/Other-Model_v2") == "other-model_v2"


def test_the_cache_only_backend_serves_the_model_but_answers_nothing():
    from va.llm import CacheOnlyBackend

    backend = CacheOnlyBackend(["m"])
    assert backend.models() == ["m"]
    with pytest.raises(LLMError, match="cache-only"):
        backend.chat("m", "s", "u", decoding=Decoding())


def test_request_extras_go_into_the_chat_payload():
    transport = FakeTransport([(200, _reply("x"))])
    backend = ChatBackend("https://host/v1", None, transport=transport)
    backend.chat(
        "m",
        "s",
        "u",
        decoding=Decoding(),
        extra={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert transport.requests[0][2]["chat_template_kwargs"] == {"enable_thinking": False}


def test_the_pod_script_builds_the_start_command_and_masks_the_key(monkeypatch, capsys):
    import importlib.util

    from va.paths import REPO_ROOT

    spec = importlib.util.spec_from_file_location(
        "runpod_pod", REPO_ROOT / "scripts" / "runpod_pod.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("VA_LLM_API_KEY", "secret-key")
    line = module.start_command("gemma4-26b-a4b")
    assert line.startswith("google/gemma-4-26B-A4B-it --revision 4d7ae498")
    assert "--api-key secret-key" in line and "--max-model-len 8192" in line
    module.main(["command", "gemma4-26b-a4b"])
    printed = capsys.readouterr().out
    assert "secret-key" not in printed and "••••" in printed
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="gated"):
        module.env_for("medgemma-27b")
    assert [e["key"] for e in module.env_for("gemma4-26b-a4b")] == ["HF_HUB_ENABLE_HF_TRANSFER"]
    # The token goes to every model when set: the Hub throttles anonymous downloads.
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    assert [e["key"] for e in module.env_for("gemma4-26b-a4b")] == [
        "HF_HUB_ENABLE_HF_TRANSFER",
        "HF_TOKEN",
    ]
    with pytest.raises(SystemExit, match="refusing"):
        module.main(["stop", "pod1"])


def _sse(*chunks, done=True):
    lines = [f"data: {json.dumps(chunk)}" for chunk in chunks]
    if done:
        lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode("utf-8")


def _chunk(text=None, finish=None, **more):
    choice = {"index": 0, "delta": {} if text is None else {"content": text}}
    choice["finish_reason"] = finish
    return {"model": "m", "choices": [choice], **more}


class RawTransport:
    """Answers scripted raw bodies, for the streamed path."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        self.requests.append(json.loads(body.decode("utf-8")))
        return self.responses.pop(0)


def test_a_streamed_answer_is_joined_into_the_same_reply():
    whole = _sse(
        _chunk(""),
        _chunk('{"causes"'),
        _chunk(": []}"),
        _chunk("", finish="stop"),
        {
            "model": "m",
            "choices": [],
            "usage": {"prompt_tokens": 40, "completion_tokens": 12},
            "system_fingerprint": "vllm-0.29.0-abc",
        },
    )
    transport = RawTransport([(200, whole)])
    backend = ChatBackend("https://host/v1", "k", transport=transport, stream=True)
    reply = backend.chat("m", "sys", "usr", decoding=Decoding(), schema=answer_schema(CAUSES))
    sent = transport.requests[0]
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    # Everything else in the request is what the unstreamed path sends.
    assert sent["temperature"] == 0.0 and sent["seed"] == 0 and "response_format" in sent
    assert (reply.content, reply.finish_reason, reply.system_fingerprint) == (
        '{"causes": []}',
        "stop",
        "vllm-0.29.0-abc",
    )
    assert (reply.prompt_tokens, reply.completion_tokens, reply.model) == (40, 12, "m")
    # A cut-off answer keeps its finish reason, so the arm still retries it with the larger budget.
    cut = RawTransport([(200, _sse(_chunk("{"), _chunk("", finish="length")))])
    assert (
        ChatBackend("https://host/v1", None, transport=cut, stream=True)
        .chat("m", "s", "u", decoding=Decoding())
        .finish_reason
        == "length"
    )


def test_a_broken_stream_is_sent_again_and_never_taken_for_a_short_answer():
    pauses = []
    whole = _sse(_chunk("ok"), _chunk("", finish="stop"))
    for broken in (
        _sse(_chunk("half an ans")),  # no finish reason
        _sse(_chunk("x"), _chunk("", finish="stop"), done=False),  # no [DONE]
        _sse(_chunk("x"), {"error": {"message": "engine died"}}),
        b"data: {not json\n\n",
    ):
        transport = RawTransport([(200, broken), (200, whole)])
        backend = ChatBackend(
            "https://host/v1", None, transport=transport, sleep=pauses.append, stream=True
        )
        assert backend.chat("m", "s", "u", decoding=Decoding()).content == "ok"
        assert len(transport.requests) == 2
    never = RawTransport([(200, _sse(_chunk("half")))] * llm.ATTEMPTS)
    backend = ChatBackend(
        "https://host/v1", None, transport=never, sleep=lambda s: None, stream=True
    )
    with pytest.raises(LLMError, match="broken stream"):
        backend.chat("m", "s", "u", decoding=Decoding())


def test_the_backend_from_the_environment_streams_and_the_plain_one_does_not():
    assert backend_from_env({llm.BASE_URL_VAR: "https://x/v1"}).stream is True
    assert backend_from_env({llm.BASE_URL_VAR: "https://x/v1"}, stream=False).stream is False
    assert ChatBackend("https://x/v1", None).stream is False


def _v2_prompts():
    from va.labels import get_label_space
    from va.paths import REPO_ROOT

    causes = get_label_space("phmrc_adult_gs34").causes
    return (
        load_prompt(REPO_ROOT / "prompts" / "p5_v2.txt", causes),
        load_prompt(REPO_ROOT / "prompts" / "p6_2_v2.txt", causes),
        causes,
    )


def test_the_v2_prompts_load_with_the_causes_on_one_line_and_a_two_field_answer():
    p5, p62, causes = _v2_prompts()
    for prompt in (p5, p62):
        assert prompt.answer_fields == ("rationale", "causes")
        assert "ALLOWED CAUSES FOR ADULTS: " + "; ".join(causes) in prompt.system
        assert "ADULT GUIDANCE" in prompt.system and "PRIMARY CAUSE HIERARCHY" in prompt.system
        # The notes at the top of the file are not part of the prompt.
        assert "not frozen" not in prompt.system
        # The server-enforced answer has no reasoning field.
        schema = answer_schema(causes, prompt.answer_fields)
        assert list(schema["properties"]) == ["rationale", "causes"]
        assert schema["required"] == ["rationale", "causes"]
    assert p5.user_template == "NARRATIVE:\n{narrative}"
    assert p62.user_template == "{demographics}\n{questionnaire}\nNARRATIVE:\n{narrative}"
    assert p5.hash != p62.hash
    # The worked example's answer is a valid answer under the schema's cause list.
    import re

    example = re.search(r'^(\{"rationale".*\})$', p62.system, re.M).group(1)
    assert parse_answer(example, causes) == {
        "TB": 0.6,
        "AIDS": 0.25,
        "Lung Cancer": 0.1,
        "Pneumonia": 0.05,
    }


def test_the_two_v2_prompts_differ_only_where_the_inputs_force_it():
    p5, p62, _ = _v2_prompts()

    def shared(system):
        lines = system.splitlines()
        # Drop the INPUTS paragraph and the example's input lines; everything else must match.
        start = lines.index("INPUTS")
        end = lines.index("ANALYSIS FRAMEWORK")
        kept = lines[:start] + lines[end:]
        return [
            line
            for line in kept
            if not line.startswith(("DEMOGRAPHICS:", "QUESTIONNAIRE:", "NARRATIVE:"))
        ]

    assert shared(p5.system) == shared(p62.system)
    assert p5.answer_fields == p62.answer_fields


def test_the_answer_section_is_checked_and_v1_keeps_its_schema(tmp_path):
    base = "[system]\n{cause_list}\n[user]\n{narrative}\n"
    for bad in ("[answer]\ncauses rationale\n", "[answer]\nverdict causes\n", "[answer]\n\n"):
        (tmp_path / "p.txt").write_text(base + bad, encoding="utf-8")
        with pytest.raises(LLMError, match="answer"):
            load_prompt(tmp_path / "p.txt", CAUSES)
    (tmp_path / "p.txt").write_text(base, encoding="utf-8")
    assert load_prompt(tmp_path / "p.txt", CAUSES).answer_fields == (
        "reasoning",
        "rationale",
        "causes",
    )
    # v1's schema is unchanged by the new parameter.
    assert answer_schema(CAUSES)["required"] == ["reasoning", "rationale", "causes"]
    # A cause list on its own line stays one per line (v1's hash must not move).
    assert "AIDS\nMalaria" in load_prompt(tmp_path / "p.txt", CAUSES).system


def test_thinking_is_a_registry_switch_with_its_own_cache_key_and_server_flag(monkeypatch):
    import importlib.util

    from va.llm import MODELS, thinking_mode, thinking_request_extra
    from va.paths import REPO_ROOT

    assert MODELS["gemma4-26b-a4b"].thinking_switch and MODELS["gemma4-26b-a4b"].reasoning_parser
    assert (
        not MODELS["medgemma-27b"].thinking_switch and not MODELS["ministral3-14b"].thinking_switch
    )
    assert thinking_mode(MODELS["gemma4-26b-a4b"].request_extra) == "off"
    assert thinking_mode(thinking_request_extra(True)) == "on"
    assert thinking_mode({}) is None and thinking_mode(None) is None
    # A thinking answer never serves a plain run, and the plain key is unchanged.
    plain = CacheKey("m", "rev", "p1", "s1", Decoding(), "r001")
    assert (
        CacheKey("m", "rev", "p1", "s1", Decoding(), "r001", mode="thinking").digest()
        != plain.digest()
    )
    assert CacheKey("m", "rev", "p1", "s1", Decoding(), "r001", mode="").digest() == plain.digest()
    # The server for a model with a switch is started with its reasoning parser.
    spec = importlib.util.spec_from_file_location(
        "runpod_pod", REPO_ROOT / "scripts" / "runpod_pod.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("VA_LLM_API_KEY", "k")
    assert "--reasoning-parser gemma4" in module.start_command("gemma4-26b-a4b")
    assert "--reasoning-parser" not in module.start_command("medgemma-27b")


def test_sampled_decoding_goes_into_the_request_and_the_key_and_greedy_keys_stay_put():
    greedy = Decoding()
    assert greedy.as_dict() == {
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": 1000,
        "retry_max_tokens": 2000,
    }
    sampled = Decoding(
        temperature=1.0, top_p=0.95, top_k=64, max_tokens=8000, retry_max_tokens=8000
    )
    assert sampled.as_dict()["top_p"] == 0.95 and sampled.as_dict()["top_k"] == 64
    key = CacheKey("m", "rev", "p1", "s1", greedy, "r001")
    assert CacheKey("m", "rev", "p1", "s1", sampled, "r001").digest() != key.digest()
    transport = FakeTransport([(200, _reply("x"))])
    ChatBackend("https://host/v1", None, transport=transport).chat("m", "s", "u", decoding=sampled)
    body = transport.requests[0][2]
    assert (body["temperature"], body["top_p"], body["top_k"]) == (1.0, 0.95, 64)
    plain = FakeTransport([(200, _reply("x"))])
    ChatBackend("https://host/v1", None, transport=plain).chat("m", "s", "u", decoding=greedy)
    assert "top_p" not in plain.requests[0][2] and "top_k" not in plain.requests[0][2]
