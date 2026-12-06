"""Optional ReAct-style control plane. The model selects tools; local code runs them.

The agent receives stage names/statuses only, never dataset rows, file paths, raw logs,
probability vectors, narratives, or model artifacts. Operator-typed text is sent as typed.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from va.workflow import Workflow, plan, run, status, summary

SYSTEM = """You operate one preconfigured verbal-autopsy evaluation workflow.
Use tools for facts. Use run_pipeline only when the operator explicitly asks to run it.
The scope and input files are set locally and cannot be changed in chat. There is no shell
or file-reading tool. You cannot run saved-model inference or certify a clinical diagnosis.
Do not ask for patient records, narratives, identifiers, paths, or secrets in chat.
A failed stage stops the workflow. Describe success only after the tool reports success.
Only one pipeline execution is allowed per chat session. Explain a failure from its stage
and exit code; direct the operator to inspect local logs for detail, without pasting them.
"""

TOOLS = [
    {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    }
    for name, description in (
        ("plan_pipeline", "List configured stage names without running them."),
        ("run_pipeline", "Run the locally configured workflow once, only on explicit request."),
        ("get_run_status", "Get stage statuses for this session's last run."),
    )
]


class Agent:
    def __init__(self, workflow: Workflow) -> None:
        self.workflow = workflow
        self.directory = None
        self.run_requested = False

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        if not isinstance(arguments, dict) or arguments:
            return {"error": "tools accept no arguments; configuration is set locally"}
        if name == "plan_pipeline":
            return {
                "kind": "evaluation-workflow",
                "stages": [s.name for s in plan(self.workflow, self.workflow.output)],
            }
        if name == "get_run_status":
            return (
                {"status": "not_started"}
                if self.directory is None
                else summary(status(self.directory))
            )
        if name == "run_pipeline":
            if self.run_requested:
                return {"error": "one execution per session; start a new session to rerun"}
            self.run_requested = True
            self.directory = run(self.workflow)
            return summary(status(self.directory))
        return {"error": "unknown tool"}


def request(payload: dict[str, Any], key: str) -> dict[str, Any]:
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        # Do not echo API bodies or headers; they can include request text or secrets.
        raise RuntimeError(f"agent API returned HTTP {exc.code}") from None
    except urllib.error.URLError:
        raise RuntimeError("agent API connection failed") from None


def turn(
    messages: list[dict[str, Any]],
    agent: Agent,
    *,
    model: str,
    send: Callable[[dict[str, Any]], dict[str, Any]],
    emit: Callable[[str], None] = print,
    max_steps: int = 8,
) -> None:
    """Bounded tool loop using public text and tool blocks, without storing reasoning traces."""
    for _ in range(max_steps):
        response = send(
            {
                "model": model,
                "max_tokens": 1024,
                "system": SYSTEM,
                "tools": TOOLS,
                "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
                "messages": messages,
            }
        )
        content = response.get("content", [])
        calls = [b for b in content if b.get("type") == "tool_use"]
        if response.get("stop_reason") == "max_tokens":
            raise RuntimeError("agent response was truncated; no tools were executed")
        # Accept only the public blocks supported by this loop.
        if not content or any(b.get("type") not in ("text", "tool_use") for b in content):
            raise RuntimeError("agent returned unsupported content")
        messages.append({"role": "assistant", "content": content})
        for block in content:
            if block.get("type") == "text":
                emit(block["text"])
        if not calls:
            return
        results = []
        for call in calls:
            try:
                result = agent.call(call.get("name", ""), call.get("input"))
            except Exception as exc:
                result = {"error": "local tool failed", "error_type": type(exc).__name__}
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call["id"],
                    "content": json.dumps(result),
                    "is_error": "error" in result,
                }
            )
        messages.append({"role": "user", "content": results})
    raise RuntimeError("agent step limit reached; inspect local status before another request")


def chat(workflow: Workflow, *, model: str | None) -> int:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key or not model:
        raise ValueError("set ANTHROPIC_API_KEY and ANTHROPIC_MODEL (or pass --model)")
    agent = Agent(workflow)
    messages: list[dict[str, Any]] = []
    print("VA workflow agent. Type quit to exit.")
    print("Typed chat goes to Anthropic. Do not enter patient data, logs, or secrets.")
    print("Tools expose stage metadata only. One local workflow run is allowed per session.")
    while True:
        try:
            prompt = input("va> ").strip()
        except EOFError:
            return 0
        if prompt.lower() in ("quit", "exit"):
            return 0
        if not prompt:
            continue
        messages.append({"role": "user", "content": prompt})
        try:
            turn(messages, agent, model=model, send=lambda payload: request(payload, key))
        except (OSError, ValueError, RuntimeError) as exc:
            print(str(exc))
            # A broken turn must not leave orphan tool calls in the next API request.
            messages.clear()
