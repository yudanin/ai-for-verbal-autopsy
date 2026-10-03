#!/usr/bin/env python3
"""Drive a RunPod pod that serves one of the pinned models (va/llm.py ``MODELS``).

Standard library only. The RunPod API key and the vLLM API key come from the environment
(``RUNPOD_API_KEY``, ``VA_LLM_API_KEY``, and ``HF_TOKEN`` for a gated model), as the harness takes
the server's key: nothing secret is written to disk or printed.

    python scripts/runpod_pod.py status [POD_ID]          what the account's pods are doing
    python scripts/runpod_pod.py command TAG              the start command for a model, to paste
    python scripts/runpod_pod.py create TAG --name NAME [--volume ID] [--gpu TYPE]
    python scripts/runpod_pod.py serve POD_ID TAG         point a pod at a model (restarts it)
    python scripts/runpod_pod.py wait POD_ID              block until the server answers /health
    python scripts/runpod_pod.py url POD_ID               the server's base URL for VA_LLM_BASE_URL
    python scripts/runpod_pod.py stop POD_ID --yes        stop (it may never resume: see below)
    python scripts/runpod_pod.py terminate POD_ID --yes   delete the pod

``stop`` and ``terminate`` refuse without ``--yes``: a pod is the operator's money, and a stopped
pod on RunPod is tied to its host, so it often cannot be started again (docs/running.md).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from va.llm import MODELS  # noqa: E402

API = "https://api.runpod.io/graphql"
DEFAULT_GPU = "NVIDIA A100-SXM4-80GB"
PORT = 8000


def api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        sys.exit("RUNPOD_API_KEY is not set (put it in ~/.config/va/llm.env)")
    return key


def graphql(query: str, variables: dict | None = None) -> dict:
    body = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    request = urllib.request.Request(
        API,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key()}",
            "User-Agent": "va-harness/0.1",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        sys.exit(f"RunPod API: HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}")
    if payload.get("errors"):
        sys.exit("RunPod API: " + "; ".join(e.get("message", "?") for e in payload["errors"]))
    return payload["data"]


#: Where the weights go. The network volume (200 GB since 2026-10-03, mounted at /workspace)
#: keeps every model across restarts and image switches, so a switch costs a load, not a
#: download. The container disk is recreated whenever the image changes, which made every
#: switch download 50 to 56 GB again (2026-10-02/03).
VOLUME_DIR = "/workspace/hf"
CONTAINER_DIR = "/hf"


def start_command(
    tag: str, download_dir: str = VOLUME_DIR, max_model_len: int | None = None
) -> str:
    """The container start command for a model: the arguments after the image's ``vllm serve``.
    ``max_model_len`` overrides the registry's window (a thinking run needs a longer one)."""
    served = MODELS[tag]
    key = os.environ.get("VA_LLM_API_KEY")
    if not key:
        sys.exit("VA_LLM_API_KEY is not set (put it in ~/.config/va/llm.env)")
    parts = [
        served.model,
        "--revision",
        served.revision,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--api-key",
        key,
        "--download-dir",
        download_dir,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len or served.max_model_len),
        "--gpu-memory-utilization",
        "0.90",
    ]
    if served.reasoning_parser:
        # Splits the model's private reasoning from its answer, so the JSON schema is enforced on
        # the answer alone. Harmless when a run keeps thinking off.
        parts += ["--reasoning-parser", served.reasoning_parser]
    return " ".join(shlex.quote(p) for p in parts)


def env_for(tag: str) -> list[dict[str, str]]:
    """The container's environment: the Hugging Face token whenever one is set, not only for a
    gated model. Every image switch downloads the weights afresh (the container disk is
    recreated), and the Hub throttles anonymous downloads: the pod's own log warned
    "unauthenticated requests ... set a HF_TOKEN to enable higher rate limits and faster
    downloads", Ministral took 28 minutes to download, and Gemma 4's download never finished
    (2026-10-03). A gated model still requires the token."""
    env = [{"key": "HF_HUB_ENABLE_HF_TRANSFER", "value": "0"}]
    token = os.environ.get("HF_TOKEN")
    if MODELS[tag].gated and not token:
        sys.exit(f"{tag} is gated on Hugging Face: set HF_TOKEN (accept the model's terms first)")
    if token:
        env.append({"key": "HF_TOKEN", "value": token})
    return env


def cmd_status(pod_id: str | None) -> None:
    data = graphql(
        "{ myself { pods { id name desiredStatus imageName machine { gpuDisplayName } "
        "runtime { uptimeInSeconds } } } }"
    )
    for pod in data["myself"]["pods"]:
        if pod_id and pod["id"] != pod_id:
            continue
        uptime = (pod.get("runtime") or {}).get("uptimeInSeconds")
        print(
            f"{pod['id']}  {pod['desiredStatus']:8s}  {pod['machine']['gpuDisplayName']:10s}  "
            f"{pod['imageName']}  {pod['name']}  up {uptime or 0}s"
        )


def cmd_create(tag: str, name: str, volume: str | None, gpu: str, disk: int) -> None:
    served = MODELS[tag]
    variables = {
        "input": {
            "cloudType": "SECURE",
            "gpuCount": 1,
            "gpuTypeId": gpu,
            "name": name,
            "imageName": served.image,
            "dockerArgs": start_command(tag),
            "containerDiskInGb": disk,
            "volumeInGb": 0 if volume else 60,
            "volumeMountPath": "/workspace",
            "ports": f"{PORT}/http",
            "env": env_for(tag),
            **({"networkVolumeId": volume} if volume else {}),
        }
    }
    data = graphql(
        "mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) "
        "{ id name desiredStatus imageName machine { gpuDisplayName } } }",
        variables,
    )
    pod = data["podFindAndDeployOnDemand"]
    print(
        f"created {pod['id']} ({pod['name']}) on {pod['machine']['gpuDisplayName']}, "
        f"{pod['imageName']}"
    )
    print(f"serving {served.model} @ {served.revision[:8]} ({tag})")


def cmd_serve(
    pod_id: str, tag: str, disk: int, download_dir: str, max_model_len: int | None = None
) -> None:
    """Point a pod at a model. The container is restarted with the model's image and command;
    the weights go to ``download_dir``, by default the network volume, where every model stays
    for the next switch."""
    served = MODELS[tag]
    variables = {
        "input": {
            "podId": pod_id,
            "imageName": served.image,
            "dockerArgs": start_command(tag, download_dir, max_model_len),
            "containerDiskInGb": disk,
            "volumeInGb": 0,
            "ports": f"{PORT}/http",
            "env": env_for(tag),
        }
    }
    data = graphql(
        "mutation($input: PodEditJobInput!) { podEditJob(input: $input) "
        "{ id imageName desiredStatus } }",
        variables,
    )
    pod = data["podEditJob"]
    print(
        f"{pod['id']} now {pod['imageName']}, {pod['desiredStatus']}; "
        f"serving {served.model} ({tag})"
    )


def base_url(pod_id: str) -> str:
    return f"https://{pod_id}-{PORT}.proxy.runpod.net/v1"


def cmd_wait(pod_id: str, minutes: int) -> None:
    url = base_url(pod_id).rsplit("/v1", 1)[0] + "/health"
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "va-harness/0.1"}), timeout=10
            ) as response:
                code = response.status
        except urllib.error.HTTPError as exc:
            code = exc.code
        except (urllib.error.URLError, OSError):
            code = 0
        print(f"{time.strftime('%H:%M:%S')} /health -> {code}", flush=True)
        if code == 200:
            print(base_url(pod_id))
            return
        time.sleep(30)
    sys.exit(f"the server did not answer within {minutes} minutes")


def cmd_stop(pod_id: str, terminate: bool, yes: bool) -> None:
    what = "terminate" if terminate else "stop"
    if not yes:
        sys.exit(f"refusing to {what} {pod_id} without --yes (a stopped pod may never start again)")
    mutation = "podTerminate" if terminate else "podStop"
    fields = "" if terminate else " { id desiredStatus }"
    data = graphql(f'mutation {{ {mutation}(input: {{podId: "{pod_id}"}}){fields} }}')
    print(f"{what}: {data.get(mutation)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("status")
    s.add_argument("pod_id", nargs="?")
    c = sub.add_parser("command")
    c.add_argument("tag", choices=sorted(MODELS))
    c.add_argument("--with-key", action="store_true", help="print the real API key, not ••••")
    cr = sub.add_parser("create")
    cr.add_argument("tag", choices=sorted(MODELS))
    cr.add_argument("--name", required=True)
    cr.add_argument("--volume", help="network volume id to mount at /workspace (weights persist)")
    cr.add_argument("--gpu", default=DEFAULT_GPU)
    cr.add_argument(
        "--disk", type=int, default=80, help="container disk GB (weights when no volume)"
    )
    sv = sub.add_parser("serve")
    sv.add_argument("pod_id")
    sv.add_argument("tag", choices=sorted(MODELS))
    sv.add_argument("--disk", type=int, default=50, help="container disk GB (default 50)")
    sv.add_argument(
        "--download-dir",
        default=VOLUME_DIR,
        help=f"where the weights go (default {VOLUME_DIR}, the network volume; "
        f"{CONTAINER_DIR} is the container disk, recreated at every image switch)",
    )
    sv.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="the server's context window in tokens (default: the registry's, 8192)",
    )
    w = sub.add_parser("wait")
    w.add_argument("pod_id")
    w.add_argument("--minutes", type=int, default=40)
    u = sub.add_parser("url")
    u.add_argument("pod_id")
    for name in ("stop", "terminate"):
        p = sub.add_parser(name)
        p.add_argument("pod_id")
        p.add_argument("--yes", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "status":
        cmd_status(args.pod_id)
    elif args.command == "command":
        line = start_command(args.tag)
        if not args.with_key:
            line = line.replace(os.environ.get("VA_LLM_API_KEY", "\0"), "••••")
        print(line)
    elif args.command == "create":
        cmd_create(args.tag, args.name, args.volume, args.gpu, args.disk)
    elif args.command == "serve":
        cmd_serve(args.pod_id, args.tag, args.disk, args.download_dir, args.max_model_len)
    elif args.command == "wait":
        cmd_wait(args.pod_id, args.minutes)
    elif args.command == "url":
        print(base_url(args.pod_id))
    else:
        cmd_stop(args.pod_id, args.command == "terminate", args.yes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
