"""The harness side of fine-tuning: settings, text sets, the fit cache, and the job runner
(docs/decisions.md ``finetune-gemma4-lora16``, ``finetune-classification-head``, ``training-pod``).

P4.2 and P6.3 train on a rented GPU pod while the harness runs here. Each fit is a **job**: the
model, the texts it reads, the training records with their cause indices, the settings, and the
records to predict. :mod:`va.finetune_worker` runs it on the pod and returns a probability for
every cause for each record it was asked to predict.

**Every result is cached** under a key that hashes everything defining the fit: model, revision,
trainer and its version, the text set, the training labels, the settings and the records
predicted. A re-run reads finished fits from the cache, so rescoring or rebuilding the site needs
no GPU (``--cache-only`` makes a missing fit an error instead of a job). A change to any of those
inputs is a new key and a new fit.

**Labels leave this machine only for the records a job trains on** (and, in a search job, for its
validation records, which are part of the same fit's training partition). The text set the pod
holds has no labels. For public PHMRC data that is fine; for private data it waits on the data
owner's ruling (``partner-processing-environment``).

The harness never starts, stops or changes a pod (``pod-control``, ``training-pod``):
:func:`pod_settings` prints what to enter in the RunPod console, and Michael starts the pod.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from va.finetune_worker import (
    BOOTSTRAP,
    DEFAULT_PORT,
    DONE,
    FAILED,
    TOKEN_ENV,
    TRAINER_VERSION,
    canonical,
    check_spec,
    spec_key,
    texts_hash,
)
from va.llm import MODELS, USER_AGENT
from va.paths import refuse_inside_repository

#: The model both fine-tuned arms start from: the checkpoint pinned for the prompted arms.
MODEL_TAG = "gemma4-26b-a4b"
MODEL = MODELS[MODEL_TAG].model
REVISION = MODELS[MODEL_TAG].revision

#: The pinned training image: Unsloth's "core" image (PyTorch 2.11, CUDA 12.8, Unsloth,
#: unsloth-zoo, PEFT, TRL), nightly of 2026-10-04, by digest.
IMAGE = (
    "unsloth/unsloth:core@sha256:07d66635105a202ca71abeffbef7f4c53acc9b43db9dc42f634c16ac01cb73d5"
)

#: The capped search of docs/pipelines.md §5: LoRA rank × learning rate, in tie-break order.
#: The rates are ``finetune-lr-grid`` (2026-10-05), lowered from §5's 1e-4 and 2e-4 after the
#: smoke test's loss jumped in epoch 4, as Gemma 4's reported gradient spikes predict.
SEARCH_RANKS = (8, 16)
SEARCH_LEARNING_RATES = (5e-5, 1e-4)

#: Where results are cached: record-level data, so never inside the repository.
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "va" / "finetune"

#: The environment variable with the worker's address (the pod's proxy URL for its port).
URL_ENV = "VA_TRAIN_URL"


class FinetuneError(RuntimeError):
    """A fit could not be run, fetched or read back."""


# -- settings ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One point of the search: a LoRA rank and a learning rate."""

    rank: int
    lr: float

    @property
    def name(self) -> str:
        return f"r{self.rank}-lr{self.lr:.0e}"

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "family": "lora", "rank": self.rank, "lr": self.lr}


SEARCH_GRID: tuple[Candidate, ...] = tuple(
    Candidate(rank, lr) for rank in SEARCH_RANKS for lr in SEARCH_LEARNING_RATES
)


@dataclass(frozen=True)
class TrainSettings:
    """What every fit of an arm shares; the search varies only rank and learning rate.

    ``alpha`` equals the rank (scale 1). The rate is constant after a warm-up of ``warmup_ratio``
    of the first epoch, so a refit with a fixed epoch count follows the search's schedule.
    Early stopping watches the validation loss with ``patience`` epochs of slack, up to
    ``max_epochs``. ``batch_size`` sequences make one optimiser step, split into micro-batches of
    at most ``micro_batch_tokens`` padded tokens. Longer texts keep their first
    ``keep_head_tokens`` tokens and their end. Gradients are clipped at ``max_grad_norm``
    (``finetune-lr-grid``), and the new classification layer learns at ``head_lr_multiplier``
    times the adapters' rate (``finetune-head-lr``).
    """

    max_seq_len: int
    batch_size: int = 16
    micro_batch_tokens: int = 16384
    max_epochs: int = 10  # finetune-epoch-limit-10 (2026-10-07); was 5
    patience: int = 1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 0.1
    head_lr_multiplier: float = 10.0
    keep_head_tokens: int = 64
    seed: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def job_config(self, candidate: Candidate, *, epochs: int | None = None) -> dict[str, Any]:
        config = {**self.as_dict(), "rank": candidate.rank, "alpha": candidate.rank}
        config["lr"] = candidate.lr
        if epochs is not None:
            config["epochs"] = int(epochs)
        return config


# -- text sets ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class TextSet:
    """What a fine-tuned arm reads for each record, under one template: no labels.

    Built once for every labelled record that has something to read, like P4.1's embedding
    cache, and uploaded once; a job names the records it uses.
    """

    template: str
    texts: Mapping[str, str]
    hash: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "hash", texts_hash(dict(self.texts)))

    def __contains__(self, record_id: object) -> bool:
        return record_id in self.texts


# -- the cache ---------------------------------------------------------------------------------


class FitCache:
    """Finished fits, one gzip JSON file per key."""

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = refuse_inside_repository(
            directory or DEFAULT_CACHE_DIR, "A fine-tuning result"
        )

    def path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json.gz"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.path(key)
        if not path.exists():
            return None
        return json.loads(gzip.decompress(path.read_bytes()))

    def put(self, key: str, result: Mapping[str, Any]) -> None:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # A temporary file of its own: two threads may save the same finished job at once (the
        # run and the early final-fit queue); the rename is atomic, so the last one simply wins.
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=key[:8], suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            fh.write(gzip.compress(canonical(dict(result))))
        os.replace(tmp, path)


# -- jobs --------------------------------------------------------------------------------------


def build_spec(
    *,
    texts: TextSet,
    causes: Sequence[str],
    train: Mapping[str, str],
    config: Mapping[str, Any],
    mode: str,
    val: Mapping[str, str] | None = None,
    score: Iterable[str] = (),
    trainer: str = "unsloth",
    model: str = MODEL,
    revision: str = REVISION,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """One job. ``train`` and ``val`` map record ids to causes; ids are sorted, so the same fit
    always has the same key."""
    index = {cause: i for i, cause in enumerate(causes)}
    spec: dict[str, Any] = {
        "model": model,
        "revision": revision,
        "trainer": trainer,
        "trainer_version": TRAINER_VERSION,
        "template": texts.template,
        "texts": texts.hash,
        "causes": list(causes),
        "mode": mode,
        "config": dict(config),
        "train": [[r, index[train[r]]] for r in sorted(train)],
        "score": sorted(score),
    }
    if val is not None:
        spec["val"] = [[r, index[val[r]]] for r in sorted(val)]
    if max_steps is not None:
        spec["max_steps"] = int(max_steps)
    check_spec(spec)
    return spec


@dataclass
class Job:
    """A submitted (or cached) fit, and a label for progress lines."""

    key: str
    spec: dict[str, Any]
    label: str
    result: dict[str, Any] | None = None


class HttpTrainer:
    """The pod's worker, over HTTP, behind a bearer token. Short requests only: a job is
    submitted, then polled, so no proxy timeout can cut a long fit."""

    def __init__(
        self,
        url: str,
        token: str,
        *,
        opener: Callable[..., Any] | None = None,
        attempts: int = 4,
        timeout: float = 120.0,
    ) -> None:
        if len(token) < 16:
            raise FinetuneError(f"{TOKEN_ENV} must hold a token of at least 16 characters")
        self.url = url.rstrip("/")
        self.token = token
        self.opener = opener or urllib.request.urlopen
        self.attempts = attempts
        self.timeout = timeout
        self._uploaded: set[str] = set()

    def _call(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        *,
        ok: tuple[int, ...] = (200,),
    ) -> tuple[int, Any]:
        last: Exception | None = None
        for attempt in range(self.attempts):
            request = urllib.request.Request(
                self.url + path,
                data=body,
                method=method,
                # RunPod's proxy (Cloudflare) refuses Python's default User-Agent: error 1010.
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "User-Agent": USER_AGENT,
                    **(headers or {}),
                },
            )
            try:
                with self.opener(request, timeout=self.timeout) as response:
                    status, raw = response.status, response.read()
                    encoding = response.headers.get("Content-Encoding")
            except urllib.error.HTTPError as exc:
                status, raw = exc.code, exc.read()
                encoding = exc.headers.get("Content-Encoding") if exc.headers else None
                if status in (502, 503, 504, 524) and attempt + 1 < self.attempts:
                    last = exc
                    time.sleep(min(30, 2 ** (attempt + 1)))
                    continue
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = exc
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            if encoding == "gzip":
                raw = gzip.decompress(raw)
            try:
                payload = json.loads(raw) if raw else {}
            except ValueError:
                text = raw[:200].decode("utf-8", "replace").strip()
                raise FinetuneError(
                    f"{method} {path}: HTTP {status}, not the worker's reply: {text!r}"
                ) from None
            if status not in ok:
                raise FinetuneError(f"{method} {path}: HTTP {status}: {payload.get('error')}")
            return status, payload
        raise FinetuneError(f"{method} {path}: the worker did not answer ({last})")

    def health(self) -> dict[str, Any]:
        return self._call("GET", "/health")[1]

    def ensure_worker(self, path: Path | None = None) -> dict[str, Any]:
        """Upload this repository's worker if the pod runs the bootstrap or an older worker."""
        path = path or Path(__file__).with_name("finetune_worker.py")
        body = path.read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        health = self.health()
        if health.get("stage") == "worker" and health.get("worker_sha256") == digest:
            return health
        status, _ = self._call("PUT", "/worker", body, {"X-Sha256": digest}, ok=(200, 409))
        if status == 409:
            # Jobs are running: the pod keeps its worker until it is idle. The job API is the
            # same, so the run goes on; the next call when the pod is idle updates it.
            return {**health, "update_deferred": True}
        for _ in range(60):
            time.sleep(2)
            try:
                health = self.health()
            except FinetuneError:
                continue
            if health.get("stage") == "worker" and health.get("worker_sha256") == digest:
                return health
        raise FinetuneError("the worker did not come up after the upload")

    def ensure_texts(self, texts: TextSet) -> None:
        if texts.hash in self._uploaded:
            return
        status, _ = self._call("GET", f"/texts/{texts.hash}", ok=(200, 404))
        if status == 404:
            body = gzip.compress(canonical(dict(texts.texts)))
            self._call("PUT", f"/texts/{texts.hash}", body, {"Content-Encoding": "gzip"})
        self._uploaded.add(texts.hash)

    def submit(self, spec: Mapping[str, Any]) -> str:
        body = gzip.compress(canonical(dict(spec)))
        _, reply = self._call(
            "POST",
            "/jobs",
            body,
            {"Content-Encoding": "gzip", "Content-Type": "application/json"},
        )
        return str(reply["key"])

    def state(self, key: str) -> dict[str, Any]:
        return self._call("GET", f"/jobs/{key}")[1]

    def result(self, key: str) -> dict[str, Any]:
        return self._call("GET", f"/jobs/{key}/result")[1]

    def cancel(self, key: str) -> dict[str, Any]:
        """Stop a queued or running job on the pod; it is marked cancelled and never requeued."""
        status, reply = self._call("DELETE", f"/jobs/{key}", ok=(200, 404))
        if status == 404:
            raise FinetuneError(f"job {key} is not on the pod")
        return reply


def trainer_from_env(environ: Mapping[str, str] | None = None) -> HttpTrainer:
    env = os.environ if environ is None else environ
    url = env.get(URL_ENV, "")
    if not url:
        raise FinetuneError(
            f"{URL_ENV} is not set: the training pod's address, "
            f"https://<pod id>-{DEFAULT_PORT}.proxy.runpod.net"
        )
    return HttpTrainer(url, env.get(TOKEN_ENV, ""))


@dataclass
class RunStats:
    """What a run's fits cost: aggregates only, never a record."""

    jobs: int = 0
    cached: int = 0
    gpu_seconds: float = 0.0
    train_tokens: int = 0

    def add(self, result: Mapping[str, Any], *, cached: bool) -> None:
        self.jobs += 1
        self.cached += int(cached)
        if not cached:
            self.gpu_seconds += float(result.get("wall_seconds") or 0.0)
            self.train_tokens += int(result.get("train_tokens") or 0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "jobs": self.jobs,
            "cached": self.cached,
            "gpu_hours": round(self.gpu_seconds / 3600, 3),
            "train_tokens": self.train_tokens,
        }


class FitRunner:
    """Submits jobs, polls them, and caches their results. Jobs started together run in
    parallel on the pod, one per GPU."""

    def __init__(
        self,
        trainer: HttpTrainer | None,
        cache: FitCache,
        *,
        cache_only: bool = False,
        poll_seconds: float = 20.0,
        report_seconds: float = 300.0,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        if trainer is None and not cache_only:
            raise FinetuneError("a fit runner needs a trainer unless it reads the cache only")
        self.trainer = trainer
        self.cache = cache
        self.cache_only = cache_only
        self.poll_seconds = poll_seconds
        self.report_seconds = report_seconds
        self.progress = progress or (lambda line: None)
        self.stats = RunStats()
        self._texts: dict[str, TextSet] = {}

    def register(self, texts: TextSet) -> None:
        self._texts[texts.hash] = texts

    def start(self, specs: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> list[Job]:
        jobs = []
        for spec, label in zip(specs, labels, strict=True):
            key = spec_key(dict(spec))
            job = Job(key=key, spec=dict(spec), label=label, result=self.cache.get(key))
            if job.result is not None:
                self.stats.add(job.result, cached=True)
            elif self.cache_only:
                raise FinetuneError(f"{label}: fit {key} is not in the cache (--cache-only)")
            else:
                assert self.trainer is not None
                texts = self._texts.get(spec["texts"])
                if texts is None:
                    raise FinetuneError(f"{label}: its text set was never registered")
                self.trainer.ensure_texts(texts)
                submitted = self.trainer.submit(spec)
                if submitted != key:
                    raise FinetuneError(f"{label}: the worker keyed the job {submitted}, not {key}")
            jobs.append(job)
        return jobs

    def wait(self, jobs: Sequence[Job]) -> list[dict[str, Any]]:
        pending = [job for job in jobs if job.result is None]
        last_report = time.monotonic()
        while pending:
            assert self.trainer is not None
            still = []
            lines = []
            for job in pending:
                state = self.trainer.state(job.key)
                if state.get("state") == DONE:
                    job.result = self.trainer.result(job.key)
                    if job.result.get("key") != job.key:
                        raise FinetuneError(f"{job.label}: the result belongs to another job")
                    self.cache.put(job.key, job.result)
                    self.stats.add(job.result, cached=False)
                    self.progress(f"{job.label}: done ({_describe(job.result)})")
                elif state.get("state") == FAILED:
                    raise FinetuneError(
                        f"{job.label}: fit {job.key} failed on the pod: {state.get('error')}\n"
                        f"{state.get('trace', '')[-1500:]}"
                    )
                else:
                    still.append(job)
                    lines.append(f"{job.label} {_progress_text(state)}")
            pending = still
            if pending and time.monotonic() - last_report >= self.report_seconds:
                self.progress(f"{len(pending)} fit(s) running or queued: " + "; ".join(lines))
                last_report = time.monotonic()
            if pending:
                time.sleep(self.poll_seconds)
        return [job.result for job in jobs if job.result is not None]

    def run(self, specs: Sequence[Mapping[str, Any]], labels: Sequence[str]) -> list[dict]:
        return self.wait(self.start(specs, labels))


def _progress_text(state: Mapping[str, Any]) -> str:
    progress = state.get("progress") or {}
    if state.get("state") != "running" or not progress:
        return f"({state.get('state', '?')})"
    parts = [f"epoch {progress.get('epoch')}"]
    if progress.get("step"):
        parts.append(f"step {progress['step']}")
    if progress.get("tokens_per_second"):
        parts.append(f"{progress['tokens_per_second']:,.0f} tok/s")
    return "(" + ", ".join(parts) + ")"


def _describe(result: Mapping[str, Any]) -> str:
    parts = [f"{float(result.get('wall_seconds') or 0) / 60:.1f} min"]
    if result.get("best_epoch"):
        parts.append(f"best epoch {result['best_epoch']}")
    if result.get("tokens_per_second"):
        parts.append(f"{result['tokens_per_second']:,.0f} tok/s")
    return ", ".join(parts)


def result_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """What a run record keeps of one fit: aggregates and checksums, never a record."""
    keys = (
        "key",
        "best_epoch",
        "epochs_trained",
        "epochs",
        "steps",
        "train_tokens",
        "train_seconds",
        "wall_seconds",
        "tokens_per_second",
        "truncated",
        "peak_memory_gb",
        "gpu",
        "versions",
        "lora",
        "adapter_sha256",
        "trainer_version",
        "phases",
    )
    return {k: result.get(k) for k in keys if k in result}


# -- the pod -----------------------------------------------------------------------------------


def bootstrap_command() -> str:
    """The pod's start command: run :data:`va.finetune_worker.BOOTSTRAP` with the image's Python."""
    encoded = base64.b64encode(BOOTSTRAP.encode("utf-8")).decode("ascii")
    return (
        "bash -c 'PY=$(command -v python3 || command -v python); "
        f'exec "$PY" -c "import base64;exec(base64.b64decode(\\"{encoded}\\"))"\''
    )


def bootstrap_cmd_json() -> str:
    """The start command as RunPod's JSON form stores it: three words, ``bash``, ``-c`` and the
    script. Stored as one word, the image's entry point runs nothing ("not found", seen
    2026-10-05)."""
    encoded = base64.b64encode(BOOTSTRAP.encode("utf-8")).decode("ascii")
    script = (
        'PY=$(command -v python3 || command -v python); exec "$PY" -c '
        f"\"import base64;exec(base64.b64decode('{encoded}'))\""
    )
    return json.dumps({"cmd": ["bash", "-c", script]})


def pod_settings(gpus: int = 4) -> list[str]:
    """What to enter in the RunPod console for the training pod. Never starts anything."""
    worker = Path(__file__).with_name("finetune_worker.py").read_bytes()
    return [
        "Training pod — enter these in the RunPod console (the harness never starts a pod):",
        f"  GPUs:                {gpus} × H100 80 GB (SXM preferred), any data centre",
        f"  Container image:     {IMAGE}",
        "  Container disk:      120 GB (the 16-bit weights, about 52 GB, load from here: the",
        "                       local disk; a volume disk loaded them at about 95 MB/s)",
        "  Volume disk:         optional, at /workspace (the worker keeps jobs and results there)",
        f"  Expose HTTP ports:   {DEFAULT_PORT}   (only this one)",
        "  Environment:",
        f"    {TOKEN_ENV} = the value in ~/.config/va/llm.env (never printed here)",
        "    HF_TOKEN       = the value in ~/.config/va/llm.env",
        "    HF_HOME        = /root/hf   (the weights on the container disk)",
        "  Container start command, as one line of text:",
        f"    {bootstrap_command()}",
        "  or, where the form stores it as JSON, three words — never one:",
        f"    {bootstrap_cmd_json()}",
        "",
        "When it is up, set in ~/.config/va/llm.env:",
        f"  {URL_ENV}=https://<pod id>-{DEFAULT_PORT}.proxy.runpod.net",
        "then: va finetune health   (uploads the worker and checks the GPUs)",
        f"The worker file's SHA-256: {hashlib.sha256(worker).hexdigest()}",
        "The bootstrap the start command decodes (va/finetune_worker.py, BOOTSTRAP):",
        *("    " + line for line in BOOTSTRAP.strip().splitlines()),
    ]
