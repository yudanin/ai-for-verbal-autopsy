"""The fine-tuning worker: runs P4.2 and P6.3 fits on a GPU pod (docs/decisions.md
``finetune-gemma4-lora16``, ``finetune-classification-head``, ``training-pod``).

This file is the whole of the pod side. It imports nothing from ``va``, so the harness can
upload it to a pod as one file (:mod:`va.finetune` does, through the bootstrap below), and the
harness's tests can run it on a CPU with the stand-in trainer.

**What a fit is.** A job names the model and its revision, the texts it reads (by the hash of a
text set uploaded earlier), the record ids it trains on with their cause indices, the settings,
and the records it predicts. It never holds a label of a record it predicts. Two modes:

* ``search``: train on ``train``, check ``val`` after every epoch, stop early on the validation
  loss, and return the validation predictions of the best epoch with that epoch number.
* ``fixed``: train for exactly ``epochs`` epochs (or ``max_steps`` steps, for the smoke test),
  then predict ``score``.

**How it trains** (the ``unsloth`` trainer): Gemma 4 in 16-bit through Unsloth's ``FastModel``,
LoRA adapters on the language layers' attention and MLP modules, a linear classification layer
over the last token's hidden state (one forward pass gives all the cause probabilities), the
layer's bias started at the training records' log cause frequencies. Plain AdamW at a constant
rate after a short warm-up, so a fixed-epoch refit follows the same schedule as the search it
copies. The ``fake`` trainer stands in for it on a CPU: deterministic, label-aware, fast.

**How it serves.** ``serve`` runs a small HTTP API behind a bearer token, one job at a time per
GPU, each job in its own process so a fit's memory is freed when it ends. Jobs, texts and results
live under ``--root``; a restarted worker requeues jobs that were running.

**The bootstrap.** A pod starts with :data:`BOOTSTRAP` as its command (``va finetune
pod-settings`` prints it). It answers ``/health`` and accepts one upload of this file, checks its
SHA-256, and replaces itself with ``serve``. The repository is private, so the pod cannot fetch
the worker; the harness hands it over instead.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

#: Bumped whenever a change alters what a fit computes. It is part of every job's key, so a
#: changed trainer never answers from a cached result of the old one.
TRAINER_VERSION = "2"

#: The trainers a job may name.
TRAINERS = ("unsloth", "fake")

#: The environment variable holding the bearer token both sides share.
TOKEN_ENV = "VA_TRAIN_TOKEN"

#: The port the worker listens on. Not 8000 or 8888: the Unsloth image's own Studio and Jupyter
#: may sit there, and only this port is exposed on the pod.
DEFAULT_PORT = 8001

#: Job states.
QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"


# -- keys --------------------------------------------------------------------------------------


def canonical(obj: Any) -> bytes:
    """The one JSON encoding both sides hash."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def spec_key(spec: dict[str, Any]) -> str:
    """A job's key: the hash of everything that defines the fit."""
    return hashlib.sha256(canonical(spec)).hexdigest()[:32]


def texts_hash(texts: dict[str, str]) -> str:
    return hashlib.sha256(canonical(texts)).hexdigest()[:32]


def check_spec(spec: dict[str, Any]) -> None:
    """Refuse a job that could train on a record it predicts, or that is malformed."""
    for field in ("model", "revision", "trainer", "texts", "causes", "train", "config", "mode"):
        if field not in spec:
            raise ValueError(f"the job has no {field!r}")
    if spec["trainer"] not in TRAINERS:
        raise ValueError(f"unknown trainer {spec['trainer']!r}")
    n = len(spec["causes"])
    train_ids = [r for r, _ in spec["train"]]
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("the job trains on a record twice")
    for _, label in [*spec["train"], *spec.get("val", [])]:
        if not (isinstance(label, int) and 0 <= label < n):
            raise ValueError(f"cause index {label!r} is outside the {n} causes")
    trained = set(train_ids)
    score = list(spec.get("score", []))
    if trained & set(score):
        raise ValueError("the job predicts a record it trains on")
    if spec["mode"] == "search":
        val = [r for r, _ in spec.get("val", [])]
        if not val:
            raise ValueError("a search job needs validation records")
        if trained & set(val):
            raise ValueError("a search job validates on a record it trains on")
        if score and score != val:
            raise ValueError("a search job predicts exactly its validation records")
    elif spec["mode"] == "fixed":
        if spec.get("val"):
            raise ValueError("a fixed job has no validation records")
        config = spec["config"]
        if not (config.get("epochs") or spec.get("max_steps")):
            raise ValueError("a fixed job needs an epoch count (or max_steps, for a smoke test)")
    else:
        raise ValueError(f"unknown mode {spec['mode']!r}")


# -- trainers ----------------------------------------------------------------------------------


def _softmax(row: list[float]) -> list[float]:
    top = max(row)
    exps = [math.exp(x - top) for x in row]
    total = sum(exps)
    return [x / total for x in exps]


def _log_frequencies(labels: list[int], n: int) -> list[float]:
    counts = [1.0] * n  # add-one, so no cause starts at minus infinity
    for label in labels:
        counts[label] += 1
    total = sum(counts)
    return [math.log(c / total) for c in counts]


def train_fake(spec: dict[str, Any], texts: dict[str, str], status) -> dict[str, Any]:
    """The CPU stand-in: a bag-of-words nearest-cause model, deterministic per job.

    It learns which cause each word goes with on the training records, and its "best epoch"
    depends on the settings, so a search has something to choose between. Nothing here is a
    model of Gemma 4; it exercises the plumbing.
    """
    started = time.time()
    n = len(spec["causes"])
    config = spec["config"]
    if config.get("fake_seconds"):  # a slow stand-in job, for testing cancellation
        time.sleep(float(config["fake_seconds"]))
    weights: dict[str, list[float]] = {}
    for record, label in spec["train"]:
        for word in set(texts[record].lower().split()):
            weights.setdefault(word, [0.0] * n)[label] += 1.0
    prior = _log_frequencies([label for _, label in spec["train"]], n)
    sharp = 1.0 + float(config.get("rank", 8)) / 8.0

    def predict(ids: list[str]) -> list[list[float]]:
        out = []
        for record in ids:
            logits = list(prior)
            for word in set(texts[record].lower().split()):
                for c, w in enumerate(weights.get(word, ())):
                    logits[c] += sharp * w / (1.0 + w)
            out.append(_softmax(logits))
        return out

    tokens = sum(len(texts[r].split()) for r, _ in spec["train"])
    epochs_log = []
    if spec["mode"] == "search":
        val_ids = [r for r, _ in spec["val"]]
        val_labels = [label for _, label in spec["val"]]
        probs = predict(val_ids)
        pairs = list(zip(probs, val_labels, strict=True))
        loss = -sum(math.log(max(p[y], 1e-12)) for p, y in pairs) / len(pairs)
        agree = sum(max(range(n), key=p.__getitem__) == y for p, y in pairs)
        best = 1 + (int(config.get("rank", 8)) + int(round(float(config["lr"]) * 1e5))) % 3
        for epoch in range(1, best + 2):
            epochs_log.append(
                {
                    "epoch": epoch,
                    "val_loss": loss + 0.01 * abs(epoch - best),
                    "val_agreement": agree / len(probs),
                }
            )
            status({"epoch": epoch})
        score_ids, score_probs, epochs = val_ids, probs, best
    else:
        epochs = int(config.get("epochs") or 1)
        score_ids = list(spec.get("score", []))
        score_probs = predict(score_ids)
        status({"epoch": epochs})
    seconds = max(time.time() - started, 1e-6)
    return {
        "score": score_ids,
        "probs": score_probs,
        "best_epoch": epochs if spec["mode"] == "search" else None,
        "epochs_trained": len(epochs_log) or epochs,
        "epochs": epochs_log,
        "train_tokens": tokens * max(len(epochs_log), epochs),
        "train_seconds": seconds,
        "tokens_per_second": tokens / seconds,
        "truncated": 0,
        "peak_memory_gb": 0.0,
        "gpu": "cpu (fake trainer)",
        "versions": {"python": sys.version.split()[0]},
        "lora": {"modules": {}, "trainable_parameters": 0},
        "adapter_sha256": hashlib.sha256(canonical(spec)).hexdigest(),
    }


def _text_backbone(model: Any) -> Any:
    """The decoder stack under the adapters, so the forward pass never builds the vocabulary
    logits. Gemma 4 is multimodal; its text model sits under ``language_model``."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    candidates = []
    for path in ("model.language_model", "language_model", "model.model", "model"):
        node = base
        for part in path.split("."):
            node = getattr(node, part, None)
            if node is None:
                break
        if node is not None:
            candidates.append(node)
    for node in candidates:
        if hasattr(node, "layers") and hasattr(node, "config"):
            return node
    raise RuntimeError(f"no decoder stack found under {type(base).__name__}")


def _lora_census(model: Any) -> dict[str, Any]:
    """Which parts of the model carry trainable adapter weights: the smoke test's check that the
    adapters reached the experts."""
    by_kind: dict[str, int] = {}
    total = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        total += param.numel()
        lowered = name.lower()
        if "expert" in lowered:
            kind = "experts"
        elif any(k in lowered for k in ("q_proj", "k_proj", "v_proj", "o_proj", "attn")):
            kind = "attention"
        elif any(k in lowered for k in ("mlp", "gate_proj", "up_proj", "down_proj")):
            kind = "mlp"
        elif "vision" in lowered or "audio" in lowered:
            kind = "vision_or_audio"
        else:
            kind = "other"
        by_kind[kind] = by_kind.get(kind, 0) + param.numel()
    return {"modules": by_kind, "trainable_parameters": total}


def train_unsloth(spec: dict[str, Any], texts: dict[str, str], status) -> dict[str, Any]:
    """One fit of Gemma 4 with 16-bit LoRA and a classification layer, on one GPU."""
    job_started = time.time()
    from unsloth import FastModel  # noqa: I001  (Unsloth patches transformers: import it first)

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    config = spec["config"]
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    n_causes = len(spec["causes"])

    # Where a job's time goes before training (reported, never part of what a fit computes).
    phases: dict[str, float] = {}
    clock = job_started

    def lap(name: str) -> None:
        nonlocal clock
        now = time.time()
        phases[name] = round(now - clock, 1)
        clock = now

    lap("imports")
    path = snapshot_download(
        spec["model"], revision=spec["revision"], token=os.environ.get("HF_TOKEN") or None
    )
    lap("download_check")
    model, processor = FastModel.from_pretrained(
        model_name=path,
        max_seq_length=int(config["max_seq_len"]),
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_8bit=False,
        full_finetuning=False,
    )
    lap("load_model")
    peft_args = dict(
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=int(config["rank"]),
        lora_alpha=int(config["alpha"]),
        lora_dropout=0.0,
        bias="none",
        random_state=seed,
    )
    try:
        model = FastModel.get_peft_model(model, use_gradient_checkpointing="unsloth", **peft_args)
    except TypeError:  # an Unsloth version without the argument checkpoints by default
        model = FastModel.get_peft_model(model, **peft_args)
    tokenizer = getattr(processor, "tokenizer", processor)
    backbone = _text_backbone(model)
    hidden = int(backbone.config.hidden_size)
    lap("adapters")
    census = _lora_census(model)
    print(f"backbone {type(backbone).__name__}, hidden {hidden}; adapters {census}", flush=True)

    train_ids = [r for r, _ in spec["train"]]
    train_labels = [label for _, label in spec["train"]]
    head = torch.nn.Linear(hidden, n_causes).to(device=device, dtype=torch.float32)
    torch.nn.init.normal_(head.weight, std=0.01)
    with torch.no_grad():
        head.bias.copy_(torch.tensor(_log_frequencies(train_labels, n_causes)))

    max_len = int(config["max_seq_len"])
    keep_head = int(config.get("keep_head_tokens", 64))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    truncated = 0
    encoded: dict[str, list[int]] = {}

    def encode(record: str) -> list[int]:
        nonlocal truncated
        if record not in encoded:
            ids = tokenizer(texts[record], add_special_tokens=True)["input_ids"]
            if len(ids) > max_len:
                # Keep the start (the demographics) and the end (the narrative).
                truncated += 1
                ids = ids[:keep_head] + ids[len(ids) - (max_len - keep_head) :]
            encoded[record] = ids
        return encoded[record]

    budget = int(config["micro_batch_tokens"])

    def micro_batches(records: list[str]) -> list[list[str]]:
        ordered = sorted(records, key=lambda r: len(encode(r)))
        out: list[list[str]] = []
        current: list[str] = []
        longest = 0
        for record in ordered:
            length = len(encode(record))
            if current and max(longest, length) * (len(current) + 1) > budget:
                out.append(current)
                current, longest = [], 0
            current.append(record)
            longest = max(longest, length)
        if current:
            out.append(current)
        return out

    def pooled(records: list[str]) -> Any:
        seqs = [encode(r) for r in records]
        width = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        input_ids, mask = input_ids.to(device), mask.to(device)
        states = backbone(input_ids=input_ids, attention_mask=mask).last_hidden_state
        last = mask.sum(dim=1) - 1
        return states[torch.arange(len(seqs), device=device), last].float()

    def predict(records: list[str]) -> list[list[float]]:
        model.eval()
        out: dict[str, list[float]] = {}
        with torch.no_grad():
            for batch in micro_batches(records):
                probs = torch.softmax(head(pooled(batch)), dim=-1).cpu().tolist()
                out.update(zip(batch, probs, strict=True))
        model.train()
        return [out[r] for r in records]

    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_scale = float(config.get("head_lr_multiplier", 1.0))
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "scale": 1.0},
            {"params": list(head.parameters()), "scale": head_scale},
        ],
        lr=float(config["lr"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )
    batch_size = int(config["batch_size"])
    steps_per_epoch = math.ceil(len(train_ids) / batch_size)
    warmup = max(1, int(float(config.get("warmup_ratio", 0.03)) * steps_per_epoch))
    clip = float(config["max_grad_norm"])
    rng = random.Random(seed)
    label_of = dict(spec["train"])
    loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")

    search = spec["mode"] == "search"
    max_epochs = int(config["max_epochs"]) if search else int(config.get("epochs") or 10**6)
    max_steps = spec.get("max_steps")
    patience = int(config.get("patience", 1))
    val = spec.get("val", [])
    val_ids = [r for r, _ in val]
    val_labels = torch.tensor([label for _, label in val], dtype=torch.long)
    epochs_log: list[dict[str, Any]] = []
    best_epoch, best_loss, best_probs = 0, float("inf"), None
    step, train_tokens = 0, 0
    for record in [*train_ids, *val_ids]:
        encode(record)
    lap("tokenize")
    torch.cuda.reset_peak_memory_stats()
    model.train()
    started = time.time()
    for epoch in range(1, max_epochs + 1):
        order = list(train_ids)
        rng.shuffle(order)
        for b in range(0, len(order), batch_size):
            batch = order[b : b + batch_size]
            lr_scale = min(1.0, (step + 1) / warmup)
            for group in optimizer.param_groups:
                group["lr"] = float(config["lr"]) * lr_scale * group["scale"]
            for micro in micro_batches(batch):
                logits = head(pooled(micro))
                target = torch.tensor([label_of[r] for r in micro], device=device)
                loss = loss_fn(logits, target) / len(batch)
                loss.backward()
                train_tokens += sum(len(encode(r)) for r in micro)
            torch.nn.utils.clip_grad_norm_([*lora_params, *head.parameters()], clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                elapsed = time.time() - started
                status(
                    {
                        "epoch": epoch,
                        "step": step,
                        "steps_per_epoch": steps_per_epoch,
                        "tokens_per_second": train_tokens / max(elapsed, 1e-6),
                    }
                )
            if max_steps and step >= int(max_steps):
                break
        entry: dict[str, Any] = {"epoch": epoch, "steps": step}
        if search:
            probs = predict(val_ids)
            p = torch.tensor(probs)
            loss_v = float(torch.nn.functional.nll_loss(torch.log(p.clamp_min(1e-12)), val_labels))
            agreement = float((p.argmax(dim=1) == val_labels).float().mean())
            entry.update({"val_loss": loss_v, "val_agreement": agreement})
            if loss_v < best_loss - 1e-4:
                best_epoch, best_loss, best_probs = epoch, loss_v, probs
        epochs_log.append(entry)
        status({"epoch": epoch, "step": step})
        if max_steps and step >= int(max_steps):
            break
        if search and epoch - best_epoch >= patience:
            break
    train_seconds = time.time() - started

    if search:
        if best_probs is None:  # the loss never improved (or was not finite): keep the last epoch
            best_epoch, best_probs = len(epochs_log), predict(val_ids)
        score_ids, score_probs = val_ids, best_probs
    else:
        score_ids = list(spec.get("score", []))
        score_probs = predict(score_ids) if score_ids else []

    digest = hashlib.sha256()
    state = {**{f"lora.{k}": v for k, v in model.state_dict().items() if "lora" in k}}
    state.update({f"head.{k}": v for k, v in head.state_dict().items()})
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(state[name].detach().float().cpu().numpy().tobytes())

    import importlib.metadata as md

    versions = {"python": sys.version.split()[0], "cuda": torch.version.cuda}
    for package in ("torch", "transformers", "peft", "unsloth", "unsloth_zoo", "huggingface_hub"):
        try:
            versions[package] = md.version(package)
        except md.PackageNotFoundError:
            versions[package] = None
    return {
        "score": score_ids,
        "probs": score_probs,
        "best_epoch": best_epoch if search else None,
        "epochs_trained": len(epochs_log),
        "epochs": epochs_log,
        "steps": step,
        "train_tokens": train_tokens,
        "train_seconds": train_seconds,
        "tokens_per_second": train_tokens / max(train_seconds, 1e-6),
        "truncated": truncated,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        "gpu": torch.cuda.get_device_name(0),
        "versions": versions,
        "lora": census,
        "adapter_sha256": digest.hexdigest(),
        "phases": phases,
    }


def run_job(job_dir: Path, texts_dir: Path) -> None:
    """Run one job in this process and write its result or its failure."""
    spec = json.loads((job_dir / "spec.json").read_text(encoding="utf-8"))

    def status(update: dict[str, Any]) -> None:
        _write_json(job_dir / "progress.json", {**update, "at": time.time()})

    try:
        check_spec(spec)
        texts = _read_texts(texts_dir, spec["texts"])
        needed = [r for r, _ in spec["train"]] + [r for r, _ in spec.get("val", [])]
        missing = [r for r in [*needed, *spec.get("score", [])] if r not in texts]
        if missing:
            raise ValueError(f"{len(missing)} record(s) of the job are not in its text set")
        trainer = train_unsloth if spec["trainer"] == "unsloth" else train_fake
        started = time.time()
        result = trainer(spec, texts, status)
        result["key"] = spec_key(spec)
        result["wall_seconds"] = time.time() - started
        result["trainer_version"] = TRAINER_VERSION
        _write_gz(job_dir / "result.json.gz", result)
        _write_json(job_dir / "state.json", {"state": DONE, "at": time.time()})
    except Exception as exc:  # noqa: BLE001 — every failure is reported back, not swallowed
        _write_json(
            job_dir / "state.json",
            {
                "state": FAILED,
                "at": time.time(),
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc()[-4000:],
            },
        )


# -- storage -----------------------------------------------------------------------------------


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(path)


def _write_gz(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(gzip.compress(canonical(obj)))
    tmp.replace(path)


def _read_texts(texts_dir: Path, digest: str) -> dict[str, str]:
    path = texts_dir / f"{digest}.json.gz"
    if not path.exists():
        raise ValueError(f"text set {digest} was never uploaded")
    return json.loads(gzip.decompress(path.read_bytes()))


# -- the server --------------------------------------------------------------------------------


class Worker:
    """The job queue: one slot per GPU, each job in its own process."""

    def __init__(self, root: Path, slots: int) -> None:
        self.root = root
        self.jobs = root / "jobs"
        self.texts = root / "texts"
        self.jobs.mkdir(parents=True, exist_ok=True)
        self.texts.mkdir(parents=True, exist_ok=True)
        self.slots = slots
        self.lock = threading.Lock()
        self.running: dict[int, str] = {}
        self.processes: dict[str, subprocess.Popen] = {}
        # A worker that restarts finds its running jobs orphaned: queue them again.
        for job in self.jobs.iterdir():
            state = self.state(job.name)
            if state.get("state") == RUNNING:
                _write_json(job / "state.json", {"state": QUEUED, "at": time.time()})

    def state(self, key: str) -> dict[str, Any]:
        """A job's state. A job this worker is running is RUNNING whatever its file says: the
        file can read back stale on a network store (/workspace on RunPod, seen 2026-10-07,
        when two running jobs read as queued)."""
        path = self.jobs / key / "state.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if key in getattr(self, "running", {}).values() and state.get("state") != FAILED:
            state = {**state, "state": RUNNING}
        return state

    def submit(self, spec: dict[str, Any]) -> tuple[str, str]:
        check_spec(spec)
        key = spec_key(spec)
        job = self.jobs / key
        with self.lock:
            state = self.state(key).get("state")
            if state in (QUEUED, RUNNING, DONE):
                return key, state
            job.mkdir(exist_ok=True)
            _write_json(job / "spec.json", spec)
            (job / "progress.json").unlink(missing_ok=True)
            _write_json(job / "state.json", {"state": QUEUED, "at": time.time()})
        return key, QUEUED

    def next_job(self) -> str | None:
        queued = []
        active = set(self.running.values())
        for job in self.jobs.iterdir():
            if job.name in active:  # never start a job that is already running
                continue
            state = self.state(job.name)
            if state.get("state") == QUEUED:
                queued.append((state.get("at", 0), job.name))
        return min(queued)[1] if queued else None

    def loop(self) -> None:
        while True:
            with self.lock:
                free = [s for s in range(self.slots) if s not in self.running]
                key = self.next_job() if free else None
                if key is not None:
                    slot = free[0]
                    self.running[slot] = key
                    _write_json(
                        self.jobs / key / "state.json",
                        {"state": RUNNING, "at": time.time(), "gpu": slot},
                    )
            if key is None:
                time.sleep(0.2)
                continue
            threading.Thread(target=self._run, args=(slot, key), daemon=True).start()

    def _run(self, slot: int, key: str) -> None:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(slot))
        command = [sys.executable, os.path.abspath(__file__), "train"]
        command += ["--job", str(self.jobs / key), "--texts", str(self.texts)]
        # A local working folder: Unsloth writes its compiled kernels to the working folder, and
        # /workspace on a RunPod pod is a network store (slow imports, measured 2026-10-05).
        workdir = Path(tempfile.gettempdir()) / f"va-train-gpu{slot}"
        workdir.mkdir(parents=True, exist_ok=True)
        with (self.jobs / key / "log.txt").open("ab") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=log, cwd=workdir)
            with self.lock:
                self.processes[key] = process
            code = process.wait()
        with self.lock:
            self.processes.pop(key, None)
        if code != 0 and self.state(key).get("state") == RUNNING:
            tail = (self.jobs / key / "log.txt").read_bytes()[-3000:].decode("utf-8", "replace")
            _write_json(
                self.jobs / key / "state.json",
                {"state": FAILED, "at": time.time(), "error": f"exit {code}", "trace": tail},
            )
        with self.lock:
            self.running.pop(slot, None)

    def cancel(self, key: str) -> dict[str, Any] | None:
        """Stop a queued or running job: mark it cancelled first, so it is never requeued, then
        end its training process. A finished job is left as it is."""
        with self.lock:
            state = self.state(key)
            if not state:
                return None
            if state.get("state") in (QUEUED, RUNNING):
                state = {
                    "state": FAILED,
                    "at": time.time(),
                    "error": "cancelled",
                    "cancelled": True,
                }
                _write_json(self.jobs / key / "state.json", state)
            process = self.processes.get(key)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
        return state

    def health(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        queued: list[str] = []
        for job in self.jobs.iterdir():
            state = self.state(job.name).get("state", "?")
            counts[state] = counts.get(state, 0) + 1
            if state == QUEUED:
                queued.append(job.name)
        return {
            "stage": "worker",
            "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "trainer_version": TRAINER_VERSION,
            "slots": self.slots,
            "gpus": _gpu_names(),
            "disks": _disks(),
            "running": dict(self.running),
            "jobs": counts,
            "queued_keys": sorted(queued),
        }


def _gpu_names() -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def _disks() -> dict[str, Any]:
    """Size and free space of the disks a fit uses: the root (container) disk, /workspace, and
    the Hugging Face cache's disk."""
    import shutil

    out: dict[str, Any] = {"HF_HOME": os.environ.get("HF_HOME")}
    for name, path in (
        ("container", "/"),
        ("workspace", "/workspace"),
        ("hf_home", os.environ.get("HF_HOME") or ""),
    ):
        if path and os.path.exists(path):
            usage = shutil.disk_usage(path)
            out[name] = {
                "total_gb": round(usage.total / 1e9, 1),
                "free_gb": round(usage.free / 1e9, 1),
            }
    return out


def _gpu_count() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--list-gpus"], capture_output=True, text=True, check=True
        ).stdout
        return max(1, len([line for line in out.splitlines() if line.strip()]))
    except (OSError, subprocess.CalledProcessError):
        return 1


def make_handler(worker: Worker, token: str, on_update) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # quiet: no record ids in logs
            return

        def _authorised(self) -> bool:
            given = self.headers.get("Authorization", "")
            if hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
                return True
            self._send(401, {"error": "unauthorised"})
            return False

        def _send(self, code: int, obj: Any, *, gz: bool = False) -> None:
            body = gzip.compress(canonical(obj)) if gz else json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> bytes:
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.headers.get("Content-Encoding") == "gzip":
                data = gzip.decompress(data)
            return data

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorised():
                return
            parts = [p for p in self.path.split("/") if p]
            if parts == ["health"]:
                return self._send(200, worker.health())
            if len(parts) == 2 and parts[0] == "texts":
                exists = (worker.texts / f"{parts[1]}.json.gz").exists()
                return self._send(200 if exists else 404, {"exists": exists})
            if len(parts) == 2 and parts[0] == "jobs":
                state = worker.state(parts[1])
                if not state:
                    return self._send(404, {"error": "no such job"})
                progress = worker.jobs / parts[1] / "progress.json"
                if progress.exists():
                    state["progress"] = json.loads(progress.read_text(encoding="utf-8"))
                return self._send(200, state)
            if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "result":
                path = worker.jobs / parts[1] / "result.json.gz"
                if not path.exists():
                    return self._send(404, {"error": "no result"})
                return self._send(200, json.loads(gzip.decompress(path.read_bytes())), gz=True)
            self._send(404, {"error": "unknown path"})

        def do_PUT(self) -> None:  # noqa: N802
            if not self._authorised():
                return
            parts = [p for p in self.path.split("/") if p]
            if len(parts) == 2 and parts[0] == "texts":
                texts = json.loads(self._body())
                if texts_hash(texts) != parts[1]:
                    return self._send(400, {"error": "the text set does not match its hash"})
                _write_gz(worker.texts / f"{parts[1]}.json.gz", texts)
                return self._send(200, {"stored": parts[1]})
            if parts == ["worker"]:
                body = self._body()
                expected = self.headers.get("X-Sha256", "")
                if hashlib.sha256(body).hexdigest() != expected:
                    return self._send(400, {"error": "the upload does not match X-Sha256"})
                if worker.running:
                    return self._send(409, {"error": "jobs are running; update refused"})
                Path(__file__).write_bytes(body)
                self._send(200, {"updated": expected})
                on_update()
                return
            self._send(404, {"error": "unknown path"})

        def do_DELETE(self) -> None:  # noqa: N802
            if not self._authorised():
                return
            parts = [p for p in self.path.split("/") if p]
            if len(parts) == 2 and parts[0] == "jobs":
                state = worker.cancel(parts[1])
                if state is None:
                    return self._send(404, {"error": "no such job"})
                return self._send(200, {"key": parts[1], **state})
            self._send(404, {"error": "unknown path"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorised():
                return
            if self.path.rstrip("/") == "/jobs":
                try:
                    spec = json.loads(self._body())
                    key, state = worker.submit(spec)
                except ValueError as exc:
                    return self._send(400, {"error": str(exc)})
                return self._send(200, {"key": key, "state": state})
            self._send(404, {"error": "unknown path"})

    return Handler


def serve(root: Path, port: int, slots: int | None, host: str = "0.0.0.0") -> None:
    token = os.environ.get(TOKEN_ENV, "")
    if len(token) < 16:
        raise SystemExit(f"{TOKEN_ENV} must hold a token of at least 16 characters")
    worker = Worker(root, slots or _gpu_count())
    restart = threading.Event()
    server = ThreadingHTTPServer((host, port), make_handler(worker, token, restart.set))
    threading.Thread(target=worker.loop, daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    restart.wait()
    time.sleep(0.5)  # let the reply leave
    server.shutdown()
    server.server_close()
    os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]])


# -- the bootstrap -----------------------------------------------------------------------------

#: The pod's start code: it waits for the harness to upload this file, checks the hash, then
#: runs it. Shown in full by ``va finetune pod-settings`` before it is base64-encoded.
BOOTSTRAP = r"""
import hashlib, hmac, json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
ROOT = os.environ.get("VA_TRAIN_ROOT", "/workspace/va-train")
PORT = int(os.environ.get("VA_TRAIN_PORT", "8001"))
TOKEN = os.environ.get("VA_TRAIN_TOKEN", "")
if len(TOKEN) < 16:
    sys.exit("VA_TRAIN_TOKEN must hold a token of at least 16 characters")
os.makedirs(ROOT, exist_ok=True)
DEST = os.path.join(ROOT, "finetune_worker.py")
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def ok(self):
        given = self.headers.get("Authorization", "").encode()
        if hmac.compare_digest(given, ("Bearer " + TOKEN).encode()):
            return True
        self.reply(401, {"error": "unauthorised"})
        return False
    def do_GET(self):
        if self.ok():
            self.reply(200, {"stage": "bootstrap"})
    def do_PUT(self):
        if not self.ok():
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        good = hashlib.sha256(body).hexdigest() == self.headers.get("X-Sha256")
        if self.path != "/worker" or not good:
            return self.reply(400, {"error": "bad upload"})
        with open(DEST, "wb") as fh:
            fh.write(body)
        self.reply(200, {"updated": self.headers.get("X-Sha256")})
        self.server.done = True
s = HTTPServer(("0.0.0.0", PORT), H)
s.done = False
while not s.done:
    s.handle_request()
s.server_close()
os.execv(sys.executable, [sys.executable, DEST, "serve", "--root", ROOT, "--port", str(PORT)])
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="finetune_worker")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="run the job API (the pod's long-running process)")
    s.add_argument("--root", default="/workspace/va-train")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    s.add_argument("--slots", type=int, default=None, help="parallel jobs (default: GPU count)")
    s.add_argument("--host", default="0.0.0.0")
    t = sub.add_parser("train", help="run one job in this process (the server calls this)")
    t.add_argument("--job", required=True)
    t.add_argument("--texts", required=True)
    args = parser.parse_args(argv)
    if args.command == "serve":
        serve(Path(args.root), args.port, args.slots, args.host)
        return 0
    run_job(Path(args.job), Path(args.texts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
