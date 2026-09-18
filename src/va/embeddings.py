"""Frozen narrative embeddings for P4.1: e5-large-v2, computed once and cached.

The embedder never sees a label and never changes during training. So every narrative, holdout
included, is embedded once, before any fold is fitted. The vectors are cached outside the
repository: an embedding is derived from a death's narrative, so it is record-level data
(DATA_POLICY.md). The cache is keyed by everything that could change a vector: model, revision,
prefix, pooling, normalisation, maximum length, device and precision. Each vector is stored under
a hash of its text, so an edited narrative gets a new vector and nothing else is recomputed.

The model runs on the CPU at 32-bit precision, which gives the same vectors on every run; the Mac
GPU is faster but not bit-identical (HARNESS.md §9).

sentence-transformers and torch are optional dependencies (the ``embed`` extra), imported only when
the real model is loaded or downloaded.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from va.paths import refuse_inside_repository

MODEL_ID = "intfloat/e5-large-v2"
REVISION = "f169b11e22de13617baa190a028a32f3493550b6"

#: e5's prefix for embeddings used as features, as in linear-probing classification.
PREFIX = "query: "

DIMENSION = 1024

#: The model files downloaded. The ONNX, OpenVINO and ``pytorch_model.bin`` copies are not.
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "1_Pooling/config.json",
)


class EmbeddingError(RuntimeError):
    """Narratives cannot be embedded, or a cache cannot be trusted."""


def default_cache_dir() -> Path:
    """``VA_EMBEDDING_CACHE``, or ``~/.cache/va/embeddings``."""
    return Path(os.environ.get("VA_EMBEDDING_CACHE", Path.home() / ".cache" / "va" / "embeddings"))


@dataclass(frozen=True)
class EmbedderSpec:
    """Everything that could change a vector. Its hash names the cache file."""

    model_id: str = MODEL_ID
    revision: str = REVISION
    prefix: str = PREFIX
    pooling: str = "mean"
    normalize: bool = True
    max_seq_length: int = 512
    device: str = "cpu"
    dtype: str = "float32"
    dimension: int = DIMENSION

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class Embedder(Protocol):
    """Anything that turns texts into vectors under a spec."""

    spec: EmbedderSpec

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class E5Embedder:
    """e5-large-v2 through sentence-transformers, loaded from the local model cache only."""

    def __init__(self, spec: EmbedderSpec | None = None, *, batch_size: int = 16) -> None:
        self.spec = spec or EmbedderSpec()
        self.batch_size = batch_size
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "the embed extra is not installed: sentence-transformers and torch are needed"
            ) from exc
        try:
            model = SentenceTransformer(
                self.spec.model_id,
                revision=self.spec.revision,
                device=self.spec.device,
                local_files_only=True,
            )
        except OSError as exc:
            raise EmbeddingError(
                f"{self.spec.model_id} at revision {self.spec.revision[:8]} is not in the local "
                f"model cache; run `va embed download` first ({exc})"
            ) from exc
        model.max_seq_length = self.spec.max_seq_length
        self._model = model
        return model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        vectors = model.encode(
            [self.spec.prefix + text for text in texts],
            batch_size=self.batch_size,
            normalize_embeddings=self.spec.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def download_model(spec: EmbedderSpec | None = None) -> Path:
    """Download the pinned model files into the Hugging Face cache. Returns the snapshot folder."""
    spec = spec or EmbedderSpec()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise EmbeddingError("the embed extra is not installed: huggingface-hub is needed") from exc
    return Path(
        snapshot_download(
            repo_id=spec.model_id, revision=spec.revision, allow_patterns=list(MODEL_FILES)
        )
    )


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Vectors on disk, one file per embedder spec, keyed by the hash of each text."""

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = refuse_inside_repository(
            directory or default_cache_dir(), "A narrative embedding"
        )

    def path(self, spec: EmbedderSpec) -> Path:
        return self.directory / f"{spec.key()}.npz"

    def missing(self, texts: Sequence[str], spec: EmbedderSpec) -> list[str]:
        """The distinct texts the cache has no vector for. Loads no model."""
        stored = self._load(self.path(spec), spec)
        return list(dict.fromkeys(text for text in texts if text_hash(text) not in stored))

    def vectors(self, texts: Sequence[str], embedder: Embedder) -> np.ndarray:
        """One vector per text, in order. Only texts the cache has not seen are embedded."""
        texts = list(texts)
        spec = embedder.spec
        if any(not text or not text.strip() for text in texts):
            raise EmbeddingError(
                "an empty narrative has no embedding; a record without one takes the fallback"
            )
        if not texts:
            return np.zeros((0, spec.dimension), dtype=np.float32)
        path = self.path(spec)
        stored = self._load(path, spec)
        hashes = [text_hash(text) for text in texts]
        missing: dict[str, str] = {}
        for digest, text in zip(hashes, texts, strict=True):
            if digest not in stored:
                missing.setdefault(digest, text)
        if missing:
            new = np.asarray(embedder.encode(list(missing.values())), dtype=np.float32)
            if new.shape != (len(missing), spec.dimension):
                raise EmbeddingError(
                    f"the embedder returned shape {new.shape}; expected "
                    f"({len(missing)}, {spec.dimension})"
                )
            stored.update(zip(missing, new, strict=True))
            self._save(path, spec, stored)
        return np.stack([stored[digest] for digest in hashes])

    def _load(self, path: Path, spec: EmbedderSpec) -> dict[str, np.ndarray]:
        if not path.exists():
            return {}
        try:
            with np.load(path, allow_pickle=False) as archive:
                written_for = json.loads(str(archive["spec"]))
                hashes = [str(h) for h in archive["hashes"]]
                vectors = np.array(archive["vectors"], dtype=np.float32)
        except (OSError, KeyError, ValueError) as exc:
            raise EmbeddingError(f"cannot read the embedding cache {path}: {exc}") from exc
        if written_for != asdict(spec):
            raise EmbeddingError(f"{path} was written for another embedder spec: {written_for}")
        return dict(zip(hashes, vectors, strict=True))

    def _save(self, path: Path, spec: EmbedderSpec, stored: dict[str, np.ndarray]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        hashes = sorted(stored)
        partial = path.with_name(path.stem + ".partial.npz")
        np.savez(
            partial,
            hashes=np.array(hashes, dtype=str),
            vectors=np.stack([stored[h] for h in hashes]).astype(np.float32),
            spec=np.array(json.dumps(asdict(spec), sort_keys=True)),
        )
        os.replace(partial, path)
