"""The ``embedder`` component kind: P4.1's frozen e5-large-v2, downloaded on first use (D13).

The weights (1.3 GB) are not in the package. The component's settings name the model, its pinned
revision and every file with its SHA-256. On first use the files are downloaded from Hugging Face
into the tool's model cache; every later use reads them from there, offline. Each time, before the
model is loaded, every file is checked against its hash. A file that does not match is deleted
(so the next run downloads it again) and the run stops. The model is then loaded from that checked
local folder only, never fetched by name, so nothing unchecked is ever loaded.

The vectors must be the ones P4.1 was trained on, so the component also fixes everything
``va.embeddings.EmbedderSpec`` fixes (prefix, pooling, normalisation, maximum length, CPU,
32-bit) and the exact versions of torch, transformers and sentence-transformers. e5 is never
converted to 16-bit or ONNX: the vectors would change.

The cache folder is ``VA_MODEL_CACHE``, else ``~/.cache/va/models``; the container sets it to
``/work/cache``, the user's own folder. torch is imported only here and only when the model is
loaded: XGBoost must not share that process (``va/classifiers.py``).
"""

from __future__ import annotations

import hashlib
import os
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from va.embeddings import MODEL_FILES, EmbedderSpec
from va.ingest import Columns, Dataset
from va.package import Component, Package, PackageError, register_adapter

KIND = "embedder"
ADAPTER_VERSION = 1
LIBRARIES = ("torch", "transformers", "sentence-transformers")
_SETTINGS_KEYS = {"adapter_version", "spec", "files", "column", "versions", "python"}


def model_cache() -> Path:
    """``VA_MODEL_CACHE``, or ``~/.cache/va/models``."""
    return Path(os.environ.get("VA_MODEL_CACHE", Path.home() / ".cache" / "va" / "models"))


def library_versions() -> dict[str, str]:
    found = {}
    for name in LIBRARIES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = "not installed"
    return found


def _releases(versions: dict[str, str]) -> dict[str, str]:
    """The versions without a local build label: PyTorch's CPU-only build of 2.14.0 calls itself
    ``2.14.0+cpu``, the same release as ``2.14.0``. The end-to-end check measures any difference
    the build makes to the vectors."""
    return {name: str(value).split("+", 1)[0] for name, value in versions.items()}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _spec(component: Component) -> EmbedderSpec:
    return EmbedderSpec(**component.settings["spec"])


def write_e5(component_id: str, snapshot: Path, *, column: str = "narrative") -> Component:
    """The component for the pinned e5 model, hashing its files in a local ``snapshot`` folder.

    ``snapshot`` is the Hugging Face snapshot folder of the pinned revision (``va embed download``
    makes one). The component lists no package files: the weights stay out of the package.
    """
    spec = EmbedderSpec()
    files = {}
    for name in MODEL_FILES:
        path = snapshot / name
        if not path.is_file():
            raise PackageError(f"{path} is missing: download the pinned model first")
        files[name] = _sha256(path)
    return Component(
        id=component_id,
        kind=KIND,
        settings={
            "adapter_version": ADAPTER_VERSION,
            "spec": asdict(spec),
            "files": files,
            "column": column,
            "versions": library_versions(),
            "python": ".".join(platform.python_version_tuple()[:2]),
        },
        reads=("main",),
    )


def _fail(component: Component, message: str) -> PackageError:
    return PackageError(f"component {component.id!r} ({KIND}): {message}")


def check(package: Package, component: Component) -> None:
    s = component.settings
    unknown, missing = sorted(set(s) - _SETTINGS_KEYS), sorted(_SETTINGS_KEYS - set(s))
    if unknown or missing:
        raise _fail(component, f"settings have unknown keys {unknown} or lack {missing}")
    if s["adapter_version"] != ADAPTER_VERSION:
        raise _fail(component, f"made for adapter version {s['adapter_version']}")
    if component.files:
        raise _fail(component, "the weights are downloaded on first use, not kept in the package")
    try:
        spec = _spec(component)
    except TypeError as exc:
        raise _fail(component, f"the embedding settings are not the embedder's: {exc}") from exc
    if spec.device != "cpu" or spec.dtype != "float32":
        raise _fail(component, "the embedder runs on the CPU at 32-bit precision only")
    files = s["files"]
    if not isinstance(files, dict) or set(files) != set(MODEL_FILES):
        raise _fail(component, f"the weights must be exactly the files {list(MODEL_FILES)}")
    if not all(isinstance(v, str) and len(v) == 64 for v in files.values()):
        raise _fail(component, "every weights file needs a SHA-256")
    if _releases(s["versions"]) != _releases(library_versions()):
        raise _fail(
            component,
            f"made with {s['versions']}; this tool has {library_versions()}. The vectors depend "
            "on these versions",
        )
    python = ".".join(platform.python_version_tuple()[:2])
    if s["python"] != python:
        raise _fail(component, f"made with Python {s['python']}; this tool runs {python}")
    column = s["column"]
    main = package.input("main")
    spec_of = {c.name: c for c in main.columns}.get(column)
    # embed() reads the dataset's narrative column, so the setting must name that column.
    if (
        column != Columns().narrative
        or spec_of is None
        or spec_of.type != "text"
        or not spec_of.read
    ):
        raise _fail(
            component,
            f"{column} is not a column of the main input that a model reads as the narrative",
        )


def snapshot_folder(component: Component, cache: Path | None = None) -> Path:
    """Where the pinned revision's files are, or will be, in the model cache."""
    spec = _spec(component)
    cache = cache or model_cache()
    return cache / f"models--{spec.model_id.replace('/', '--')}" / "snapshots" / spec.revision


def ensure_weights(
    component: Component,
    *,
    cache: Path | None = None,
    download: Callable[..., Any] | None = None,
    progress: Callable[[str], None] = lambda line: None,
) -> Path:
    """The checked local folder of the weights, downloading what is missing on first use.

    ``download`` is ``huggingface_hub.snapshot_download`` unless a test supplies another.
    """
    cache = cache or model_cache()
    folder = snapshot_folder(component, cache)
    files: dict[str, str] = component.settings["files"]
    missing = [name for name in files if not (folder / name).is_file()]
    if missing:
        if download is None:
            try:
                from huggingface_hub import snapshot_download as download
            except ImportError as exc:
                raise _fail(component, "huggingface-hub is needed to download the model") from exc
        spec = _spec(component)
        progress(
            f"downloading {spec.model_id} at {spec.revision[:8]} ({len(missing)} files) into "
            f"{cache}; this happens once"
        )
        try:
            download(
                repo_id=spec.model_id,
                revision=spec.revision,
                allow_patterns=sorted(files),
                cache_dir=str(cache),
            )
        except Exception as exc:  # network, disk or Hugging Face errors alike
            raise _fail(component, f"the model could not be downloaded: {exc}") from exc
    progress("checking the model files against the package")
    for name, digest in files.items():
        path = folder / name
        if not path.is_file():
            raise _fail(component, f"{name} is still missing after the download")
        actual = _sha256(path)
        if actual != digest:
            target = path.resolve()  # Hugging Face keeps the bytes in blobs/, linked from here
            target.unlink(missing_ok=True)
            path.unlink(missing_ok=True)
            raise _fail(
                component,
                f"{name} does not match the package (SHA-256 {actual}); it was deleted, so the "
                "next run downloads it again",
            )
    return folder


@dataclass(frozen=True)
class Embeddings:
    """Vectors for the records that have a narrative; the others have none."""

    record_ids: tuple[str, ...]
    #: The ids of the records with a narrative, in ``record_ids`` order: one vector each.
    with_text: tuple[str, ...]
    vectors: np.ndarray


def encoder(component: Component, *, cache: Path | None = None):
    """A function from texts to vectors, with the checked local model and the pinned settings."""
    folder = ensure_weights(component, cache=cache)
    spec = _spec(component)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise _fail(component, "sentence-transformers and torch are needed") from exc
    model = SentenceTransformer(str(folder), device=spec.device, local_files_only=True)
    model.max_seq_length = spec.max_seq_length

    def encode(texts, batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, spec.dimension), dtype=np.float32)
        vectors = model.encode(
            [spec.prefix + text for text in texts],
            batch_size=batch_size,
            normalize_embeddings=spec.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    return encode


def embed(
    package: Package,
    component: Component,
    dataset: Dataset,
    *,
    cache: Path | None = None,
    batch_size: int = 16,
    progress: Callable[[str], None] = lambda line: None,
) -> Embeddings:
    """Embed the records' narratives with the checked local model, as P4.1 did in training."""
    folder = ensure_weights(component, cache=cache, progress=progress)
    spec = _spec(component)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise _fail(component, "sentence-transformers and torch are needed") from exc
    model = SentenceTransformer(str(folder), device=spec.device, local_files_only=True)
    model.max_seq_length = spec.max_seq_length
    ids = tuple(dataset.record_ids)
    narratives = dataset.narratives()
    rows = [i for i, text in enumerate(narratives) if text]
    progress(f"embedding {len(rows)} narratives")
    if rows:
        vectors = model.encode(
            [spec.prefix + narratives[i] for i in rows],
            batch_size=batch_size,
            normalize_embeddings=spec.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
    else:
        vectors = np.zeros((0, spec.dimension), dtype=np.float32)
    if vectors.shape != (len(rows), spec.dimension):
        raise _fail(component, f"the model gave vectors of shape {vectors.shape}")
    return Embeddings(ids, tuple(ids[i] for i in rows), vectors)


register_adapter(KIND, check)
