"""The embedding cache: each text embedded once, keyed by everything that shapes a vector."""

from __future__ import annotations

import numpy as np
import pytest

from va.embeddings import (
    DIMENSION,
    MODEL_FILES,
    MODEL_ID,
    PREFIX,
    REVISION,
    EmbedderSpec,
    EmbeddingCache,
    EmbeddingError,
)
from va.paths import REPO_ROOT, InsideRepositoryError


class CountingEmbedder:
    """Vectors from simple text statistics; records every batch it is asked to embed."""

    def __init__(self, spec: EmbedderSpec | None = None) -> None:
        self.spec = spec or EmbedderSpec(dimension=3)
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.array([[len(t), t.count("a"), t.count(" ")] for t in texts], dtype=np.float32)


def test_the_pinned_embedder_is_the_one_decided():
    spec = EmbedderSpec()
    assert (spec.model_id, spec.revision) == (MODEL_ID, REVISION)
    assert MODEL_ID == "intfloat/e5-large-v2"
    assert REVISION == "f169b11e22de13617baa190a028a32f3493550b6"
    assert (
        (spec.prefix, spec.pooling, spec.normalize)
        == (PREFIX, "mean", True)
        == ("query: ", "mean", True)
    )
    assert (
        (spec.device, spec.dtype, spec.dimension)
        == ("cpu", "float32", DIMENSION)
        == ("cpu", "float32", 1024)
    )
    assert "model.safetensors" in MODEL_FILES
    assert not any(
        name.startswith(("onnx/", "openvino/")) or name == "pytorch_model.bin"
        for name in MODEL_FILES
    )


def test_each_text_is_embedded_once_and_returned_in_order(tmp_path):
    cache, embedder = EmbeddingCache(tmp_path), CountingEmbedder()
    first = cache.vectors(["a cat", "a dog", "a cat"], embedder)
    assert embedder.calls == [["a cat", "a dog"]]
    assert np.array_equal(first[0], first[2])
    again = cache.vectors(["a dog", "a bird"], embedder)
    assert embedder.calls[1] == ["a bird"]
    assert np.array_equal(again[0], first[1])


def test_the_cache_persists_between_instances(tmp_path):
    embedder = CountingEmbedder()
    EmbeddingCache(tmp_path).vectors(["a cat"], embedder)
    EmbeddingCache(tmp_path).vectors(["a cat"], embedder)
    assert len(embedder.calls) == 1


def test_another_revision_gets_its_own_vectors(tmp_path):
    cache = EmbeddingCache(tmp_path)
    cache.vectors(["a cat"], CountingEmbedder())
    other = CountingEmbedder(EmbedderSpec(dimension=3, revision="another-revision"))
    cache.vectors(["a cat"], other)
    assert other.calls == [["a cat"]]
    assert len(list(tmp_path.glob("*.npz"))) == 2


def test_a_cache_file_written_for_another_spec_is_refused(tmp_path):
    cache, embedder = EmbeddingCache(tmp_path), CountingEmbedder()
    cache.vectors(["a cat"], embedder)
    other = EmbedderSpec(dimension=3, prefix="passage: ")
    cache.path(embedder.spec).rename(cache.path(other))
    with pytest.raises(EmbeddingError, match="another embedder spec"):
        cache.vectors(["a cat"], CountingEmbedder(other))


def test_missing_names_uncached_texts_without_embedding_anything(tmp_path):
    cache, embedder = EmbeddingCache(tmp_path), CountingEmbedder()
    assert cache.missing(["a cat", "a dog", "a cat"], embedder.spec) == ["a cat", "a dog"]
    cache.vectors(["a cat"], embedder)
    assert cache.missing(["a cat", "a dog"], embedder.spec) == ["a dog"]
    assert len(embedder.calls) == 1


def test_an_empty_narrative_is_refused(tmp_path):
    with pytest.raises(EmbeddingError, match="empty narrative"):
        EmbeddingCache(tmp_path).vectors(["a cat", "  "], CountingEmbedder())


def test_a_wrong_vector_size_is_refused(tmp_path):
    with pytest.raises(EmbeddingError, match="shape"):
        EmbeddingCache(tmp_path).vectors(["a cat"], CountingEmbedder(EmbedderSpec(dimension=4)))


def test_the_cache_refuses_a_folder_inside_the_repository():
    with pytest.raises(InsideRepositoryError):
        EmbeddingCache(REPO_ROOT / "results" / "embeddings-must-not-go-here")


class FakeSentenceTransformer:
    """Stands in for the loaded model: records what it is asked to encode."""

    def __init__(self) -> None:
        self.calls: list = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return np.ones((len(texts), 3), dtype=np.float64)


def test_the_e5_embedder_prefixes_every_text_and_normalises():
    from va.embeddings import E5Embedder

    embedder = E5Embedder(EmbedderSpec(dimension=3))
    embedder._model = FakeSentenceTransformer()
    vectors = embedder.encode(["a cat", "a dog"])
    ((texts, kwargs),) = embedder._model.calls
    assert texts == ["query: a cat", "query: a dog"]
    assert kwargs["normalize_embeddings"] is True
    assert vectors.dtype == np.float32
