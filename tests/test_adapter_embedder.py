"""The ``embedder`` adapter: e5 fetched on first use, checked by hash, loaded only from the cache.

No test here downloads anything or loads torch: the model files are small stand-ins and the
sentence-transformers module is replaced by a stand-in that records what it was asked.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import yaml

from test_package import MAIN, _fake_check, _write
from va import package as pkg
from va.adapters import embedder
from va.embeddings import MODEL_FILES, PREFIX
from va.package import MANIFEST, Column, Component, InputFile, PackageError, load_package


@pytest.fixture(autouse=True)
def fake_kind():
    pkg.register_adapter("fake", _fake_check)
    yield
    pkg.ADAPTERS.pop("fake", None)


@pytest.fixture
def snapshot(tmp_path):
    """A stand-in for the pinned model's snapshot folder: small files, real names."""
    folder = tmp_path / "source"
    for name in MODEL_FILES:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(f"stand-in {name}".encode())
    return folder


def _component(snapshot):
    return embedder.write_e5("p4_1_embedder", snapshot)


def _package(tmp_path, component, *, inputs=(MAIN,)):
    components = (component, Component("p4_1", "fake", files={"c.bin": ""}, uses=(component.id,)))
    return _write(tmp_path / "package", components=components, inputs=inputs, final="p4_1")


def _fill_cache(component, snapshot, cache):
    folder = embedder.snapshot_folder(component, cache)
    for name in MODEL_FILES:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes((snapshot / name).read_bytes())
    return folder


def test_the_component_pins_the_spec_the_file_hashes_and_the_library_versions(snapshot):
    component = _component(snapshot)
    s = component.settings
    assert component.files == {}  # the weights stay out of the package
    assert set(s["files"]) == set(MODEL_FILES) and all(len(h) == 64 for h in s["files"].values())
    assert s["spec"]["revision"] == "f169b11e22de13617baa190a028a32f3493550b6"
    assert s["spec"]["prefix"] == PREFIX and s["spec"]["dtype"] == "float32"
    assert set(s["versions"]) == {"torch", "transformers", "sentence-transformers"}


def test_a_cpu_build_label_is_the_same_release(snapshot, tmp_path, monkeypatch):
    component = _component(snapshot)
    installed = {
        **embedder.library_versions(),
        "torch": embedder.library_versions()["torch"] + "+cpu",
    }
    monkeypatch.setattr(embedder, "library_versions", lambda: installed)
    _package(tmp_path, component)  # loads: 2.14.0+cpu is the release 2.14.0


def test_a_package_with_the_embedder_loads(snapshot, tmp_path):
    package = _package(tmp_path, _component(snapshot))
    assert load_package(package.folder).component("p4_1_embedder").kind == "embedder"


def test_weights_already_in_the_cache_are_checked_and_never_downloaded(snapshot, tmp_path):
    component = _component(snapshot)
    folder = _fill_cache(component, snapshot, tmp_path / "cache")

    def no_download(**_kwargs):
        raise AssertionError("nothing should be downloaded")

    assert embedder.ensure_weights(component, cache=tmp_path / "cache", download=no_download) == (
        folder
    )


def test_missing_weights_are_downloaded_once_into_the_cache(snapshot, tmp_path):
    component = _component(snapshot)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        _fill_cache(component, snapshot, tmp_path / "cache")

    lines = []
    embedder.ensure_weights(
        component, cache=tmp_path / "cache", download=download, progress=lines.append
    )
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "intfloat/e5-large-v2"
    assert calls[0]["revision"] == component.settings["spec"]["revision"]
    assert calls[0]["cache_dir"] == str(tmp_path / "cache")
    assert sorted(calls[0]["allow_patterns"]) == sorted(MODEL_FILES)
    assert any("this happens once" in line for line in lines)
    embedder.ensure_weights(component, cache=tmp_path / "cache", download=None)  # now offline


def test_a_file_that_does_not_match_is_deleted_and_the_run_stops(snapshot, tmp_path):
    component = _component(snapshot)
    folder = _fill_cache(component, snapshot, tmp_path / "cache")
    (folder / "model.safetensors").write_bytes(b"damaged")
    with pytest.raises(PackageError, match="does not match the package"):
        embedder.ensure_weights(component, cache=tmp_path / "cache")
    assert not (folder / "model.safetensors").exists()


def test_a_failed_download_says_so(snapshot, tmp_path):
    component = _component(snapshot)

    def offline(**_kwargs):
        raise OSError("no network")

    with pytest.raises(PackageError, match="could not be downloaded: no network"):
        embedder.ensure_weights(component, cache=tmp_path / "cache", download=offline)


def _edit(folder, change):
    path = folder / MANIFEST
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(next(c for c in raw["components"] if c["kind"] == "embedder")["settings"])
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s["versions"].update({"torch": "0.0.1"}), "The vectors depend"),
        (lambda s: s["spec"].update({"dtype": "float16"}), "32-bit"),
        (lambda s: s["spec"].update({"colour": "red"}), "not the embedder's"),
        (lambda s: s["files"].pop("model.safetensors"), "exactly the files"),
        (lambda s: s.update({"python": "2.7"}), "Python"),
        (lambda s: s.update({"column": "sex"}), "not a column of the main input"),
        (lambda s: s.update({"adapter_version": 9}), "adapter version"),
    ],
)
def test_the_adapter_refuses_inconsistent_settings(snapshot, tmp_path, change, message):
    package = _package(tmp_path, _component(snapshot))
    _edit(package.folder, change)
    with pytest.raises(PackageError, match=message):
        load_package(package.folder)


def test_a_narrative_the_model_does_not_read_cannot_be_embedded(snapshot, tmp_path):
    columns = tuple(
        Column(c.name, c.type, allowed=c.allowed, range=c.range, read=False)
        if c.name == "narrative"
        else c
        for c in MAIN.columns
    )
    unread = InputFile("main", MAIN.template, "", columns)
    with pytest.raises(PackageError, match="not a column of the main input that a model reads"):
        _package(tmp_path, _component(snapshot), inputs=(unread,))


class _Dataset:
    record_ids = ("a", "b", "c")

    def narratives(self):
        return ["fever for days", "", "cough"]


def test_embed_reads_only_the_checked_folder_and_skips_records_without_a_narrative(
    snapshot, tmp_path, monkeypatch
):
    seen = {}

    class FakeModel:
        def __init__(self, path, device, local_files_only):
            seen.update(path=path, device=device, local=local_files_only)

        def encode(self, texts, **kwargs):
            seen.update(texts=texts, kwargs=kwargs)
            return np.ones((len(texts), 1024), dtype=np.float32)

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeModel)
    )
    package = _package(tmp_path, _component(snapshot))
    component = package.component("p4_1_embedder")
    folder = _fill_cache(component, snapshot, tmp_path / "cache")
    result = embedder.embed(package, component, _Dataset(), cache=tmp_path / "cache")
    assert seen["path"] == str(folder) and seen["device"] == "cpu" and seen["local"] is True
    assert seen["texts"] == [PREFIX + "fever for days", PREFIX + "cough"]
    assert seen["kwargs"]["normalize_embeddings"] is True
    assert result.record_ids == ("a", "b", "c") and result.with_text == ("a", "c")
    assert result.vectors.shape == (2, 1024)
