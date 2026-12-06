"""Model packages: the format, the writer, and every check the loader makes."""

from __future__ import annotations

import os

import pytest
import yaml

from va import package as pkg
from va.cli import main
from va.labels import get_label_space
from va.package import (
    MANIFEST,
    Column,
    Component,
    InputFile,
    PackageError,
    load_package,
    write_package,
)
from va.paths import REPO_ROOT, InsideRepositoryError

SPACE = get_label_space("phmrc_adult_gs34")

MAIN = InputFile(
    id="main",
    template="main_template.csv",
    description="The main file, in the layout of the training file.",
    columns=(
        Column("sid", "id"),
        Column("study", "constant", allowed=("phmrc",)),
        Column("sex", "category", allowed=("male", "female")),
        Column("age_years", "number", range=(15.0, 120.0), blank=False),
        Column("a2_01", "category", allowed=("yes", "no", "dk"), question="Fever?"),
        Column("physician_cause", "label"),
        Column("narrative", "text"),
    ),
)
RAW = InputFile(
    id="raw",
    template="raw_template.csv",
    description="The raw answers.",
    columns=(Column("sid", "id"), Column("a2_02", "number", unit="days")),
)

CALLS: list[tuple[str, str]] = []


def _fake_check(package, component):
    CALLS.append((component.id, str(package.folder)))
    if component.settings.get("refuse"):
        raise PackageError(f"component {component.id!r}: the adapter refuses it")


@pytest.fixture(autouse=True)
def fake_kind():
    pkg.register_adapter("fake", _fake_check)
    CALLS.clear()
    yield
    pkg.ADAPTERS.pop("fake", None)


def _write(folder, *, components=None, inputs=(MAIN,), final="b", **overrides):
    folder.mkdir(parents=True, exist_ok=True)
    components = components or (
        Component("a", "fake", files={"a/model.bin": ""}, reads=("main",)),
        Component("b", "fake", files={"b.json": ""}, uses=("a",)),
    )
    for component in components:
        for name in component.files:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(f"stand-in for {name}".encode())
    arguments = {
        "name": "test-package",
        "pipeline": "P-test",
        "label_space": SPACE,
        "inputs": inputs,
        "components": components,
        "final": final,
        "abstention": {"rule": "anchor-0.4", "threshold": 0.4},
        "card": {"agreement_outer": 0.5},
        "requirements": {"internet": False, "gpu": False},
        "provenance": {"run": "test"},
    }
    arguments.update(overrides)
    return write_package(folder, **arguments)


def _edit(folder, change):
    path = folder / MANIFEST
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(raw)
    os.chmod(path, 0o600)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")


def test_a_written_package_loads_back_with_its_hashes_and_runs_each_adapter_check(tmp_path):
    package = _write(tmp_path / "p")
    assert package.name == "test-package" and package.final == "b"
    assert package.input("main").header == tuple(c.name for c in MAIN.columns)
    assert package.input("main").key == "sid"
    assert package.component("a").files["a/model.bin"] == pkg.file_sha256(
        tmp_path / "p" / "a" / "model.bin"
    )
    assert package.path(package.component("a"), "a/model.bin").is_file()
    assert [c for c, _ in CALLS] == ["a", "b"]  # adapters see the loaded package
    assert all(folder == str((tmp_path / "p").resolve()) for _, folder in CALLS)
    reloaded = load_package(tmp_path / "p")
    assert reloaded.input("main").columns == MAIN.columns


def test_the_manifest_is_never_written_over_an_existing_one(tmp_path):
    _write(tmp_path / "p")
    with pytest.raises(PackageError, match="new folder"):
        _write(tmp_path / "p")


def test_a_package_is_never_written_inside_the_repository():
    target = REPO_ROOT / "never-a-package"
    with pytest.raises(InsideRepositoryError):
        write_package(
            target,
            name="x",
            pipeline="P-test",
            label_space=SPACE,
            inputs=(MAIN,),
            components=(Component("a", "fake", reads=("main",)),),
            final="a",
            abstention={"rule": "anchor-0.4", "threshold": 0.4},
            card={},
            requirements={"internet": False, "gpu": False},
            provenance={},
        )
    assert not target.exists()


def test_va_package_check_summarises_a_good_package_and_refuses_a_bad_one(tmp_path, capsys):
    _write(tmp_path / "p")
    assert main(["package", "check", str(tmp_path / "p")]) == 0
    out = capsys.readouterr().out
    assert "all checks passed" in out and "phmrc_adult_gs34" in out and "component    b" in out
    (tmp_path / "p" / "b.json").write_text("changed")
    assert main(["package", "check", str(tmp_path / "p")]) == 2
    assert "Package refused" in capsys.readouterr().err


# Files


def test_a_changed_file_is_refused(tmp_path):
    _write(tmp_path / "p")
    (tmp_path / "p" / "a" / "model.bin").write_bytes(b"tampered")
    with pytest.raises(PackageError, match="SHA-256"):
        load_package(tmp_path / "p")


def test_a_missing_file_is_refused(tmp_path):
    _write(tmp_path / "p")
    (tmp_path / "p" / "b.json").unlink()
    with pytest.raises(PackageError, match="missing"):
        load_package(tmp_path / "p")


def test_an_unlisted_file_is_refused_but_finder_and_explorer_leftovers_are_ignored(tmp_path):
    _write(tmp_path / "p")
    (tmp_path / "p" / ".DS_Store").write_bytes(b"x")
    (tmp_path / "p" / "a" / "Thumbs.db").write_bytes(b"x")
    load_package(tmp_path / "p")
    (tmp_path / "p" / "a" / "extra.bin").write_bytes(b"x")
    with pytest.raises(PackageError, match="not in its manifest"):
        load_package(tmp_path / "p")


def test_links_are_refused(tmp_path):
    _write(tmp_path / "p")
    outside = tmp_path / "outside.bin"
    outside.write_bytes((tmp_path / "p" / "b.json").read_bytes())
    (tmp_path / "p" / "b.json").unlink()
    (tmp_path / "p" / "b.json").symlink_to(outside)
    with pytest.raises(PackageError, match="links"):
        load_package(tmp_path / "p")


@pytest.mark.parametrize("name", ["../escape.bin", "/abs/path.bin", "a/../b.json", "a\\b.bin"])
def test_a_file_must_be_named_by_a_plain_path_inside_the_package(tmp_path, name):
    _write(tmp_path / "p")
    _edit(tmp_path / "p", lambda raw: raw["components"][0]["files"].update({name: "0" * 64}))
    with pytest.raises(PackageError, match="plain path"):
        load_package(tmp_path / "p")


def test_no_manifest_or_an_unreadable_one_is_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(PackageError, match="has no package.yaml"):
        load_package(tmp_path / "empty")
    _write(tmp_path / "p")
    (tmp_path / "p" / MANIFEST).write_text("format: [unclosed", encoding="utf-8")
    with pytest.raises(PackageError, match="cannot be read"):
        load_package(tmp_path / "p")


# The manifest


def test_unknown_keys_are_refused_at_every_level(tmp_path):
    _write(tmp_path / "p")
    _edit(tmp_path / "p", lambda raw: raw.update({"extra": 1}))
    with pytest.raises(PackageError, match="unknown keys"):
        load_package(tmp_path / "p")
    _write(tmp_path / "q")
    _edit(tmp_path / "q", lambda raw: raw["inputs"][0]["columns"][0].update({"colour": "red"}))
    with pytest.raises(PackageError, match=r"columns\[0\] has unknown keys"):
        load_package(tmp_path / "q")


def test_another_format_or_version_is_refused(tmp_path):
    _write(tmp_path / "p")
    _edit(tmp_path / "p", lambda raw: raw.update({"format_version": 2}))
    with pytest.raises(PackageError, match="not supported"):
        load_package(tmp_path / "p")
    _write(tmp_path / "q")
    _edit(tmp_path / "q", lambda raw: raw.update({"format": "something-else"}))
    with pytest.raises(PackageError, match="format is"):
        load_package(tmp_path / "q")


def test_the_label_space_must_be_the_tools_own_with_the_same_hash(tmp_path):
    _write(tmp_path / "p")
    _edit(tmp_path / "p", lambda raw: raw["label_space"].update({"hash": "0" * 16}))
    with pytest.raises(PackageError, match="made for version"):
        load_package(tmp_path / "p")
    _write(tmp_path / "q")
    _edit(tmp_path / "q", lambda raw: raw["label_space"].update({"id": "no_such_space"}))
    with pytest.raises(PackageError, match="no label space"):
        load_package(tmp_path / "q")


def test_a_header_that_does_not_match_its_hash_is_refused(tmp_path):
    _write(tmp_path / "p")

    def swap(raw):
        columns = raw["inputs"][0]["columns"]
        columns[1], columns[2] = columns[2], columns[1]

    _edit(tmp_path / "p", swap)
    with pytest.raises(PackageError, match="header's hash"):
        load_package(tmp_path / "p")


def test_the_threshold_must_be_a_number_from_0_to_1(tmp_path):
    with pytest.raises(PackageError, match="threshold"):
        _write(tmp_path / "p", abstention={"rule": "anchor-0.4", "threshold": 1.5})


def test_a_kind_the_tool_cannot_run_is_refused(tmp_path):
    components = (Component("a", "no-such-kind", files={"a.bin": ""}, reads=("main",)),)
    with pytest.raises(PackageError, match="cannot run component kinds"):
        _write(tmp_path / "p", components=components, final="a")


def test_an_adapter_can_refuse_its_component(tmp_path):
    components = (
        Component("a", "fake", files={"a.bin": ""}, settings={"refuse": True}, reads=("main",)),
    )
    with pytest.raises(PackageError, match="the adapter refuses it"):
        _write(tmp_path / "p", components=components, final="a")


# Columns


@pytest.mark.parametrize(
    ("column", "message"),
    [
        (Column("x", "category"), "lists its allowed values"),
        (Column("x", "constant", allowed=("a", "b")), "exactly one allowed value"),
        (Column("x", "text", allowed=("a",)), "only category, constant and number"),
        (Column("x", "category", allowed=("a",), range=(0.0, 1.0)), "only number columns"),
        (Column("x", "number", range=(2.0, 1.0)), "low <= high"),
        (Column("x", "label", read=True), "never read"),
        (Column("x", "no-such-type"), "is not one of"),
        (Column("x", "category", allowed=("a",), min_content_words=3), "only a text column"),
        (Column("x", "text", read=False, min_content_words=3), "only a text column"),
    ],
)
def test_column_specifications_are_checked(tmp_path, column, message):
    bad = InputFile("main", "main_template.csv", "", (Column("sid", "id"), column))
    components = (Component("a", "fake", files={"a.bin": ""}, reads=("main",)),)
    with pytest.raises(PackageError, match=message):
        _write(tmp_path / "p", components=components, inputs=(bad,), final="a")


def test_an_input_has_exactly_one_id_column_and_no_column_twice(tmp_path):
    components = (Component("a", "fake", files={"a.bin": ""}, reads=("main",)),)
    two_ids = InputFile("main", "main_template.csv", "", (Column("sid", "id"), Column("x", "id")))
    with pytest.raises(PackageError, match="exactly one id column"):
        _write(tmp_path / "p", components=components, inputs=(two_ids,), final="a")
    twice = InputFile("main", "main_template.csv", "", (Column("sid", "id"), Column("sid", "text")))
    with pytest.raises(PackageError, match="columns twice"):
        _write(tmp_path / "q", components=components, inputs=(twice,), final="a")


# The component graph


@pytest.mark.parametrize(
    ("components", "final", "message"),
    [
        (
            (
                Component("b", "fake", files={"b.bin": ""}, uses=("a",)),
                Component("a", "fake", files={"a.bin": ""}, reads=("main",)),
            ),
            "b",
            "not listed before it",
        ),
        (
            (
                Component("a", "fake", files={"a.bin": ""}, reads=("main",)),
                Component("c", "fake", files={"c.bin": ""}, reads=("main",)),
            ),
            "a",
            "do not lead to the final component",
        ),
        (
            (Component("a", "fake", files={"a.bin": ""}, reads=("main",)),),
            "z",
            "not a component",
        ),
        (
            (Component("a", "fake", files={"a.bin": ""}, reads=("elsewhere",)),),
            "a",
            "undeclared inputs",
        ),
        (
            (Component("a", "fake", files={"a.bin": ""}),),
            "a",
            "reads no input and uses no component",
        ),
    ],
)
def test_the_component_graph_is_checked(tmp_path, components, final, message):
    with pytest.raises(PackageError, match=message):
        _write(tmp_path / "p", components=components, final=final)


def test_an_input_no_component_reads_is_refused(tmp_path):
    with pytest.raises(PackageError, match="no component reads them"):
        _write(tmp_path / "p", inputs=(MAIN, RAW))


def test_two_inputs_with_their_components_load(tmp_path):
    components = (
        Component("a", "fake", files={"a.bin": ""}, reads=("main",)),
        Component("r", "fake", files={"r.bin": ""}, reads=("main", "raw")),
        Component("b", "fake", files={"b.bin": ""}, uses=("a", "r")),
    )
    package = _write(tmp_path / "p", components=components, inputs=(MAIN, RAW))
    assert [i.id for i in package.inputs] == ["main", "raw"]
    assert package.input("raw").columns[1].unit == "days"
