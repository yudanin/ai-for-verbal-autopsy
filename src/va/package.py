"""Model packages: one pipeline the inference tool can run on new records, as a folder.

A package is a folder with ``package.yaml`` and the files its components need (estimators, a
prompt, a combiner). ``package.yaml`` holds:

* ``format``, ``format_version``, ``name``, ``pipeline``: what the folder is.
* ``label_space``: the cause list's id, version and hash. It must be a label space shipped with
  the repository, with the same hash.
* ``inputs``: each input file the models read, with its exact training header (names, order, the
  hash of the header) and, for each column, its type and what values the checks accept.
* ``upload`` (optional, D18): the one file the user fills in, specified as an input is, and
  ``derive``, the method (``va/derive.py``) that builds every input from it. Without it, the user
  supplies the input files themselves. The templates and the data dictionaries are written from
  the files the user supplies, so they always match the model.
* ``components``: each part of the pipeline, in order. A component has a ``kind`` (its adapter),
  the files it needs with their SHA-256, kind-specific ``settings``, the input files it ``reads``
  and the earlier components whose outputs it takes (``uses``). ``final`` names the component
  whose output is the pipeline's prediction.
* ``abstention``: the rule and its threshold.
* ``card``: what the pipeline is, its metrics on the outer folds, intended use, limitations.
* ``requirements``: internet, a hosted service, a GPU, memory.
* ``provenance``: the stored run the package was exported from, and its hashes.

:func:`load_package` refuses a package unless every check passes: the format and its version,
every key known (no unknown keys at any level), the label space, the header hashes, the column
specifications, the component graph, and every file present, inside the folder, not a link, and
with the SHA-256 the manifest lists. Files the manifest does not list are refused too, except
the two names operating systems leave behind (``.DS_Store``, ``Thumbs.db``). Each component kind
then checks its own component through its adapter (:data:`ADAPTERS`). A hash catches damage, not
tampering: a package must come from a trusted source.

:func:`write_package` writes a package: it hashes the files already in the folder, writes the
headers' hashes and writes ``package.yaml`` last, so an interrupted export never looks complete.
A package holds trained models, so it is written outside the repository.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from va.labels import LabelSpace, get_label_space
from va.paths import refuse_inside_repository

FORMAT = "va-model-package"
FORMAT_VERSION = 1
MANIFEST = "package.yaml"
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
#: Left in folders by macOS Finder and Windows Explorer; ignored, never read.
IGNORED_NAMES = frozenset({".DS_Store", "Thumbs.db"})

#: Column types an input file may declare.
#:
#: * ``id``: the record id, filled and unique.
#: * ``constant``: one allowed value in every row (``study`` = ``phmrc``).
#: * ``category``: one of ``allowed`` (or blank when ``blank`` is true).
#: * ``number``: a number, within ``range`` when one is given, or one of the words in ``allowed``
#:   (``Don't Know``), or blank when ``blank`` is true.
#: * ``text``: free text.
#: * ``label``: a reference-cause column kept so the layout equals the training file; never read.
COLUMN_TYPES = ("id", "constant", "category", "number", "text", "label")


class PackageError(ValueError):
    """The package is incomplete, inconsistent, or does not match its manifest."""


@dataclass(frozen=True)
class Column:
    """One column of an input file, as the checks and the data dictionary see it."""

    name: str
    type: str
    allowed: tuple[str, ...] = ()
    range: tuple[float, float] | None = None
    #: May the cell be blank? By default yes, except for ``id`` and ``constant`` columns.
    blank: bool | None = None
    #: Does a model read the column? By default yes, except for ``label`` columns.
    read: bool | None = None
    question: str = ""
    unit: str = ""
    #: For a text column a model reads: the fewest content words a record must have (R3).
    min_content_words: int = 0

    def __post_init__(self) -> None:
        if self.blank is None:
            object.__setattr__(self, "blank", self.type not in ("id", "constant"))
        if self.read is None:
            object.__setattr__(self, "read", self.type != "label")


@dataclass(frozen=True)
class InputFile:
    """One file the user supplies, in the exact layout of a training file."""

    id: str
    template: str
    description: str
    columns: tuple[Column, ...]

    @property
    def header(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    @property
    def header_sha256(self) -> str:
        return header_sha256(self.header)

    @property
    def key(self) -> str:
        return next(c.name for c in self.columns if c.type == "id")


@dataclass(frozen=True)
class Upload(InputFile):
    """The one file the user fills in, and the method that builds the package's inputs from it."""

    derive: str = ""


@dataclass(frozen=True)
class Component:
    """One part of the pipeline, run by the adapter its ``kind`` names."""

    id: str
    kind: str
    files: Mapping[str, str] = field(default_factory=dict)
    settings: Mapping[str, Any] = field(default_factory=dict)
    reads: tuple[str, ...] = ()
    uses: tuple[str, ...] = ()


@dataclass(frozen=True)
class Package:
    """A loaded, checked package. ``folder`` is where its files are."""

    name: str
    pipeline: str
    label_space: LabelSpace
    inputs: tuple[InputFile, ...]
    components: tuple[Component, ...]
    final: str
    abstention: Mapping[str, Any]
    card: Mapping[str, Any]
    requirements: Mapping[str, Any]
    provenance: Mapping[str, Any]
    folder: Path | None = None
    upload: Upload | None = None

    @property
    def user_files(self) -> tuple[InputFile, ...]:
        """The files the user supplies: the upload, or else the inputs themselves."""
        return (self.upload,) if self.upload is not None else self.inputs

    def input(self, input_id: str) -> InputFile:
        for item in self.inputs:
            if item.id == input_id:
                return item
        raise KeyError(f"package {self.name!r} has no input {input_id!r}")

    def component(self, component_id: str) -> Component:
        for item in self.components:
            if item.id == component_id:
                return item
        raise KeyError(f"package {self.name!r} has no component {component_id!r}")

    def path(self, component: Component, name: str) -> Path:
        """A component file's path inside the package folder."""
        if self.folder is None:
            raise PackageError("this package was not loaded from a folder")
        if name not in component.files:
            raise KeyError(f"component {component.id!r} lists no file {name!r}")
        return self.folder / name


#: A component kind's own check: receives the loaded package (with its folder) and the component,
#: raises PackageError. It runs only when a package is loaded from a folder.
Adapter = Callable[[Package, Component], None]

#: Component kinds the tool can run, each with its check. The adapters register themselves here;
#: a kind not in this table is refused.
ADAPTERS: dict[str, Adapter] = {}


def register_adapter(kind: str, check: Adapter) -> None:
    if kind in ADAPTERS and ADAPTERS[kind] is not check:
        raise ValueError(f"component kind {kind!r} is already registered")
    ADAPTERS[kind] = check


def header_sha256(names: Sequence[str]) -> str:
    """SHA-256 of a header: the column names in order, joined by a unit separator."""
    return hashlib.sha256("\x1f".join(names).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------------
# Reading and checking


_TOP_KEYS = {
    "format": True,
    "format_version": True,
    "name": True,
    "pipeline": True,
    "label_space": True,
    "inputs": True,
    "upload": False,
    "components": True,
    "final": True,
    "abstention": True,
    "card": True,
    "requirements": True,
    "provenance": True,
}
_LABEL_SPACE_KEYS = {"id": True, "version": True, "hash": True}
_INPUT_KEYS = {
    "id": True,
    "template": True,
    "description": False,
    "header_sha256": True,
    "columns": True,
}
_UPLOAD_KEYS = {**_INPUT_KEYS, "derive": True}
_COLUMN_KEYS = {
    "name": True,
    "type": True,
    "allowed": False,
    "range": False,
    "blank": False,
    "read": False,
    "question": False,
    "unit": False,
    "min_content_words": False,
}
_COMPONENT_KEYS = {
    "id": True,
    "kind": True,
    "files": False,
    "settings": False,
    "reads": False,
    "uses": False,
}
_ABSTENTION_KEYS = {"rule": True, "threshold": True}
_REQUIREMENT_KEYS = {
    "internet": True,
    "hosted_service": False,
    "gpu": True,
    "memory_gb": False,
}


def _mapping(value: Any, where: str, keys: Mapping[str, bool]) -> dict[str, Any]:
    """``value`` as a mapping with only known keys and every required one."""
    if not isinstance(value, dict):
        raise PackageError(f"{where} must be a mapping")
    unknown = sorted(set(value) - set(keys))
    if unknown:
        raise PackageError(f"{where} has unknown keys {unknown}")
    missing = sorted(k for k, required in keys.items() if required and k not in value)
    if missing:
        raise PackageError(f"{where} is missing {missing}")
    return value


def _text(value: Any, where: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise PackageError(f"{where} must be {'text' if empty else 'non-empty text'}")
    return value


def _flag(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise PackageError(f"{where} must be true or false")
    return value


def _names(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise PackageError(f"{where} must be a list of names")
    if len(set(value)) != len(value):
        raise PackageError(f"{where} lists a name twice")
    return tuple(value)


def _column(raw: Any, where: str) -> Column:
    raw = _mapping(raw, where, _COLUMN_KEYS)
    name = _text(raw["name"], f"{where}.name")
    kind = raw["type"]
    if kind not in COLUMN_TYPES:
        raise PackageError(f"{where}: type {kind!r} is not one of {list(COLUMN_TYPES)}")
    allowed: tuple[str, ...] = ()
    if "allowed" in raw:
        if kind not in ("category", "constant", "number"):
            raise PackageError(
                f"{where}: only category, constant and number columns list allowed values"
            )
        allowed = _names(raw["allowed"], f"{where}.allowed")
    if kind == "category" and not allowed:
        raise PackageError(f"{where}: a category column lists its allowed values")
    if kind == "constant" and len(allowed) != 1:
        raise PackageError(f"{where}: a constant column lists exactly one allowed value")
    span = None
    if "range" in raw:
        if kind != "number":
            raise PackageError(f"{where}: only number columns have a range")
        value = raw["range"]
        if (
            not isinstance(value, list)
            or len(value) != 2
            or not all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
            or not all(math.isfinite(v) for v in value)
            or value[0] > value[1]
        ):
            raise PackageError(f"{where}.range must be [low, high] with low <= high")
        span = (float(value[0]), float(value[1]))
    blank = _flag(raw.get("blank", kind not in ("id", "constant")), f"{where}.blank")
    if kind in ("id", "constant") and blank:
        raise PackageError(f"{where}: an {kind} column cannot be blank")
    read = _flag(raw.get("read", kind != "label"), f"{where}.read")
    if kind == "label" and read:
        raise PackageError(f"{where}: a label column is never read")
    words = raw.get("min_content_words", 0)
    if not isinstance(words, int) or isinstance(words, bool) or words < 0:
        raise PackageError(f"{where}.min_content_words must be a whole number, 0 or more")
    if words and (kind != "text" or not read):
        raise PackageError(f"{where}: only a text column a model reads asks for content words")
    return Column(
        name=name,
        type=kind,
        allowed=allowed,
        range=span,
        blank=blank,
        read=read,
        question=_text(raw.get("question", ""), f"{where}.question", empty=True),
        unit=_text(raw.get("unit", ""), f"{where}.unit", empty=True),
        min_content_words=words,
    )


def _input(raw: Any, where: str, keys: Mapping[str, bool] = _INPUT_KEYS) -> InputFile:
    raw = _mapping(raw, where, keys)
    input_id = _text(raw["id"], f"{where}.id")
    template = _text(raw["template"], f"{where}.template")
    if Path(template).name != template or not template.endswith(".csv"):
        raise PackageError(f"{where}.template must be a plain .csv file name")
    if not isinstance(raw["columns"], list) or not raw["columns"]:
        raise PackageError(f"{where}.columns must be a non-empty list")
    columns = tuple(_column(c, f"{where}.columns[{i}]") for i, c in enumerate(raw["columns"]))
    names = [c.name for c in columns]
    if len(set(names)) != len(names):
        duplicated = sorted({n for n in names if names.count(n) > 1})
        raise PackageError(f"{where} lists columns twice: {duplicated}")
    if sum(c.type == "id" for c in columns) != 1:
        raise PackageError(f"{where} has exactly one id column")
    item = InputFile(
        id=input_id,
        template=template,
        description=_text(raw.get("description", ""), f"{where}.description", empty=True),
        columns=columns,
    )
    if raw["header_sha256"] != item.header_sha256:
        raise PackageError(
            f"{where}: the header's hash is {item.header_sha256}, the manifest says "
            f"{raw['header_sha256']}"
        )
    return item


def _component(raw: Any, where: str) -> Component:
    raw = _mapping(raw, where, _COMPONENT_KEYS)
    files = raw.get("files", {})
    if not isinstance(files, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in files.items()
    ):
        raise PackageError(f"{where}.files must map file names to SHA-256 hashes")
    settings = raw.get("settings", {})
    if not isinstance(settings, dict):
        raise PackageError(f"{where}.settings must be a mapping")
    return Component(
        id=_text(raw["id"], f"{where}.id"),
        kind=_text(raw["kind"], f"{where}.kind"),
        files=dict(files),
        settings=dict(settings),
        reads=_names(raw.get("reads", []), f"{where}.reads"),
        uses=_names(raw.get("uses", []), f"{where}.uses"),
    )


def _check_graph(components: Sequence[Component], inputs: Sequence[InputFile], final: str) -> None:
    """Each component uses only earlier ones, reads only declared inputs, and leads to final."""
    input_ids = {i.id for i in inputs}
    seen: set[str] = set()
    for component in components:
        if component.id in seen:
            raise PackageError(f"component {component.id!r} is listed twice")
        unknown_inputs = sorted(set(component.reads) - input_ids)
        if unknown_inputs:
            raise PackageError(
                f"component {component.id!r} reads undeclared inputs {unknown_inputs}"
            )
        later = [u for u in component.uses if u not in seen]
        if later:
            raise PackageError(
                f"component {component.id!r} uses {later}, which are not listed before it"
            )
        if not component.reads and not component.uses:
            raise PackageError(f"component {component.id!r} reads no input and uses no component")
        seen.add(component.id)
    if final not in seen:
        raise PackageError(f"final names {final!r}, which is not a component")
    by_id = {c.id: c for c in components}
    needed: set[str] = set()
    stack = [final]
    while stack:
        current = stack.pop()
        if current not in needed:
            needed.add(current)
            stack.extend(by_id[current].uses)
    unused = [c.id for c in components if c.id not in needed]
    if unused:
        raise PackageError(f"components {unused} do not lead to the final component {final!r}")
    unread = sorted(input_ids - {r for c in components for r in c.reads})
    if unread:
        raise PackageError(f"inputs {unread} are declared but no component reads them")


def _check_files(folder: Path, components: Sequence[Component]) -> None:
    """Every listed file is a regular file inside the folder with its hash; nothing else is."""
    root = folder.resolve()
    listed: dict[str, str] = {}
    for component in components:
        for name, digest in component.files.items():
            where = f"component {component.id!r}, file {name!r}"
            relative = Path(name)
            if (
                relative.is_absolute()
                or not relative.parts
                or any(part in ("", ".", "..") for part in relative.parts)
                or "\\" in name
            ):
                raise PackageError(f"{where}: a file is named by a plain path inside the package")
            if name == MANIFEST:
                raise PackageError(f"{where}: the manifest is not a component file")
            if name in listed:
                raise PackageError(f"{where}: the file is listed by two components")
            path = folder / relative
            for parent in [path, *path.parents]:
                if parent == folder:
                    break
                if parent.is_symlink():
                    raise PackageError(f"{where}: links are not allowed in a package")
            if not path.is_file():
                raise PackageError(f"{where}: the file is missing")
            if not path.resolve().is_relative_to(root):
                raise PackageError(f"{where}: the file is outside the package")
            if not (isinstance(digest, str) and len(digest) == 64):
                raise PackageError(f"{where}: the manifest's hash is not a SHA-256")
            actual = file_sha256(path)
            if actual != digest:
                raise PackageError(
                    f"{where}: the file's SHA-256 is {actual}, the manifest says {digest}"
                )
            listed[name] = digest
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        here = Path(dirpath)
        for name in dirnames:
            if (here / name).is_symlink():
                raise PackageError(f"{(here / name).relative_to(folder)}: links are not allowed")
        for name in filenames:
            relative = (here / name).relative_to(folder).as_posix()
            if relative == MANIFEST or name in IGNORED_NAMES:
                continue
            if relative not in listed:
                raise PackageError(
                    f"{relative}: the file is in the package but not in its manifest"
                )


def package_from_manifest(raw: Any, folder: Path | None = None) -> Package:
    """Check a parsed manifest (and, given ``folder``, its files) and return the package."""
    raw = _mapping(raw, MANIFEST, _TOP_KEYS)
    if raw["format"] != FORMAT:
        raise PackageError(f"format is {raw['format']!r}, not {FORMAT!r}")
    if raw["format_version"] != FORMAT_VERSION:
        raise PackageError(
            f"format version {raw['format_version']!r} is not supported (this tool reads "
            f"{FORMAT_VERSION})"
        )
    space_raw = _mapping(raw["label_space"], "label_space", _LABEL_SPACE_KEYS)
    try:
        space = get_label_space(_text(space_raw["id"], "label_space.id"))
    except FileNotFoundError as exc:
        raise PackageError(str(exc)) from exc
    if str(space_raw["version"]) != space.version or space_raw["hash"] != space.hash:
        raise PackageError(
            f"label space {space.id!r}: the package was made for version {space_raw['version']} "
            f"({space_raw['hash']}); this tool has {space.version} ({space.hash})"
        )
    if not isinstance(raw["inputs"], list) or not raw["inputs"]:
        raise PackageError("inputs must be a non-empty list")
    inputs = tuple(_input(item, f"inputs[{i}]") for i, item in enumerate(raw["inputs"]))
    if len({i.id for i in inputs}) != len(inputs):
        raise PackageError("an input id is listed twice")
    if len({i.template for i in inputs}) != len(inputs):
        raise PackageError("two inputs share a template file name")
    upload = None
    if "upload" in raw:
        from va.derive import deriver

        item = _input(raw["upload"], "upload", _UPLOAD_KEYS)
        upload = Upload(
            id=item.id,
            template=item.template,
            description=item.description,
            columns=item.columns,
            derive=_text(raw["upload"]["derive"], "upload.derive"),
        )
        deriver(upload.derive).check(upload, inputs)
    if not isinstance(raw["components"], list) or not raw["components"]:
        raise PackageError("components must be a non-empty list")
    components = tuple(
        _component(item, f"components[{i}]") for i, item in enumerate(raw["components"])
    )
    final = _text(raw["final"], "final")
    _check_graph(components, inputs, final)
    abstention = _mapping(raw["abstention"], "abstention", _ABSTENTION_KEYS)
    threshold = abstention["threshold"]
    if (
        not isinstance(threshold, int | float)
        or isinstance(threshold, bool)
        or not 0 <= threshold <= 1
    ):
        raise PackageError("abstention.threshold must be a number from 0 to 1")
    _text(abstention["rule"], "abstention.rule")
    requirements = _mapping(raw["requirements"], "requirements", _REQUIREMENT_KEYS)
    _flag(requirements["internet"], "requirements.internet")
    _flag(requirements["gpu"], "requirements.gpu")
    if not isinstance(raw["card"], dict) or not isinstance(raw["provenance"], dict):
        raise PackageError("card and provenance must be mappings")
    import va.adapters  # noqa: F401  (registers the tool's component kinds)

    unknown_kinds = sorted({c.kind for c in components} - set(ADAPTERS))
    if unknown_kinds:
        raise PackageError(f"this tool cannot run component kinds {unknown_kinds}")
    if folder is not None:
        _check_files(folder, components)
    package = Package(
        name=_text(raw["name"], "name"),
        pipeline=_text(raw["pipeline"], "pipeline"),
        label_space=space,
        inputs=inputs,
        components=components,
        final=final,
        abstention=dict(abstention),
        card=dict(raw["card"]),
        requirements=dict(requirements),
        provenance=dict(raw["provenance"]),
        folder=folder,
        upload=upload,
    )
    if folder is not None:
        for component in components:
            ADAPTERS[component.kind](package, component)
    return package


def load_package(folder: str | Path) -> Package:
    """Read and check the package in ``folder``; raise :class:`PackageError` on any failure."""
    folder = Path(folder)
    manifest = folder / MANIFEST
    if folder.is_symlink() or not folder.is_dir():
        raise PackageError(f"{folder} is not a package folder")
    if manifest.is_symlink() or not manifest.is_file():
        raise PackageError(f"{folder} has no {MANIFEST}")
    if manifest.stat().st_size > MAX_MANIFEST_BYTES:
        raise PackageError(f"{MANIFEST} is larger than {MAX_MANIFEST_BYTES} bytes")
    try:
        raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PackageError(f"{MANIFEST} cannot be read: {exc}") from exc
    return package_from_manifest(raw, folder.resolve())


# --------------------------------------------------------------------------------------------
# Writing


def column_manifest(column: Column) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": column.name, "type": column.type}
    if column.allowed:
        entry["allowed"] = list(column.allowed)
    if column.range is not None:
        entry["range"] = list(column.range)
    entry["blank"] = column.blank
    entry["read"] = column.read
    if column.question:
        entry["question"] = column.question
    if column.unit:
        entry["unit"] = column.unit
    if column.min_content_words:
        entry["min_content_words"] = column.min_content_words
    return entry


def write_package(
    folder: str | Path,
    *,
    name: str,
    pipeline: str,
    label_space: LabelSpace,
    inputs: Sequence[InputFile],
    components: Sequence[Component],
    final: str,
    abstention: Mapping[str, Any],
    card: Mapping[str, Any],
    requirements: Mapping[str, Any],
    provenance: Mapping[str, Any],
    upload: Upload | None = None,
) -> Package:
    """Write ``package.yaml`` for the files already in ``folder`` and return the loaded package.

    Each component's ``files`` lists file names; their hashes are computed here. The manifest is
    written last and never over an existing one, then the package is loaded back, so every check
    of :func:`load_package` has passed before this returns.
    """
    folder = refuse_inside_repository(folder, "A model package")
    manifest = folder / MANIFEST
    if manifest.exists():
        raise PackageError(f"{manifest} exists; write a package into a new folder")
    hashed = []
    for component in components:
        files = {}
        for file_name in component.files:
            path = folder / file_name
            if not path.is_file():
                raise PackageError(f"component {component.id!r}: {file_name} is not in {folder}")
            files[file_name] = file_sha256(path)
        hashed.append(
            {
                "id": component.id,
                "kind": component.kind,
                "files": files,
                "settings": dict(component.settings),
                "reads": list(component.reads),
                "uses": list(component.uses),
            }
        )

    def input_manifest(item: InputFile) -> dict[str, Any]:
        return {
            "id": item.id,
            "template": item.template,
            "description": item.description,
            "header_sha256": item.header_sha256,
            "columns": [column_manifest(c) for c in item.columns],
        }

    raw = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "name": name,
        "pipeline": pipeline,
        "label_space": {
            "id": label_space.id,
            "version": label_space.version,
            "hash": label_space.hash,
        },
        "inputs": [input_manifest(item) for item in inputs],
        **({"upload": {**input_manifest(upload), "derive": upload.derive}} if upload else {}),
        "components": hashed,
        "final": final,
        "abstention": dict(abstention),
        "card": dict(card),
        "requirements": dict(requirements),
        "provenance": dict(provenance),
    }
    # Checked before anything is written: a manifest that would not load is never written.
    package_from_manifest(raw, None)
    text = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)
    descriptor = os.open(manifest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    return load_package(folder)


# --------------------------------------------------------------------------------------------
# Command line: va package check <folder>


def describe(package: Package) -> str:
    """A short, plain summary of a checked package, for the terminal."""
    lines = [
        f"Package {package.name} ({package.pipeline}): all checks passed",
        f"  label space  {package.label_space.id} {package.label_space.version} "
        f"({package.label_space.hash})",
    ]
    if package.upload is not None:
        lines.append(
            f"  upload       {len(package.upload.columns)} columns, template "
            f"{package.upload.template}; the inputs are built by {package.upload.derive}"
        )
    for item in package.inputs:
        lines.append(f"  input        {item.id}: {len(item.columns)} columns")
    for component in package.components:
        uses = f", uses {', '.join(component.uses)}" if component.uses else ""
        lines.append(
            f"  component    {component.id} ({component.kind}), {len(component.files)} files{uses}"
        )
    lines.append(f"  final        {package.final}")
    lines.append(
        f"  abstention   {package.abstention['rule']}, threshold {package.abstention['threshold']}"
    )
    needs = [k for k in ("internet", "gpu") if package.requirements.get(k)]
    if package.requirements.get("hosted_service"):
        needs.append(f"hosted service {package.requirements['hosted_service']}")
    lines.append(f"  requires     {', '.join(needs) if needs else 'nothing beyond this computer'}")
    return "\n".join(lines)


def main(argv: Sequence[str]) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="va package", description="check a model package")
    sub = parser.add_subparsers(dest="operation", required=True)
    check = sub.add_parser("check", help="check a package folder and summarise it")
    check.add_argument("folder", type=Path)
    check.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(list(argv))
    try:
        package = load_package(args.folder)
    except PackageError as exc:
        if args.json:
            import json

            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            print(f"Package refused: {exc}", file=sys.stderr)
        return 2
    if args.json:
        import json

        print(json.dumps(summary(package)))
    else:
        print(describe(package))
    return 0


def summary(package: Package) -> dict[str, Any]:
    """What the UI shows about a checked package: no file contents, no hashes of records."""
    return {
        "ok": True,
        "name": package.name,
        "pipeline": package.pipeline,
        "label_space": package.label_space.id,
        "causes": len(package.label_space),
        "cause_list": list(package.label_space.causes),
        # The files the user supplies (with an upload, that one file).
        "inputs": [
            {
                "id": item.id,
                "template": item.template,
                "columns": len(item.columns),
                "description": item.description,
            }
            for item in package.user_files
        ],
        "derive": package.upload.derive if package.upload is not None else None,
        # Changes with any re-export: the UI keys its cached templates on it.
        "manifest_sha256": (
            file_sha256(package.folder / MANIFEST) if package.folder is not None else ""
        ),
        "components": [{"id": c.id, "kind": c.kind} for c in package.components],
        "final": package.final,
        "abstention": dict(package.abstention),
        "requirements": dict(package.requirements),
        "sends_records": any(c.kind == "hosted-prompt" for c in package.components),
        "card": dict(package.card),
        "checks": {
            k: v
            for k, v in package.provenance.items()
            if k in ("holdout_check", "end_to_end_check", "derivation_check")
        },
    }
