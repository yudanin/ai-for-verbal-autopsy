"""Result store: prediction sets on disk, outside the repository.

A stored arm run is one folder, addressed by model, config hash and fold scheme:

    <root>/<model_id>/<config_hash>/<fold_scheme_hash>/
        run.json         what the folder holds
        outer-0.npz …    one set per outer fold
        oof-0.npz …      one out-of-fold set per outer fold (none for an arm that makes
                         none; ``run.json`` records how many)
        holdout.npz      when the fold file has a holdout

Each ``.npz`` holds the record ids, the probabilities, the abstention flags and the provenance as
JSON. Nothing in it needs pickle to load. A prediction set is record-level data, so the store
refuses any folder inside the repository (DATA_POLICY.md). A stored run is written once:
replacing it takes ``overwrite=True``, as it does for a fold file.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import fields
from pathlib import Path

import numpy as np

from va.contract import PredictionSet, Provenance, Stage, validate
from va.cv import ArmRun
from va.labels import LabelSpace
from va.paths import refuse_inside_repository

#: The index file of a stored run.
RUN_INDEX = "run.json"

#: A folder name the store creates: letters, digits, dot, underscore and hyphen, not only dots.
_SEGMENT = re.compile(r"^(?!\.+$)[A-Za-z0-9._-]+$")


class StoreError(ValueError):
    """A prediction set cannot be stored, or read back, as asked."""


def save_arm_run(run: ArmRun, root: str | Path, *, overwrite: bool = False) -> Path:
    """Write every set of ``run`` under ``root``. Returns the run's folder."""
    _check_segment(run.model_id)
    _check_segment(run.fold_scheme_hash)
    sets = run.sets()
    if {s.provenance.model_id for s in sets} != {run.model_id}:
        raise StoreError(f"the run's sets are not all from model {run.model_id!r}")
    if {s.provenance.fold_scheme_hash for s in sets} != {run.fold_scheme_hash}:
        raise StoreError(f"the run's sets are not all under fold scheme {run.fold_scheme_hash!r}")
    config_hashes = {s.provenance.config_hash for s in sets}
    if len(config_hashes) != 1:
        raise StoreError(f"the run's sets carry {len(config_hashes)} config hashes")
    config_hash = config_hashes.pop()
    _check_segment(config_hash)

    base = refuse_inside_repository(root, "A prediction set")
    directory = base / run.model_id / config_hash / run.fold_scheme_hash
    if directory.exists() and any(directory.iterdir()):
        if not overwrite:
            raise StoreError(f"{directory} already holds a stored run; pass overwrite=True")
        for old in [*directory.glob("*.npz"), directory / RUN_INDEX]:
            old.unlink(missing_ok=True)
    directory.mkdir(parents=True, exist_ok=True)

    for k, predictions in enumerate(run.outer):
        _write_set(predictions, directory / f"outer-{k}.npz")
    if len(run.oof) not in (0, len(run.outer)):
        raise StoreError(f"{len(run.oof)} out-of-fold sets for {len(run.outer)} outer folds")
    for k, predictions in enumerate(run.oof):
        _write_set(predictions, directory / f"oof-{k}.npz")
    if run.holdout is not None:
        _write_set(run.holdout, directory / "holdout.npz")
    first = sets[0].provenance
    index = {
        "model_id": run.model_id,
        "config_hash": config_hash,
        "fold_scheme_hash": run.fold_scheme_hash,
        "label_space_id": first.label_space_id,
        "label_space_hash": first.label_space_hash,
        "n_outer": len(run.outer),
        "n_oof": len(run.oof),
        "holdout": run.holdout is not None,
    }
    (directory / RUN_INDEX).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return directory


def load_arm_run(directory: str | Path, label_space: LabelSpace) -> ArmRun:
    """Read a stored run back, validating every set against ``label_space``."""
    directory = Path(directory)
    try:
        index = json.loads((directory / RUN_INDEX).read_text(encoding="utf-8"))
        n_outer = int(index["n_outer"])
        # Runs stored before arms could skip the out-of-fold set have one per outer fold.
        n_oof = int(index.get("n_oof", n_outer))
        holdout = bool(index["holdout"])
        model_id = str(index["model_id"])
        scheme = str(index["fold_scheme_hash"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise StoreError(f"{directory} holds no readable {RUN_INDEX}: {exc}") from exc
    if n_oof not in (0, n_outer):
        raise StoreError(f"{directory}: {n_oof} out-of-fold sets for {n_outer} outer folds")
    run = ArmRun(
        model_id=model_id,
        fold_scheme_hash=scheme,
        outer=tuple(_read_set(directory / f"outer-{k}.npz", label_space) for k in range(n_outer)),
        oof=tuple(_read_set(directory / f"oof-{k}.npz", label_space) for k in range(n_oof)),
        holdout=_read_set(directory / "holdout.npz", label_space) if holdout else None,
    )
    sets = run.sets()
    if {s.provenance.model_id for s in sets} != {model_id} or {
        s.provenance.fold_scheme_hash for s in sets
    } != {scheme}:
        raise StoreError(f"{directory}: the stored sets do not match {RUN_INDEX}")
    return run


def find_arm_runs(root: str | Path, fold_scheme_hash: str) -> dict[str, Path]:
    """Every stored run under ``root`` for one fold scheme.

    An arm with one configuration is keyed by its model id. An arm with several (a prompted arm
    run under two frozen prompts, for example) has every one of them keyed
    ``<model id>@<config hash>``, so nothing is hidden and nothing is picked silently; a caller
    that needs exactly one run of an arm uses :func:`arm_run`.
    """
    base = Path(root).resolve()
    by_arm: dict[str, list[Path]] = {}
    for index in sorted(base.glob(f"*/*/{fold_scheme_hash}/{RUN_INDEX}")):
        directory = index.parent
        by_arm.setdefault(directory.parent.parent.name, []).append(directory)
    found: dict[str, Path] = {}
    for model_id, directories in by_arm.items():
        if len(directories) == 1:
            found[model_id] = directories[0]
        else:
            for directory in directories:
                found[f"{model_id}@{directory.parent.name}"] = directory
    return found


def arm_run(stored: dict[str, Path], model_id: str, config_hash: str | None = None) -> Path | None:
    """The one stored run of ``model_id`` in a :func:`find_arm_runs` result: by its config hash
    when given, else the arm's only run. ``None`` when the arm is not stored. Raises when the
    arm has several configurations and none was named: choosing one silently is how a
    comparison goes wrong."""
    if config_hash is not None:
        key = f"{model_id}@{config_hash}"
        if key in stored:
            return stored[key]
        directory = stored.get(model_id)
        return directory if directory is not None and directory.parent.name == config_hash else None
    if model_id in stored:
        return stored[model_id]
    several = sorted(k.split("@", 1)[1] for k in stored if k.startswith(model_id + "@"))
    if several:
        raise StoreError(
            f"{model_id} is stored under {len(several)} config hashes ({', '.join(several)}); "
            "name the one to use"
        )
    return None


def _check_segment(value: str) -> None:
    if not _SEGMENT.match(value or ""):
        raise StoreError(f"{value!r} cannot be used as a path segment in the store")


def _write_set(predictions: PredictionSet, path: Path) -> None:
    provenance = {}
    for item in fields(Provenance):
        value = getattr(predictions.provenance, item.name)
        if isinstance(value, Stage):
            value = value.value
        elif isinstance(value, dt.datetime):
            value = value.isoformat()
        provenance[item.name] = value
    np.savez(
        path,
        record_ids=np.array(predictions.record_ids, dtype=str),
        probs=predictions.probs,
        abstain=predictions.abstain,
        provenance=np.array(json.dumps(provenance)),
    )


def _read_set(path: Path, label_space: LabelSpace) -> PredictionSet:
    try:
        with np.load(path, allow_pickle=False) as archive:
            record_ids = tuple(str(r) for r in archive["record_ids"])
            probs = np.array(archive["probs"], dtype=np.float64)
            abstain = np.array(archive["abstain"], dtype=bool)
            raw = json.loads(str(archive["provenance"]))
    except (OSError, KeyError, ValueError) as exc:
        raise StoreError(f"cannot read {path}: {exc}") from exc
    expected = {item.name for item in fields(Provenance)}
    if set(raw) != expected:
        raise StoreError(
            f"{path}: provenance fields differ from this code's: {sorted(set(raw) ^ expected)}"
        )
    raw["stage"] = Stage(raw["stage"])
    raw["created_at"] = dt.datetime.fromisoformat(raw["created_at"])
    predictions = PredictionSet(
        record_ids=record_ids, probs=probs, abstain=abstain, provenance=Provenance(**raw)
    )
    return validate(predictions, label_space)
