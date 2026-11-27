"""The openVA engine behind P1 (InterVA-5) and P2 (InSilicoVA): a Docker image and one R script.

The image is built from ``engines/openva/`` (``va openva build``). A run copies the WHO 2016
indicator file (``va convert who2016``) into a work folder outside the repository, writes a
``config.json`` beside it, and runs ``run_openva.R`` in the container:

* **no network**: ``--network none``, so record-level data cannot leave the container;
* **one bind mount**: the work folder, given with ``--mount`` rather than ``-v``, because ``-v``
  splits a Windows path such as ``C:\\runs`` at its colon;
* **no shell**: the command is an argument list, so a space in a path needs no quoting;
* **no stale script**: the image carries the SHA-256 of the R scripts it was built from, and a run
  refuses an image built from older scripts.

The engine writes every record's probabilities over its own causes (``getIndivProb``). Nothing
here maps them to the study's label space or applies a cutoff; that belongs to the P1 and P2
pipelines and the policy layer (HARNESS.md §4).

**Seed.** InSilicoVA's sampler runs in Java, so R's ``set.seed()`` does not reach it. The seed is
passed to ``codeVA()``, and from there to ``insilico()``.

**Convergence.** InSilicoVA's draws are checked with its Heidelberger-Welch diagnostic
(``csmf.diag``). A run that has not converged raises :class:`EngineNotConverged` **after** its
output has been written: the work folder keeps ``probabilities.csv`` and ``engine.json`` so the
chain can be inspected, and it is the result store that never receives the run. ``va run p2``
stores nothing unless ``--allow-unconverged`` is given, and
:func:`load_engine_output` refuses its output, unless the caller allows it explicitly (the smoke
test does, because its short chains are not meant to converge).

**Versions.** The image does not pin package versions (docs/openva-engine.md). Each run's
``engine.json`` records the versions the container actually ran, and the image id.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from va.paths import REPO_ROOT, refuse_inside_repository
from va.synth.provenance import sha256_file

ENGINE_DIR = REPO_ROOT / "engines" / "openva"
#: The R scripts copied into the image. Their combined hash is the image's script label.
SCRIPTS = ("export_sample.R", "run_openva.R")

#: Part of the image's identity as well: see :func:`scripts_sha256`.
DOCKERFILE = "Dockerfile"
DEFAULT_IMAGE = "va-openva:local"
SCRIPT_LABEL = "org.va.openva.script-sha256"
ENGINE_FORMAT = "va-openva-engine-1"

CONTAINER_WORK = "/work"
CONTAINER_SCRIPTS = "/opt/va-openva"

INTERVA5 = "InterVA5"
INSILICOVA = "InSilicoVA"
MODELS = (INTERVA5, INSILICOVA)
#: InterVA-5's HIV and malaria prevalence settings: high, low, very low.
PRIOR_LEVELS = ("h", "l", "v")

#: Files of a work folder.
INPUT_FILE = "input/who2016_indicators.csv"
CONFIG_FILE = "config.json"
LOG_FILE = "engine.log"
META_FILE = "engine.json"
OUTPUT_DIR = "output"
PROBABILITIES_FILE = "output/probabilities.csv"
DROPPED_FILE = "output/dropped_ids.csv"
SESSION_FILE = "output/r_session.json"

#: A row whose sum is further than this from 1 is counted in engine.json.
SUM_TOL = 1e-6

Runner = Callable[..., subprocess.CompletedProcess]


class EngineError(RuntimeError):
    """The engine could not be built or run, or its output is not what this module expects."""


class EngineNotConverged(EngineError):
    """InSilicoVA's draws failed the convergence check. The output must not be used."""


@dataclass(frozen=True)
class InterVA5Settings:
    """InterVA-5's settings. The defaults are openVA's until the anchor study's are known."""

    hiv: str = "h"
    malaria: str = "h"

    def __post_init__(self) -> None:
        for name in ("hiv", "malaria"):
            if getattr(self, name) not in PRIOR_LEVELS:
                raise EngineError(f"InterVA-5 {name} must be one of {PRIOR_LEVELS}")


@dataclass(frozen=True)
class InSilicoVASettings:
    """InSilicoVA's sampler settings. ``burnin`` and ``thin`` default as ``codeVA()`` sets them.

    The defaults are openVA's until the anchor study's settings are known (docs/openva-engine.md).
    """

    nsim: int = 10000
    burnin: int | None = None
    thin: int | None = None
    seed: int = 1
    conv_csmf: float = 0.02

    def __post_init__(self) -> None:
        if isinstance(self.nsim, bool) or not isinstance(self.nsim, int) or self.nsim < 1:
            raise EngineError("InSilicoVA nsim must be a positive integer")
        if self.burnin is None:
            object.__setattr__(self, "burnin", round(self.nsim / 2))
        if self.thin is None:
            object.__setattr__(self, "thin", 10 + 10 * (self.nsim >= 10000))
        if not 0 <= self.burnin < self.nsim:
            raise EngineError("InSilicoVA burnin must be at least 0 and less than nsim")
        if self.thin < 1:
            raise EngineError("InSilicoVA thin must be at least 1")
        if (self.nsim - self.burnin) // self.thin < 1:
            raise EngineError("InSilicoVA keeps no draws with this nsim, burnin and thin")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise EngineError("InSilicoVA seed must be an integer")
        if not 0 < self.conv_csmf < 1:
            raise EngineError("InSilicoVA conv_csmf must be between 0 and 1")


@dataclass(frozen=True)
class EngineConfig:
    """One model and its settings. Its hash, with the scripts' hash, identifies a run."""

    model: str
    interva5: InterVA5Settings | None = None
    insilicova: InSilicoVASettings | None = None

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise EngineError(f"model must be one of {MODELS}, got {self.model!r}")
        wanted = self.model == INTERVA5
        if (self.interva5 is not None) != wanted or (self.insilicova is not None) == wanted:
            raise EngineError(f"{self.model} takes its own settings and only those")

    @classmethod
    def for_interva5(cls, **settings: Any) -> EngineConfig:
        return cls(model=INTERVA5, interva5=InterVA5Settings(**settings))

    @classmethod
    def for_insilicova(cls, **settings: Any) -> EngineConfig:
        return cls(model=INSILICOVA, insilicova=InSilicoVASettings(**settings))

    def settings(self) -> dict[str, Any]:
        return asdict(self.interva5 if self.model == INTERVA5 else self.insilicova)

    def as_dict(self) -> dict[str, Any]:
        key = "interva5" if self.model == INTERVA5 else "insilicova"
        return {"model": self.model, key: self.settings()}

    def hash(self, scripts_sha256: str) -> str:
        payload = json.dumps({"config": self.as_dict(), "scripts": scripts_sha256}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class EngineOutput:
    """One engine run: every returned record's probabilities over the engine's causes."""

    work_dir: Path
    record_ids: tuple[str, ...]
    causes: tuple[str, ...]
    probs: np.ndarray
    dropped: tuple[str, ...]
    meta: dict[str, Any]

    @property
    def converged(self) -> bool | None:
        """``None`` for InterVA-5, which draws no samples."""
        return self.meta["converged"]


def scripts_sha256(engine_dir: Path = ENGINE_DIR) -> str:
    """One hash over the image's recipe: the R scripts it copies and the Dockerfile itself.

    The Dockerfile is included because a change to the packages, the JDK or the pinned snapshot
    changes what the image does just as surely as a change to a script, and an image built before
    it should not pass as current.
    """
    digest = hashlib.sha256()
    for name in (*SCRIPTS, DOCKERFILE):
        path = engine_dir / name
        if not path.exists():
            raise EngineError(f"engine script not found: {path}")
        digest.update(name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def docker_available(runner: Runner = subprocess.run) -> bool:
    """Whether the ``docker`` command exists and its daemon answers."""
    if shutil.which("docker") is None:
        return False
    try:
        result = runner(["docker", "info"], capture_output=True, text=True, check=False)
    except OSError:
        return False
    return result.returncode == 0


def build_image(
    image: str = DEFAULT_IMAGE,
    *,
    runner: Runner = subprocess.run,
    engine_dir: Path = ENGINE_DIR,
) -> None:
    """Build the engine image, labelled with the scripts' hash. Docker prints to the terminal."""
    command = [
        "docker",
        "build",
        "--tag",
        image,
        "--build-arg",
        f"VA_SCRIPT_SHA256={scripts_sha256(engine_dir)}",
        "--file",
        str(engine_dir / "Dockerfile"),
        str(engine_dir),
    ]
    result = runner(command, check=False)
    if result.returncode != 0:
        raise EngineError(f"docker build failed with exit status {result.returncode}")


def image_info(image: str = DEFAULT_IMAGE, *, runner: Runner = subprocess.run) -> dict[str, Any]:
    """The image's id, platform and labels, or an error saying how to build it."""
    result = runner(
        ["docker", "image", "inspect", "--format", "{{json .}}", image],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise EngineError(f"the engine image {image!r} is not available; run `va openva build`")
    raw = json.loads(result.stdout)
    labels = (raw.get("Config") or {}).get("Labels") or {}
    return {
        "name": image,
        "id": raw.get("Id"),
        "os": raw.get("Os"),
        "architecture": raw.get("Architecture"),
        "script_sha256": labels.get(SCRIPT_LABEL),
    }


def docker_run_command(
    image: str,
    work_dir: Path,
    arguments: Sequence[str],
    *,
    platform_name: str = sys.platform,
) -> list[str]:
    """The ``docker run`` argument list for one container call, on Windows, macOS or Linux."""
    source = str(work_dir)
    if "," in source:
        raise EngineError(
            f"{source} contains a comma, which docker's --mount cannot take; use another folder"
        )
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--mount",
        f"type=bind,source={source},target={CONTAINER_WORK}",
    ]
    if platform_name.startswith("linux") and hasattr(os, "getuid"):
        # Docker Desktop (Windows, macOS) maps file ownership itself; Linux does not.
        command += ["--user", f"{os.getuid()}:{os.getgid()}"]
    return [*command, image, *arguments]


def run_engine(
    indicators: str | Path,
    config: EngineConfig,
    work_dir: str | Path,
    *,
    image: str = DEFAULT_IMAGE,
    runner: Runner = subprocess.run,
    overwrite: bool = False,
    require_convergence: bool = True,
    platform_name: str = sys.platform,
    engine_dir: Path = ENGINE_DIR,
) -> EngineOutput:
    """Run one model over a WHO 2016 indicator file. Everything is written under ``work_dir``."""
    work = _prepare_work_dir(work_dir, overwrite)
    scripts = scripts_sha256(engine_dir)
    info = image_info(image, runner=runner)
    if info["script_sha256"] != scripts:
        raise EngineError(
            f"the image {image!r} was built from other R scripts than engines/openva/ holds now; "
            "rebuild it with `va openva build`"
        )

    source = Path(indicators)
    input_ids = _read_input_ids(source)
    target = work / INPUT_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    container_config = {
        **config.as_dict(),
        "input": f"{CONTAINER_WORK}/{INPUT_FILE}",
        "output_dir": f"{CONTAINER_WORK}/{OUTPUT_DIR}",
    }
    (work / CONFIG_FILE).write_text(json.dumps(container_config, indent=2), encoding="utf-8")

    started = dt.datetime.now(dt.UTC)
    command = docker_run_command(
        image,
        work,
        [f"{CONTAINER_SCRIPTS}/run_openva.R", f"{CONTAINER_WORK}/{CONFIG_FILE}"],
        platform_name=platform_name,
    )
    result = runner(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    log = (result.stdout or "") + (result.stderr or "")
    (work / LOG_FILE).write_text(log, encoding="utf-8")
    if result.returncode != 0:
        tail = "\n".join(log.strip().splitlines()[-10:])
        raise EngineError(
            f"the engine exited with status {result.returncode}; see {work / LOG_FILE}\n{tail}"
        )

    ids, causes, probs = _read_probabilities(work / PROBABILITIES_FILE)
    dropped = _read_ids(work / DROPPED_FILE)
    _check_ids(input_ids, ids, dropped)
    session = _read_session(work / SESSION_FILE, config)
    converged = None
    if config.model == INSILICOVA:
        converged = bool((session.get("convergence") or {}).get("converged"))

    sums = probs.sum(axis=1)
    meta = {
        "format": ENGINE_FORMAT,
        "created_at": started.replace(microsecond=0).isoformat(),
        "config": config.as_dict(),
        "config_hash": config.hash(scripts),
        "scripts_sha256": scripts,
        "image": info,
        "host": {"platform": platform_name, "machine": platform.machine()},
        "input": {
            "file": source.name,
            "sha256": sha256_file(target),
            "records": len(input_ids),
        },
        "output": {
            "probabilities_sha256": sha256_file(work / PROBABILITIES_FILE),
            "records": len(ids),
            "causes": len(causes),
            "dropped_records": len(dropped),
            "non_finite_rows": int((~np.all(np.isfinite(probs), axis=1)).sum()),
            "zero_sum_rows": int(np.sum(np.isclose(sums, 0.0))),
            "rows_not_summing_to_one": int(np.sum(~np.isclose(sums, 1.0, atol=SUM_TOL, rtol=0))),
        },
        "r_session": session,
        "converged": converged,
    }
    (work / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    non_finite = meta["output"]["non_finite_rows"]
    if non_finite:
        # A cell the reader could not parse becomes NaN. Counting it and carrying on would let a
        # broken run be scored, so the run fails here and the work folder keeps the evidence.
        raise EngineError(f"{non_finite} row(s) of {PROBABILITIES_FILE} are not finite; see {work}")

    output = EngineOutput(
        work_dir=work, record_ids=ids, causes=causes, probs=probs, dropped=dropped, meta=meta
    )
    if require_convergence and converged is False:
        raise EngineNotConverged(_not_converged_message(meta, work))
    return output


def load_engine_output(work_dir: str | Path, *, require_convergence: bool = True) -> EngineOutput:
    """Read a finished run back, checking its probabilities against the hash in engine.json."""
    work = Path(work_dir)
    meta_path = work / META_FILE
    if not meta_path.exists():
        raise EngineError(f"{work} holds no finished engine run ({META_FILE} is missing)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != ENGINE_FORMAT:
        raise EngineError(f"{meta_path} is not a {ENGINE_FORMAT} file")
    probabilities = work / PROBABILITIES_FILE
    if sha256_file(probabilities) != meta["output"]["probabilities_sha256"]:
        raise EngineError(f"{probabilities} changed after the run; its hash no longer matches")
    if require_convergence and meta.get("converged") is False:
        raise EngineNotConverged(_not_converged_message(meta, work))
    ids, causes, probs = _read_probabilities(probabilities)
    return EngineOutput(
        work_dir=work,
        record_ids=ids,
        causes=causes,
        probs=probs,
        dropped=_read_ids(work / DROPPED_FILE),
        meta=meta,
    )


def export_sample(
    work_dir: str | Path,
    *,
    image: str = DEFAULT_IMAGE,
    runner: Runner = subprocess.run,
    platform_name: str = sys.platform,
) -> Path:
    """Write InterVA-5's RandomVA5 sample to ``<work_dir>/input/randomva5.csv`` (smoke test)."""
    work = refuse_inside_repository(work_dir, "The engine's sample input")
    work.mkdir(parents=True, exist_ok=True)
    command = docker_run_command(
        image,
        work,
        [f"{CONTAINER_SCRIPTS}/export_sample.R", f"{CONTAINER_WORK}/input/randomva5.csv"],
        platform_name=platform_name,
    )
    result = runner(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    path = work / "input" / "randomva5.csv"
    if result.returncode != 0 or not path.exists():
        raise EngineError(f"exporting RandomVA5 failed:\n{result.stderr or result.stdout}")
    return path


def _prepare_work_dir(work_dir: str | Path, overwrite: bool) -> Path:
    work = refuse_inside_repository(work_dir, "An engine run")
    if work.exists() and any(work.iterdir()):
        if not overwrite:
            raise EngineError(f"{work} is not empty; pass overwrite to replace an earlier run")
        if not ((work / CONFIG_FILE).exists() or (work / META_FILE).exists()):
            raise EngineError(
                f"{work} is not empty and does not look like an engine run; refusing to delete it"
            )
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    return work


def _read_input_ids(path: Path) -> tuple[str, ...]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or header[0] != "ID":
            raise EngineError(
                f"{path} is not a WHO 2016 indicator file: its first column is not ID"
            )
        ids = tuple(row[0] for row in reader if row)
    repeated = sorted(r for r, n in Counter(ids).items() if n > 1)
    if repeated:
        raise EngineError(f"{path} repeats record id(s) {repeated[:5]}")
    if not ids:
        raise EngineError(f"{path} has no records")
    return ids


def _read_probabilities(path: Path) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray]:
    if not path.exists():
        raise EngineError(f"the engine wrote no {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or header[0] != "ID" or len(header) < 2:
            raise EngineError(f"{path} does not start with ID and at least one cause")
        ids: list[str] = []
        rows: list[list[float]] = []
        for line, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise EngineError(f"{path}: line {line} has {len(row)} cells for {len(header)}")
            ids.append(row[0])
            rows.append([_number(cell) for cell in row[1:]])
    causes = tuple(header[1:])
    if len(set(causes)) != len(causes):
        raise EngineError(f"{path} repeats a cause column")
    probs = np.array(rows, dtype=np.float64).reshape(len(ids), len(causes))
    return tuple(ids), causes, probs


def _number(cell: str) -> float:
    try:
        return float(cell)
    except ValueError:
        return math.nan


def _read_ids(path: Path) -> tuple[str, ...]:
    if not path.exists():
        raise EngineError(f"the engine wrote no {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        return tuple(row[0] for row in reader if row)


def _check_ids(input_ids: Sequence[str], output_ids: Sequence[str], dropped: Sequence[str]) -> None:
    repeated = sorted(r for r, n in Counter(output_ids).items() if n > 1)
    if repeated:
        raise EngineError(f"the engine returned record id(s) {repeated[:5]} more than once")
    unknown = sorted(set(output_ids) - set(input_ids))
    if unknown:
        raise EngineError(f"the engine returned {len(unknown)} record id(s) not in the input")
    if set(dropped) != set(input_ids) - set(output_ids):
        raise EngineError("the engine's list of dropped records does not match its output")


def _read_session(path: Path, config: EngineConfig) -> dict[str, Any]:
    if not path.exists():
        raise EngineError(f"the engine wrote no {path.name}")
    session = json.loads(path.read_text(encoding="utf-8"))
    if session.get("model") != config.model:
        raise EngineError(f"{path.name} is for {session.get('model')!r}, not {config.model!r}")
    if config.model == INSILICOVA and not isinstance(session.get("convergence"), dict):
        raise EngineError(f"{path.name} has no convergence result for InSilicoVA")
    return session


def _not_converged_message(meta: dict[str, Any], work: Path) -> str:
    convergence = (meta.get("r_session") or {}).get("convergence") or {}
    failed = convergence.get("causes_failed") or []
    return (
        f"InSilicoVA did not converge: {len(failed)} of {convergence.get('causes_tested')} causes "
        f"with CSMF above {convergence.get('conv_csmf')} failed the Heidelberger-Welch test "
        f"({', '.join(map(str, failed[:5]))}). Do not use {work}. Rerun with a longer chain "
        "(a new configuration)."
    )
