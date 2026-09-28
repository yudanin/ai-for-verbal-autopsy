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

**Seed.** Both models take a ``seed``, and ``run_openva.R`` seeds R's generator with it before
``codeVA()``; InSilicoVA's also goes to its Java sampler. On PHMRC input both models' R code draws
from R's generator — InSilicoVA before the sampler starts, InterVA inside ``interVA_train`` — and
nothing seeded that. Measured 2026-09-28 on one PHMRC fit each: without ``set.seed``, two runs
with the same settings differed on every record (InSilicoVA: 53 of 723 top causes changed;
InterVA: 16 of 904); with it, identical, chain extensions included. On WHO 2016 input InterVA
draws nothing and its seed is inert. The smoke test's seed check runs the untrained path, which is
why it never caught this.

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
#: PHMRC mode writes the questionnaire itself, and the training records beside it.
PHMRC_INPUT_FILE = "input/phmrc_test.csv"
PHMRC_TRAIN_FILE = "input/phmrc_train.csv"
#: openVA's data types this adapter drives. PHMRC input trains; see :class:`EngineConfig`.
WHO2016, PHMRC = "WHO2016", "PHMRC"
DATA_TYPES = (WHO2016, PHMRC)
PHMRC_MODULES = ("adult", "child", "neonate")
#: How PHMRC durations become binary symptoms. openVA's `ConvertData.phmrc` calls this `cutoff`
#: and takes "default" (PHMRC's published thresholds) or "adapt" (thresholds picked from the causes
#: of every record passed in). Only "default" is allowed here: "adapt" reads the causes of the test
#: records too, so it cannot be used across a fold boundary.
#:
#: Note that `codeVA`'s own `convert.type` argument does **not** reach this function — its
#: parameter is `cutoff`, so `convert.type` falls into `...` here. `convert.type` is not dead,
#: though: `codeVA` also hands it to `insilico.train` and `interVA_train` as `type`, which chooses
#: how the learned conditional probabilities become InterVA letter grades ("quantile", "fixed" or
#: "empirical"). The adapter passes `cutoff` for the converter and pins `convert.type` for the
#: probbase (:data:`CONVERT_TYPE`).
CUTOFF = "default"
CUTOFFS = (CUTOFF,)
#: How the conditional probabilities learned from PHMRC training records become InterVA letter
#: grades in the probbase: openVA's default, and the choice in its published PHMRC example. Pinned
#: in the R script rather than configurable, so it is a stated setting, not an inherited default.
CONVERT_TYPE = "quantile"
CONFIG_FILE = "config.json"
#: The Java heap InSilicoVA's sampler may use. The sampler keeps a probbase-sized block per kept
#: draw, about 35 KB, so a chain of 80,000 draws kept unthinned needs about 2.5 GB; openVA's own
#: default is 1 GB, which is why it thins. The JVM takes this at its first start in the R process,
#: so the script sets it before anything else touches Java. An execution resource, not a setting:
#: it does not enter the configuration hash. The Docker VM must have room for it (Colima here
#: has 8 GB).
JAVA_HEAP = "4g"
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
    """InterVA-5's settings. The defaults are openVA's until the anchor study's are known.

    ``seed`` seeds R's generator before ``codeVA()``. On WHO 2016 input InterVA-5 draws nothing
    and it is inert; on PHMRC input ``interVA_train`` draws from R's generator, and without it the
    same fit gives different answers (2026-09-28; docs/decisions.md, ``insilicova-seed``).
    """

    hiv: str = "h"
    malaria: str = "h"
    seed: int = 1

    def __post_init__(self) -> None:
        for name in ("hiv", "malaria"):
            if getattr(self, name) not in PRIOR_LEVELS:
                raise EngineError(f"InterVA-5 {name} must be one of {PRIOR_LEVELS}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise EngineError("InterVA-5 seed must be an integer")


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
    #: Whether InSilicoVA may double its chain, at most twice and from the last state, when the
    #: convergence check fails. openVA's own default is True; this adapter's is False, so that a
    #: WHO-instrument run has one stated chain length (docs/decisions.md,
    #: ``insilicova-convergence``). PHMRC mode turns it on, because no fixed length converges on
    #: every fold there (``insilicova-auto-length-on-phmrc``).
    auto_length: bool = False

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


def _mode_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Take the mode keys out of a settings dict, leaving the model's own settings behind."""
    keys = ("data_type", "phmrc_type", "cutoff")
    return {key: settings.pop(key) for key in keys if key in settings}


@dataclass(frozen=True)
class EngineConfig:
    """One model and its settings. Its hash, with the scripts' hash, identifies a run."""

    model: str
    interva5: InterVA5Settings | None = None
    insilicova: InSilicoVASettings | None = None
    #: ``WHO2016`` reads indicators and uses the built-in knowledge base; ``PHMRC`` reads the PHMRC
    #: questionnaire and **trains** on the records the caller supplies.
    data_type: str = WHO2016
    phmrc_type: str | None = None
    cutoff: str | None = None

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise EngineError(f"model must be one of {MODELS}, got {self.model!r}")
        wanted = self.model == INTERVA5
        if (self.interva5 is not None) != wanted or (self.insilicova is not None) == wanted:
            raise EngineError(f"{self.model} takes its own settings and only those")
        if self.data_type not in DATA_TYPES:
            raise EngineError(f"data_type must be one of {DATA_TYPES}, got {self.data_type!r}")
        phmrc = self.data_type == PHMRC
        if phmrc:
            if self.phmrc_type not in PHMRC_MODULES:
                raise EngineError(f"phmrc_type must be one of {PHMRC_MODULES}")
            if self.cutoff not in CUTOFFS:
                raise EngineError(
                    f"cutoff must be {CUTOFF!r}: openVA's 'adapt' picks its thresholds from the "
                    "causes of every record it is given, test records included, so it cannot be "
                    "used inside a fold"
                )
        elif self.phmrc_type is not None or self.cutoff is not None:
            raise EngineError("phmrc_type and cutoff belong to PHMRC input only")

    @property
    def trains(self) -> bool:
        """Whether this configuration fits a model to training records the caller supplies."""
        return self.data_type == PHMRC

    @classmethod
    def for_interva5(cls, **settings: Any) -> EngineConfig:
        mode = _mode_settings(settings)
        return cls(model=INTERVA5, interva5=InterVA5Settings(**settings), **mode)

    @classmethod
    def for_insilicova(cls, **settings: Any) -> EngineConfig:
        mode = _mode_settings(settings)
        return cls(model=INSILICOVA, insilicova=InSilicoVASettings(**settings), **mode)

    @classmethod
    def for_phmrc(
        cls,
        model: str,
        *,
        phmrc_type: str = "adult",
        cutoff: str = CUTOFF,
        **settings: Any,
    ) -> EngineConfig:
        """A configuration that trains on PHMRC questionnaire records.

        InSilicoVA gets ``auto_length`` here unless the caller says otherwise: on this data no
        fixed chain converges on every fold, and letting openVA extend the chain is its own answer
        to that (docs/decisions.md, ``insilicova-auto-length-on-phmrc``).
        """
        maker = cls.for_interva5 if model == INTERVA5 else cls.for_insilicova
        if model == INSILICOVA:
            settings.setdefault("auto_length", True)
        return maker(data_type=PHMRC, phmrc_type=phmrc_type, cutoff=cutoff, **settings)

    def settings(self) -> dict[str, Any]:
        return asdict(self.interva5 if self.model == INTERVA5 else self.insilicova)

    def as_dict(self) -> dict[str, Any]:
        key = "interva5" if self.model == INTERVA5 else "insilicova"
        settings = self.settings()
        if self.model == INSILICOVA and not settings.get("auto_length"):
            # Absent rather than false, so every run stored before this setting existed keeps the
            # configuration hash it was stored under.
            settings.pop("auto_length", None)
        out: dict[str, Any] = {"model": self.model, key: settings}
        if self.data_type != WHO2016:
            # Only when it is not the default, so every stored WHO 2016 run keeps its hash.
            out["data_type"] = self.data_type
            out["phmrc_type"] = self.phmrc_type
            out["cutoff"] = self.cutoff
        return out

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

    @property
    def accepted_imprecise(self) -> tuple[str, ...]:
        """Causes accepted as imprecise by name (:func:`imprecise_only`); empty when none."""
        return tuple(self.meta.get("accepted_imprecise") or ())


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
    reuse: bool = False,
    require_convergence: bool = True,
    allow_imprecise: Sequence[str] = (),
    platform_name: str = sys.platform,
    engine_dir: Path = ENGINE_DIR,
    train: str | Path | None = None,
    cause_column: str | None = None,
) -> EngineOutput:
    """Run one model over the records in ``indicators``. Everything is written under ``work_dir``.

    With a WHO 2016 configuration that file holds indicators and the engine uses its built-in
    knowledge base. With a PHMRC configuration it holds the questionnaire itself, ``train`` holds
    the training records and ``cause_column`` names their cause, and the engine **fits a model** to
    them: keep ``train`` inside one fold's training records, or the run has seen the test set.
    """
    if reuse:
        finished = reusable_run(work_dir, config, indicators, train, engine_dir=engine_dir)
        if finished is not None:
            return load_engine_output(
                finished, require_convergence=require_convergence, allow_imprecise=allow_imprecise
            )
    work = _prepare_work_dir(work_dir, overwrite)
    scripts = scripts_sha256(engine_dir)
    info = image_info(image, runner=runner)
    if info["script_sha256"] != scripts:
        raise EngineError(
            f"the image {image!r} was built from other R scripts than engines/openva/ holds now; "
            "rebuild it with `va openva build`"
        )

    if config.trains != (train is not None):
        raise EngineError(
            "a PHMRC configuration needs training records and a WHO 2016 one takes none"
        )
    source = Path(indicators)
    input_ids = _read_input_ids(source)
    input_name = PHMRC_INPUT_FILE if config.trains else INPUT_FILE
    target = work / input_name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    container_config = {
        **config.as_dict(),
        "input": f"{CONTAINER_WORK}/{input_name}",
        "output_dir": f"{CONTAINER_WORK}/{OUTPUT_DIR}",
        # An execution resource, not a setting: it is not part of the configuration hash.
        "java_heap": JAVA_HEAP,
    }
    training: dict[str, Any] | None = None
    if train is not None:
        if not cause_column:
            raise EngineError("PHMRC training records need the name of their cause column")
        train_source = Path(train)
        train_target = work / PHMRC_TRAIN_FILE
        shutil.copyfile(train_source, train_target)
        container_config["train"] = f"{CONTAINER_WORK}/{PHMRC_TRAIN_FILE}"
        container_config["cause_column"] = cause_column
        train_ids = _read_input_ids(train_source)
        overlap = sorted(set(train_ids) & set(input_ids))
        if overlap:
            raise EngineError(
                f"{len(overlap)} record(s) are in both the training and the input file, the first "
                f"being {overlap[0]}: a fit must not see the records it will be scored on"
            )
        training = {
            "file": train_source.name,
            "sha256": sha256_file(train_target),
            "records": len(train_ids),
            "cause_column": cause_column,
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
    accepted_imprecise: list[str] | None = None
    if config.model == INSILICOVA:
        converged = bool((session.get("convergence") or {}).get("converged"))
        if not converged:
            accepted_imprecise = imprecise_only(session.get("convergence") or {}, allow_imprecise)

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
        **({"training": training} if training else {}),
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
        # The named causes whose half-width alone failed, when that is all that failed and the
        # caller allowed those causes: the run is then accepted as converged on every other cause.
        "accepted_imprecise": accepted_imprecise,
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
    if require_convergence and converged is False and accepted_imprecise is None:
        raise EngineNotConverged(_not_converged_message(meta, work))
    return output


def imprecise_only(convergence: dict[str, Any], allowed: Sequence[str]) -> list[str] | None:
    """The failed causes, if every one of them is in ``allowed`` and failed the half-width test
    alone — its stationarity passed — else ``None``.

    This is the allowance behind ``--allow-imprecise`` (docs/decisions.md,
    ``insilicova-convergence``, addendum of 2026-09-28): a cause the model cannot pin down on
    this data — measured for Pneumonia on PHMRC adults — may be accepted as imprecise by name,
    while any stationarity failure, any half-width failure of another cause, or a cause with no
    test result still refuses the run. Runs recorded before the per-cause table existed have no
    rows and are never accepted this way.
    """
    failed = [str(cause) for cause in convergence.get("causes_failed") or []]
    if not failed or not allowed:
        return None
    rows = {row.get("cause"): row for row in convergence.get("causes") or []}
    for cause in failed:
        row = rows.get(cause)
        if cause not in allowed or row is None:
            return None
        if not row.get("stationary") or row.get("halfwidth_passed") or row.get("halfwidth") is None:
            return None
    return failed


def load_engine_output(
    work_dir: str | Path, *, require_convergence: bool = True, allow_imprecise: Sequence[str] = ()
) -> EngineOutput:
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
    if meta.get("converged") is False:
        # Acceptance is judged afresh from the record under the caller's allowance, which may
        # differ from the one in force when the run was written; the file itself is not changed.
        convergence = (meta.get("r_session") or {}).get("convergence") or {}
        accepted = imprecise_only(convergence, allow_imprecise)
        if accepted is not None:
            meta = {**meta, "accepted_imprecise": accepted}
        elif require_convergence:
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


def reusable_run(
    work_dir: str | Path,
    config: EngineConfig,
    indicators: str | Path,
    train: str | Path | None = None,
    *,
    engine_dir: Path = ENGINE_DIR,
) -> Path | None:
    """The work folder, if it holds a finished run of exactly this configuration on exactly these
    inputs; else ``None``.

    Runs are repeatable (both models are seeded, docs/decisions.md ``insilicova-seed``), so a
    finished fit whose configuration hash — scripts included — and input and training file hashes
    all match would come out identical if run again. ``va run p2 --reuse`` uses this so that a
    run refused at its sixteenth fit does not repeat the fifteen before it. A run that was refused
    is reusable too: whether it is accepted is decided afresh from its record, so a fit refused
    before an allowance was named is accepted under the allowance without sampling again.
    """
    work = Path(work_dir)
    meta_path = work / META_FILE
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if meta.get("format") != ENGINE_FORMAT:
        return None
    if meta.get("config_hash") != config.hash(scripts_sha256(engine_dir)):
        return None
    if (meta.get("input") or {}).get("sha256") != sha256_file(Path(indicators)):
        return None
    recorded_train = (meta.get("training") or {}).get("sha256")
    if train is None:
        if recorded_train is not None:
            return None
    elif recorded_train != sha256_file(Path(train)):
        return None
    if not (work / PROBABILITIES_FILE).exists():
        return None
    return work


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
        f"({', '.join(_failure_details(convergence, failed[:5]))}). Do not use {work}. Rerun with "
        "a longer chain (a new configuration)."
    )


def _failure_details(convergence: dict[str, Any], failed: Sequence[str]) -> list[str]:
    """Each failed cause with which of the two tests it failed, when the run recorded the table.

    Heidelberger-Welch is two tests per cause: stationarity (a p-value) and half-width (the 95%
    interval of the mean within 10% of the mean). Which one failed says whether the chain wanders
    or is merely imprecise, and those call for different remedies.
    """
    rows = {row.get("cause"): row for row in convergence.get("causes") or [] if row.get("cause")}
    details = []
    for cause in failed:
        row = rows.get(cause)
        if row is None:
            details.append(str(cause))
            continue
        parts = []
        if not row.get("stationary", True):
            p, adjusted = row.get("pvalue"), row.get("pvalue_adjusted")
            text = "not stationary"
            if p is not None:
                text += f", p={p:.3f}"
                if adjusted is not None:
                    text += f" (Holm-adjusted {adjusted:.3f})"
            parts.append(text)
        if not row.get("halfwidth_passed", True):
            mean, halfwidth = row.get("mean"), row.get("halfwidth")
            if not mean or halfwidth is None:
                parts.append("no half-width result")
            else:
                parts.append(f"half-width too wide, {halfwidth / mean:.0%} of the mean")
        details.append(f"{cause}: {'; '.join(parts) or 'no test result'}")
    return details
