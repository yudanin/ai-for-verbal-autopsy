"""Pinned third-party inputs for the format twin: fetched at build time, verified, parsed.

Three inputs come from the openVA project and are GPL-licensed. This repository is MIT-licensed,
so they are never copied into it. Each is downloaded into a cache outside the repository —
``~/.cache/va/inputs`` unless ``VA_CACHE_DIR`` says otherwise — pinned to one commit, and
refused unless its SHA-256 matches the value recorded here. A file that changed upstream, or
was edited in the cache, cannot silently change the dataset.

* ``probbase3.rda`` — InterVA-4.03's table of P(indicator | cause), from the InterVA4 R package.
* ``2012WHO_to_InterVA4.csv`` — pyCrossVA's list of the 245 WHO 2012 indicators, in InterVA-4
  input order, with the question each one answers.
* ``2012WHO_mock_data_1.csv`` — pyCrossVA's mock WHO 2012 questionnaire export. Only its header
  is used: the question columns, in order.

How the table is read follows InterVA4's own R code (``R/InterVA.R`` at the same commit):

* It is a 246 x 81 character matrix. Row 0 holds the cause priors; rows 1-245 are the 245
  indicators, in input order.
* Columns 0-12 describe the indicator: code, short name, description, eight "don't ask"
  indicators, one "ask if" indicator, and a general occurrence grade.
* Columns 13-15 are pregnancy states, 16-75 the 60 causes, and 76-80 circumstances of death.
* Entries are letter grades, converted with InterVA's own table (:data:`GRADES`).
* The HIV and malaria settings replace three priors (:meth:`Probbase.prior`).
"""

from __future__ import annotations

import csv
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from va.synth.provenance import sha256_file

DEFAULT_CACHE = Path(os.environ.get("VA_CACHE_DIR") or Path.home() / ".cache" / "va" / "inputs")

#: InterVA-4's conversion of letter grades to probabilities (R/InterVA.R).
GRADES: dict[str, float] = {
    "I": 1.0,
    "A+": 0.8,
    "A": 0.5,
    "A-": 0.2,
    "B+": 0.1,
    "B": 0.05,
    "B-": 0.02,
    "B -": 0.02,
    "C+": 0.01,
    "C": 0.005,
    "C-": 0.002,
    "D+": 0.001,
    "D": 0.0005,
    "D-": 0.0001,
    "E": 0.00001,
    "N": 0.0,
    "": 0.0,
}

#: InterVA-4's prior overrides for the HIV setting (``B_HIVAIDS``).
HIV_PRIOR = {"h": 0.05, "l": 0.005, "v": 0.00001}
#: InterVA-4's prior overrides for the malaria setting (``B_MALAR``, ``B_SICKLE``).
MALARIA_PRIOR = {"h": (0.05, 0.05), "l": (0.005, 0.00001), "v": (0.00001, 0.00001)}

PROBBASE_SHAPE = (246, 81)
PREGNANCY_COLUMNS = range(13, 16)
CAUSE_COLUMNS = range(16, 76)

#: Spellings that differ between probbase3 and the pyCrossVA mapping for the same indicator.
KNOWN_ALIASES = {"sk_les": "SKIN_LES"}


class InputError(RuntimeError):
    """A pinned input is missing, altered, or not what its parser expects."""


@dataclass(frozen=True)
class PinnedArtifact:
    name: str
    repository: str
    commit: str
    path: str
    sha256: str
    size: int
    license: str

    @property
    def url(self) -> str:
        return f"https://raw.githubusercontent.com/{self.repository}/{self.commit}/{self.path}"

    @property
    def filename(self) -> str:
        repo = self.repository.split("/")[-1]
        return f"{repo}-{self.commit[:7]}-{Path(self.path).name}"

    def cached_path(self, cache_dir: str | Path | None = None) -> Path:
        return Path(cache_dir or DEFAULT_CACHE) / self.filename


PROBBASE3 = PinnedArtifact(
    name="InterVA-4.03 conditional probability table (probbase3)",
    repository="verbal-autopsy-software/InterVA4",
    commit="4de267ace80eb2a8abd99b29fd2b7f72ef6bc741",
    path="data/probbase3.rda",
    sha256="4f77666e9c71007c8c95048cb2b4007844260e3ba55fe068c3598999d6829beb",
    size=14877,
    license="GPL-3",
)

WHO2012_MAPPING = PinnedArtifact(
    name="pyCrossVA WHO 2012 to InterVA-4 indicator mapping",
    repository="verbal-autopsy-software/pyCrossVA",
    commit="63f5afcd918a0ddc7defde88f66bdb2e8a81a150",
    path="pycrossva/resources/mapping_configuration_files/2012WHO_to_InterVA4.csv",
    sha256="ca4cd2d578bbb0f58b3a642ad9510739d716c1442bb892b882da36a86b0fcc88",
    size=36352,
    license="GPL-3.0",
)

WHO2012_MOCK_EXPORT = PinnedArtifact(
    name="pyCrossVA mock WHO 2012 questionnaire export (column set)",
    repository="verbal-autopsy-software/pyCrossVA",
    commit="63f5afcd918a0ddc7defde88f66bdb2e8a81a150",
    path="pycrossva/resources/sample_data/2012WHO_mock_data_1.csv",
    sha256="9fc3c42b2082b68e0f0c55969c000e2313202ceb21e23fa180e6179cbf0de45b",
    size=5059,
    license="GPL-3.0",
)


def ensure_artifact(
    artifact: PinnedArtifact, cache_dir: str | Path | None = None, *, download: bool = True
) -> Path:
    """Return the cached, verified path of ``artifact``, downloading it first if allowed."""
    path = artifact.cached_path(cache_dir)
    if not path.exists():
        if not download:
            raise InputError(
                f"{artifact.name} is not cached at {path}. Allow the download, or place the "
                f"file from {artifact.url} there."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with (
            urllib.request.urlopen(artifact.url, timeout=60) as response,  # noqa: S310
            tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp,
        ):
            shutil.copyfileobj(response, tmp)
        tmp_path = Path(tmp.name)
        if sha256_file(tmp_path) != artifact.sha256:
            tmp_path.unlink(missing_ok=True)
            raise InputError(
                f"downloaded {artifact.url} does not match the pinned SHA-256; refusing it"
            )
        tmp_path.replace(path)
    actual = sha256_file(path)
    if actual != artifact.sha256:
        raise InputError(
            f"{path} has SHA-256 {actual}, but {artifact.repository}@{artifact.commit[:7]} is "
            f"pinned to {artifact.sha256}. Delete the file and fetch it again."
        )
    return path


def grade_probability(grade: str) -> float:
    """Convert one InterVA-4 letter grade to its probability."""
    key = str(grade).strip()
    if key not in GRADES:
        raise InputError(f"unknown InterVA-4 grade {grade!r}")
    return GRADES[key]


@dataclass(frozen=True)
class Indicator:
    """One of the 245 WHO 2012 indicators, in InterVA-4 input order."""

    #: 1-based position in InterVA-4 input (after the ID column).
    position: int
    #: The input column name, as pyCrossVA and openVA write it (e.g. ``SKIN_LES``).
    name: str
    #: The name probbase3 uses (e.g. ``sk_les``); skip rules refer to these.
    probbase_name: str
    description: str
    question: str
    dont_ask: tuple[str, ...]
    ask_if: str | None


@dataclass(frozen=True, eq=False)
class Probbase:
    """InterVA-4.03's table, parsed."""

    indicators: tuple[Indicator, ...]
    cause_codes: tuple[str, ...]
    prior_grades: dict[str, str]
    grades: dict[str, tuple[str, ...]]
    probability_table: dict[str, np.ndarray] = field(repr=False)

    def index(self) -> dict[str, int]:
        return {ind.probbase_name: i for i, ind in enumerate(self.indicators)}

    def prior(self, code: str, *, hiv: str = "h", malaria: str = "h") -> float:
        """A cause's prior, with InterVA-4's HIV and malaria overrides applied."""
        if hiv not in HIV_PRIOR or malaria not in MALARIA_PRIOR:
            raise InputError("hiv and malaria must each be 'h', 'l' or 'v'")
        if code not in self.prior_grades:
            raise InputError(f"unknown InterVA-4 cause code {code!r}")
        if code == "B_HIVAIDS":
            return HIV_PRIOR[hiv]
        if code == "B_MALAR":
            return MALARIA_PRIOR[malaria][0]
        if code == "B_SICKLE":
            return MALARIA_PRIOR[malaria][1]
        return grade_probability(self.prior_grades[code])


def load_probbase(rda_path: str | Path, mapping_path: str | Path) -> Probbase:
    """Parse probbase3 and align it with pyCrossVA's indicator names, refusing any mismatch."""
    try:
        import rdata
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise InputError(
            "reading probbase3.rda needs the 'rdata' package: pip install 'va[synth]'"
        ) from exc

    parsed = rdata.parser.parse_file(Path(rda_path))
    columns = _dimnames_columns(parsed.object.value[0])
    flat = np.asarray(rdata.conversion.convert(parsed)["probbase3"])
    if flat.size != PROBBASE_SHAPE[0] * PROBBASE_SHAPE[1] or len(columns) != PROBBASE_SHAPE[1]:
        raise InputError(
            f"probbase3 is not {PROBBASE_SHAPE}: {flat.size} values, {len(columns)} columns"
        )
    table = flat.reshape(PROBBASE_SHAPE, order="F")
    cell = np.vectorize(lambda v: str(v).strip())(table)
    codes = [c.split(".")[0] for c in columns]

    if cell[0, 1] != "expected":
        raise InputError("probbase3 row 0 is not the prior row; the layout is not as expected")
    if [codes[j] for j in PREGNANCY_COLUMNS] != ["A_NRP", "A_PEND_6W", "A_PREG"]:
        raise InputError(f"unexpected pregnancy columns {[codes[j] for j in PREGNANCY_COLUMNS]}")
    cause_codes = tuple(codes[j] for j in CAUSE_COLUMNS)
    if len(cause_codes) != 60 or not all(c.startswith("B_") for c in cause_codes):
        raise InputError("columns 16-75 of probbase3 are not the 60 InterVA-4 causes")

    with Path(mapping_path).open(encoding="utf-8-sig", newline="") as fh:
        mapping = list(csv.DictReader(fh))
    if len(mapping) != 245:
        raise InputError(f"the WHO 2012 mapping has {len(mapping)} indicators, not 245")

    indicators = []
    for i, row in enumerate(mapping):
        pb_name = cell[i + 1, 1]
        out_name = row["New Column Name"].strip()
        if pb_name.lower() != out_name.lower() and KNOWN_ALIASES.get(pb_name) != out_name:
            raise InputError(
                f"indicator {i + 1}: probbase3 says {pb_name!r}, the mapping says {out_name!r}"
            )
        indicators.append(
            Indicator(
                position=i + 1,
                name=out_name,
                probbase_name=pb_name,
                description=cell[i + 1, 2],
                question=row["New Column Documentation"].strip(),
                dont_ask=tuple(x for x in cell[i + 1, 3:11] if x),
                ask_if=cell[i + 1, 11] or None,
            )
        )

    grades = {codes[j]: tuple(cell[1:, j]) for j in CAUSE_COLUMNS}
    return Probbase(
        indicators=tuple(indicators),
        cause_codes=cause_codes,
        prior_grades={codes[j]: cell[0, j] for j in CAUSE_COLUMNS},
        grades=grades,
        probability_table={
            code: np.array([grade_probability(g) for g in gs]) for code, gs in grades.items()
        },
    )


def _dimnames_columns(obj: Any) -> list[str]:
    """Read column names from an R matrix's ``dimnames`` attribute, which rdata drops."""
    node = obj.attributes
    while node is not None and node.info.type.name == "LIST":
        tag = getattr(node.tag, "value", None)
        raw = getattr(tag, "value", None)
        name = raw.decode() if isinstance(raw, bytes | bytearray) else None
        if name == "dimnames":
            return [c.value.decode() for c in node.value[0].value[1].value]
        node = node.value[1] if len(node.value) > 1 else None
    raise InputError("probbase3.rda has no dimnames, so its columns cannot be identified")
