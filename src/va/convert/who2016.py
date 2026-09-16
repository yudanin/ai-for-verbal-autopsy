"""WHO 2012 answers to WHO 2016 indicators: the input InterVA-5 (P1) and InSilicoVA (P2) read.

The data file holds the WHO 2012 questionnaire's answers (:mod:`va.ingest`). ``codeVA`` refuses
WHO 2012 input for InterVA-5, and the anchor study ran InterVA-5 and InSilicoVA on the same
WHO 2016 indicators. This module writes those indicators: one row per record, ``ID`` and InterVA-5's
353 indicators, coded ``y`` (present), ``n`` (absent) or ``.`` (missing).

**The rules are pyCrossVA's** ``2012WHO_to_InterVA5.csv``, pinned to one commit and read from the
cache outside the repository, because pyCrossVA is GPL-licensed (:mod:`va.synth.inputs`). The
conversion follows pyCrossVA's ``CrossVA.process`` at that commit:

* ``dk``, ``ref`` and an empty answer (not asked) are NA.
* A rule ``eq yes`` gives 1 when the answer is ``yes``, 0 for any other answer, NA for NA.
* A prerequisite is the value of an earlier indicator. The rule gives 0 when the answer or the
  prerequisite is 0, NA when either is NA, and 1 otherwise.
* Several rules for one indicator combine as "any": 1 if one gives 1, else 0 if one gives 0,
  else NA.
* An indicator with no WHO 2012 source stays NA. There are 107 of the 353.

**NA is written as missing (``.``), never as absent (``n``).** InSilicoVA treats a missing
indicator differently from an absent one, and removes an indicator that is missing in every
record. Writing the 107 unsourced indicators as ``n`` would tell it 107 symptoms were asked about
and denied. InterVA-5 reads missing and absent alike, so the same file serves both engines. An
empty cell is never written: openVA turns empty cells into ``n`` before InterVA-5 runs.

**Column order is InterVA-5's, read from InterVA-5 itself.** ``InterVA5()`` checks input columns by
position and, on a mismatch, only warns and renames them, so a column in the wrong place would
silently be read as a different symptom. The order comes from the package's own sample input,
``RandomVA5``, pinned the same way. One name differs between pyCrossVA and InterVA-5: ``i183o`` is
written as ``i183a``, the rename InterVA-5 and InSilicoVA apply themselves.

The output is record-level data and is written outside the repository (DATA_POLICY.md), with a
``.meta.yaml`` that records the inputs' hashes and aggregate counts only.
"""

from __future__ import annotations

import csv
import datetime as dt
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from va.ingest import ANSWER_VALUES, Dataset
from va.paths import refuse_inside_repository
from va.synth.inputs import PinnedArtifact, ensure_artifact
from va.synth.provenance import sha256_file

#: Bumped whenever the conversion or the output format changes.
CONVERTER_VERSION = "1.0.0"
OUTPUT_FORMAT = "va-who2016-indicators-1"

PRESENT = "y"
ABSENT = "n"
MISSING = "."
#: WHO 2012 answers pyCrossVA reads as NA: don't know, refused, and not asked.
NA_ANSWERS = frozenset({"dk", "ref", ""})
#: The only rule the WHO 2012 mapping uses: the indicator is present when the answer is this.
CONDITION = "yes"

ID_COLUMN = "ID"
N_INDICATORS = 353
#: ``InterVA5()`` refuses input whose last column is not this indicator.
LAST_INDICATOR = "i459o"
#: pyCrossVA's name for an indicator, and InterVA-5's (``R/InterVA5.R`` renames it the same way).
INDICATOR_ALIASES = {"i183o": "i183a"}

#: Written beside the data file unless ``--out`` says otherwise.
DEFAULT_FILENAME = "who2016_indicators.csv"
META_SUFFIX = ".meta.yaml"

_MAPPING_COLUMNS = (
    "New Column Name",
    "Source Column ID",
    "Relationship",
    "Condition",
    "Prerequisite",
)

WHO2012_TO_INTERVA5 = PinnedArtifact(
    name="pyCrossVA WHO 2012 to InterVA-5 indicator mapping",
    repository="verbal-autopsy-software/pyCrossVA",
    commit="63f5afcd918a0ddc7defde88f66bdb2e8a81a150",
    path="pycrossva/resources/mapping_configuration_files/2012WHO_to_InterVA5.csv",
    sha256="24ec93aa6212ec6764bde31c6878a8568c7078e32fb445e11678874ad1f1cdee",
    size=49398,
    license="GPL-3.0",
)

INTERVA5_SAMPLE = PinnedArtifact(
    name="InterVA-5 sample input RandomVA5 (indicator column order)",
    repository="verbal-autopsy-software/InterVA5",
    commit="d984367fc9e4b4737cb66d8ac47d2c9bbc92f9c8",
    path="InterVA5_1.0/data/RandomVA5.rda",
    sha256="62e3ab03eb7be143182d7642acb7d603db5936c767474e97b64f5862f4da6909",
    size=15528,
    license="GPL-3",
)


class ConvertError(ValueError):
    """The mapping, the indicator order or the data cannot be converted as this module requires."""


@dataclass(frozen=True)
class Rule:
    """One row of the mapping. ``question`` is ``None`` for an indicator with no WHO 2012 source."""

    indicator: str
    question: str | None
    prerequisite: str | None


@dataclass(frozen=True)
class Who2016Mapping:
    """The mapping's rules, in mapping order, and InterVA-5's indicator order."""

    rules: tuple[Rule, ...]
    order: tuple[str, ...]

    @property
    def questions(self) -> tuple[str, ...]:
        """The WHO 2012 questions the rules read, sorted."""
        return tuple(sorted({r.question for r in self.rules if r.question is not None}))

    @property
    def sourced(self) -> frozenset[str]:
        """Indicators with at least one WHO 2012 source."""
        return frozenset(r.indicator for r in self.rules if r.question is not None)

    @property
    def unsourced(self) -> tuple[str, ...]:
        """Indicators with no WHO 2012 source, in InterVA-5 order. Always missing."""
        return tuple(i for i in self.order if i not in self.sourced)


@dataclass(frozen=True)
class Who2016Table:
    """Converted records: one row of codes per record, columns in InterVA-5 order."""

    record_ids: tuple[str, ...]
    indicators: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def value_counts(self) -> dict[str, int]:
        counts = Counter(code for row in self.rows for code in row)
        return {code: counts.get(code, 0) for code in (PRESENT, ABSENT, MISSING)}

    def always_missing(self) -> tuple[str, ...]:
        """Indicators missing in every record, in InterVA-5 order. InSilicoVA drops these."""
        return tuple(
            name
            for j, name in enumerate(self.indicators)
            if all(row[j] == MISSING for row in self.rows)
        )


def read_rules(path: str | Path) -> tuple[Rule, ...]:
    """Read pyCrossVA's WHO 2012 to InterVA-5 mapping, refusing a rule this module can't follow."""
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in _MAPPING_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ConvertError(f"{Path(path).name} lacks column(s) {missing}")
        raw = list(reader)

    rules: list[Rule] = []
    defined: set[str] = set()
    for line, row in enumerate(raw, start=2):
        name = row["New Column Name"].strip()
        indicator = INDICATOR_ALIASES.get(name, name)
        question = row["Source Column ID"].strip() or None
        relationship = row["Relationship"].strip()
        condition = row["Condition"].strip()
        prerequisite = row["Prerequisite"].strip() or None
        if prerequisite is not None:
            prerequisite = INDICATOR_ALIASES.get(prerequisite, prerequisite)
        if not indicator:
            raise ConvertError(f"line {line}: a rule has no indicator name")
        if question is None:
            if relationship or condition or prerequisite:
                raise ConvertError(
                    f"line {line}: {indicator} has no source question but has a relationship, "
                    "condition or prerequisite"
                )
        elif (relationship, condition) != ("eq", CONDITION):
            raise ConvertError(
                f"line {line}: {indicator}: only 'eq {CONDITION}' rules are supported, got "
                f"{relationship!r} {condition!r}"
            )
        if prerequisite is not None and prerequisite not in defined:
            raise ConvertError(
                f"line {line}: {indicator}'s prerequisite {prerequisite!r} is not an earlier "
                "indicator, so its value would not be known when the rule is applied"
            )
        rules.append(Rule(indicator=indicator, question=question, prerequisite=prerequisite))
        defined.add(indicator)
    if not rules:
        raise ConvertError(f"{Path(path).name} has no rules")
    return tuple(rules)


def read_interva5_order(rda_path: str | Path) -> tuple[str, ...]:
    """InterVA-5's input columns after ``ID``, in order, from its ``RandomVA5`` sample data."""
    try:
        import rdata
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ConvertError(
            "reading InterVA-5's RandomVA5.rda needs the 'rdata' package: uv sync --extra openva"
        ) from exc

    converted = rdata.conversion.convert(rdata.parser.parse_file(Path(rda_path)))
    if "RandomVA5" not in converted:
        raise ConvertError(f"{Path(rda_path).name} does not hold RandomVA5")
    columns = [str(c) for c in converted["RandomVA5"].columns]
    if not columns or columns[0] != ID_COLUMN:
        raise ConvertError(f"RandomVA5's first column is not {ID_COLUMN!r}")
    return tuple(columns[1:])


def build_mapping(rules: Sequence[Rule], order: Sequence[str]) -> Who2016Mapping:
    """Join the rules to InterVA-5's order, refusing any difference in the indicators they name."""
    order = tuple(order)
    repeated = sorted(name for name, n in Counter(order).items() if n > 1)
    if repeated:
        raise ConvertError(f"InterVA-5's indicator order repeats {repeated[:5]}")
    in_rules = {r.indicator for r in rules}
    only_rules = sorted(in_rules - set(order))
    only_order = sorted(set(order) - in_rules)
    if only_rules or only_order:
        raise ConvertError(
            "the mapping and InterVA-5 disagree on the indicators: "
            f"{len(only_rules)} only in the mapping {only_rules[:5]}, "
            f"{len(only_order)} only in InterVA-5 {only_order[:5]}"
        )
    return Who2016Mapping(rules=tuple(rules), order=order)


def check_interva5_shape(mapping: Who2016Mapping) -> None:
    """The checks ``InterVA5()`` applies to its input columns, applied before writing a file."""
    if len(mapping.order) != N_INDICATORS:
        raise ConvertError(
            f"InterVA-5 reads {N_INDICATORS} indicators, but the order has {len(mapping.order)}"
        )
    if mapping.order[-1] != LAST_INDICATOR:
        raise ConvertError(f"InterVA-5's last indicator must be {LAST_INDICATOR!r}")


def load_mapping(cache_dir: str | Path | None = None, *, download: bool = True) -> Who2016Mapping:
    """The pinned mapping and indicator order, fetched into the cache if allowed and verified."""
    rules = read_rules(ensure_artifact(WHO2012_TO_INTERVA5, cache_dir, download=download))
    order = read_interva5_order(ensure_artifact(INTERVA5_SAMPLE, cache_dir, download=download))
    mapping = build_mapping(rules, order)
    check_interva5_shape(mapping)
    return mapping


def convert_answers(answers: Mapping[str, str], mapping: Who2016Mapping) -> tuple[str, ...]:
    """One record's WHO 2012 answers as WHO 2016 indicator codes, in InterVA-5 order."""
    value: dict[str, int | None] = {}
    for rule in mapping.rules:
        if rule.question is None:
            continue
        if rule.question not in answers:
            raise ConvertError(f"no answer for {rule.question}, needed by {rule.indicator}")
        answer = answers[rule.question]
        if answer not in ANSWER_VALUES:
            raise ConvertError(
                f"{rule.question} = {answer!r} is not WHO 2012 export coding (yes, no, dk, ref or "
                "empty)"
            )
        condition = None if answer in NA_ANSWERS else int(answer == CONDITION)
        prerequisite = 1 if rule.prerequisite is None else value.get(rule.prerequisite)
        if condition == 0 or prerequisite == 0:
            new: int | None = 0
        elif condition is None or prerequisite is None:
            new = None
        else:
            new = 1
        old = value.get(rule.indicator)
        value[rule.indicator] = new if old is None else (old if new is None else max(old, new))
    return tuple(_code(value.get(name)) for name in mapping.order)


def convert_dataset(dataset: Dataset, mapping: Who2016Mapping) -> Who2016Table:
    """Convert every record, refusing a data file without a question the rules read."""
    position = {q: i for i, q in enumerate(dataset.questions)}
    absent = [q for q in mapping.questions if q not in position]
    if absent:
        raise ConvertError(
            f"the data file lacks {len(absent)} WHO 2012 question(s) the mapping reads: "
            f"{absent[:10]}"
        )
    rows = tuple(
        convert_answers({q: record.answers[position[q]] for q in mapping.questions}, mapping)
        for record in dataset.records
    )
    return Who2016Table(record_ids=dataset.record_ids, indicators=mapping.order, rows=rows)


def meta_path_for(csv_path: str | Path) -> Path:
    path = Path(csv_path)
    return path.with_name(path.stem + META_SUFFIX)


def write_who2016(
    table: Who2016Table,
    out: str | Path,
    *,
    mapping: Who2016Mapping,
    source: str | Path,
    out_of_scope: int = 0,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Write the indicator file and its ``.meta.yaml`` outside the repository; return both."""
    csv_path = refuse_inside_repository(out, "A WHO 2016 indicator file")
    meta_path = meta_path_for(csv_path)
    if not overwrite and (csv_path.exists() or meta_path.exists()):
        raise ConvertError(f"{csv_path} already exists; pass overwrite to replace it")
    if not table.rows:
        raise ConvertError("there are no records to write")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow((ID_COLUMN, *table.indicators))
        for record_id, row in zip(table.record_ids, table.rows, strict=True):
            writer.writerow((record_id, *row))

    always_missing = table.always_missing()
    unsourced = set(mapping.unsourced)
    meta: dict[str, Any] = {
        "format": OUTPUT_FORMAT,
        "converter_version": CONVERTER_VERSION,
        "created_at": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
        "verified": False,
        "verification_note": (
            "pyCrossVA's mapping has not been confirmed to be the conversion the anchor study "
            "used. Confirm with RHSP before any confirmatory run."
        ),
        "source": {"file": Path(source).name, "sha256": sha256_file(source)},
        "records": {"converted": len(table.rows), "out_of_scope_dropped": out_of_scope},
        "mapping": _artifact(WHO2012_TO_INTERVA5),
        "indicator_order": _artifact(INTERVA5_SAMPLE),
        "coding": {
            "present": PRESENT,
            "absent": ABSENT,
            "missing": MISSING,
            "answers_read_as_missing": sorted(a if a else "(empty: not asked)" for a in NA_ANSWERS),
        },
        "aliases": dict(INDICATOR_ALIASES),
        "indicators": {
            "total": len(mapping.order),
            "with_who2012_source": len(mapping.sourced),
            "without_source": len(unsourced),
            "questions_read": len(mapping.questions),
        },
        "unsourced_indicators": list(mapping.unsourced),
        "sourced_but_missing_in_every_record": [i for i in always_missing if i not in unsourced],
        "value_counts": table.value_counts(),
        "output": {
            "file": csv_path.name,
            "sha256": sha256_file(csv_path),
            "columns": 1 + len(table.indicators),
        },
    }
    with meta_path.open("w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(meta, fh, sort_keys=False, allow_unicode=True)
    return csv_path, meta_path


def _code(value: int | None) -> str:
    if value is None:
        return MISSING
    return PRESENT if value == 1 else ABSENT


def _artifact(artifact: PinnedArtifact) -> dict[str, str]:
    return {
        "name": artifact.name,
        "repository": artifact.repository,
        "commit": artifact.commit,
        "path": artifact.path,
        "sha256": artifact.sha256,
        "license": artifact.license,
    }
