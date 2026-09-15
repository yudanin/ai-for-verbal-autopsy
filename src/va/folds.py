"""Fold construction: cause-stratified, group-aware, generated once, hashed.

The fold file is the artifact that makes A6 − A3 a *paired* difference. Every arm scores
the same records under the same partition, and every pipeline card cites the same hash, so
the difference between two arms has a confidence interval instead of being two unrelated
numbers. Regenerating folds mid-study silently breaks that, which is why this runs once and
the result is written to disk rather than recomputed per run.

Three properties are load-bearing:

* **Grouped.** Duplicate and near-duplicate records share a ``group`` and always land in
  the same fold. A near-duplicate split across the boundary lets a model see a record's twin
  during training and score its sibling at test — leakage that no metric would reveal.
* **Stratified.** Causes are spread across folds as evenly as the counts allow. With the
  35-cause study list and at most 876 labels, unstratified folds would leave whole causes
  absent from some folds, making per-cause rates undefined there. (The shipped
  ``phmrc_adult_gs34`` space is a different, 34-cause list for the PHMRC stand-in data.)
* **Nested.** Inner folds are written into the file, not regenerated at run time. An inner
  split that is not in the hashed artifact is not reproducible.

**On the stratum column.** Folds are stratified by cause, so the stratum *is* the cause.
The stratum is written as an integer code, and the code-to-cause map is written only for a
public label space. The code is a pseudonym, not a protection: it is the cause's position
among the causes that occur in the data, sorted by name, so anyone who knows or can guess
that list can reverse it. What protects private data is that its fold file never enters the
repository — the data guard allows a committed fold file only when its meta file names a
label space in :data:`PUBLIC_LABEL_SPACES`, and :func:`validate_folds` checks the stratum
names against the label space a scheme declares. DATA_POLICY.md lists the guard's full rule and
every stratum-name rule.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import yaml

from va.labels import get_label_space

#: Written into the meta file and hashed, so a reader knows how to interpret the columns and the
#: hash. Any change to the columns or to the hash payload needs a new version. Version 2: rows are
#: hashed in sorted record-id order.
FOLD_FILE_VERSION = 2

#: Value used in the inner-fold columns for a record that is the test set for that outer
#: fold, or is in the sequestered holdout. Empty in the CSV.
NOT_APPLICABLE = -1

#: Label spaces whose fold files may be committed, and the only ones ``public_strata=True``
#: accepts. Must equal ``PUBLIC_LABEL_SPACES`` in scripts/check-no-data.sh, which enforces it
#: at commit time; tests/test_data_guard.py checks the two agree.
PUBLIC_LABEL_SPACES = frozenset({"phmrc_adult_gs34"})

#: The top-level keys of a meta file: what :func:`write_folds` writes, and all
#: :func:`read_folds` accepts. Must equal ``META_KEYS`` in scripts/check-no-data.sh;
#: tests/test_data_guard.py checks the two agree.
META_KEYS = frozenset(
    {
        "version",
        "hash",
        "n_records",
        "n_holdout",
        "config",
        "thin_strata",
        "holdout_missing_strata",
        "mixed_groups",
        "stratum_names",
        "stratum_names_note",
    }
)


class FoldError(ValueError):
    """A fold scheme was requested or read back in a way that would not be honest."""


@dataclass(frozen=True)
class FoldConfig:
    """The knobs. All of them travel into the hash, so a changed knob is a changed scheme.

    Attributes:
        n_outer: outer folds. H1 and H5 are decided on their pooled predictions (HARNESS.md §2).
        n_inner: inner folds within each outer training partition, for tuning and selection.
        holdout_fraction: share of records sequestered before any folds are cut. Touched
            once, after the analysis plan locks.
        seed: everything random here derives from this. Non-negative.
        public_strata: whether the stratum-to-cause map may be written to the meta file.
            Allowed only for a label space in :data:`PUBLIC_LABEL_SPACES`.
        label_space: the id of the label space the strata come from. It is written to the
            meta file, where the data guard reads it: a fold file may be committed only when
            this names a public label space. ``None`` means the file may not be committed.
    """

    n_outer: int = 5
    n_inner: int = 5
    holdout_fraction: float = 0.2
    seed: int = 0
    public_strata: bool = False
    label_space: str | None = None

    def __post_init__(self) -> None:
        # Types first: a meta file edited to `n_outer: 5.0` must be refused here, not fail
        # later as a TypeError deep inside fold construction.
        for name in ("n_outer", "n_inner", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise FoldError(f"{name} must be an integer, got {value!r}")
        if isinstance(self.holdout_fraction, bool) or not isinstance(self.holdout_fraction, Real):
            raise FoldError(f"holdout_fraction must be a number, got {self.holdout_fraction!r}")
        if not isinstance(self.public_strata, bool):
            raise FoldError(f"public_strata must be true or false, got {self.public_strata!r}")
        if self.label_space is not None and not isinstance(self.label_space, str):
            raise FoldError(f"label_space must be a label-space id, got {self.label_space!r}")
        if self.n_outer < 2:
            raise FoldError(f"n_outer must be at least 2, got {self.n_outer}")
        if self.n_inner < 2:
            raise FoldError(f"n_inner must be at least 2, got {self.n_inner}")
        if not 0.0 <= self.holdout_fraction < 1.0:
            raise FoldError(f"holdout_fraction must lie in [0, 1), got {self.holdout_fraction}")
        if self.seed < 0:
            raise FoldError(f"seed must be non-negative, got {self.seed}")
        if self.public_strata and self.label_space not in PUBLIC_LABEL_SPACES:
            raise FoldError(
                "public_strata=True writes the stratum-to-cause map, which is allowed only for "
                f"a public label space {sorted(PUBLIC_LABEL_SPACES)}; got "
                f"label_space={self.label_space!r}"
            )

    def as_dict(self) -> dict[str, object]:
        return {
            "n_outer": int(self.n_outer),
            "n_inner": int(self.n_inner),
            "holdout_fraction": float(self.holdout_fraction),
            "seed": int(self.seed),
            "public_strata": self.public_strata,
            "label_space": self.label_space,
        }


@dataclass(frozen=True)
class Row:
    """One record's place in the scheme."""

    record_id: str
    group: str
    stratum_code: int
    holdout: bool
    outer: int
    #: ``inner[o]`` is the inner fold this record sits in when outer fold ``o`` is the test
    #: set, or :data:`NOT_APPLICABLE` when the record is itself in outer fold ``o`` or in
    #: the holdout.
    inner: tuple[int, ...]


@dataclass(frozen=True)
class FoldAssignment:
    """A complete, hashed fold scheme."""

    rows: tuple[Row, ...]
    config: FoldConfig
    stratum_names: tuple[str, ...] = field(default=())
    #: Groups whose members disagreed on stratum. Each was placed by majority; they are
    #: listed so a data-quality problem is reported rather than quietly resolved.
    mixed_groups: tuple[str, ...] = field(default=())

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def hash(self) -> str:
        """Stable hash over the assignment, the config, the stratum names and the mixed groups.
        Cited by every pipeline card. Rows are hashed in sorted record-id order, so the same
        assignment has the same hash whatever order its records were passed in.

        The meta file's derived counts (``n_records``, ``n_holdout``, ``thin_strata``,
        ``holdout_missing_strata``) are not hashed; :func:`read_folds` recomputes them and
        refuses a meta file that records a different value."""
        payload = {
            "version": FOLD_FILE_VERSION,
            "config": self.config.as_dict(),
            "stratum_names": list(self.stratum_names),
            "mixed_groups": list(self.mixed_groups),
            "rows": [
                [r.record_id, r.group, r.stratum_code, r.holdout, r.outer, list(r.inner)]
                for r in sorted(self.rows, key=lambda row: row.record_id)
            ],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    @property
    def holdout_ids(self) -> tuple[str, ...]:
        return tuple(r.record_id for r in self.rows if r.holdout)

    def outer_test(self, outer: int) -> tuple[str, ...]:
        """Record ids held out by outer fold ``outer``. Never includes the holdout."""
        self._check_outer(outer)
        return tuple(r.record_id for r in self.rows if not r.holdout and r.outer == outer)

    def outer_train(self, outer: int) -> tuple[str, ...]:
        """Record ids available for training when outer fold ``outer`` is the test set."""
        self._check_outer(outer)
        return tuple(r.record_id for r in self.rows if not r.holdout and r.outer != outer)

    def inner_test(self, outer: int, inner: int) -> tuple[str, ...]:
        """Record ids held out by inner fold ``inner``, within outer fold ``outer``."""
        self._check_outer(outer)
        if not 0 <= inner < self.config.n_inner:
            raise FoldError(f"inner fold {inner} outside 0..{self.config.n_inner - 1}")
        return tuple(
            r.record_id
            for r in self.rows
            if not r.holdout and r.outer != outer and r.inner[outer] == inner
        )

    def inner_train(self, outer: int, inner: int) -> tuple[str, ...]:
        """Record ids available for fitting within inner fold ``inner`` of outer ``outer``."""
        self._check_outer(outer)
        return tuple(
            r.record_id
            for r in self.rows
            if not r.holdout and r.outer != outer and r.inner[outer] != inner
        )

    def stratum_counts(self) -> dict[int, Counter[int]]:
        """Per stratum, how many records fall in each outer fold. The stratification check."""
        counts: dict[int, Counter[int]] = defaultdict(Counter)
        for row in self.rows:
            if row.holdout:
                continue
            counts[row.stratum_code][row.outer] += 1
        return dict(counts)

    def thin_strata(self, minimum: int = 1) -> dict[int, list[int]]:
        """Strata that are missing from, or thin in, some outer fold.

        With rare causes this is expected, not a bug. It is returned so it can be reported
        rather than discovered when a per-cause rate turns out to be undefined.
        """
        thin: dict[int, list[int]] = {}
        for stratum, per_fold in self.stratum_counts().items():
            short = [o for o in range(self.config.n_outer) if per_fold.get(o, 0) < minimum]
            if short:
                thin[stratum] = short
        return thin

    def holdout_counts(self) -> Counter[int]:
        """How many holdout records each stratum has."""
        return Counter(row.stratum_code for row in self.rows if row.holdout)

    def strata_missing_from_holdout(self) -> list[int]:
        """Strata with records in the scheme but none in the holdout.

        The holdout is taken per stratum with rounding, so a cause with one or two records
        gets no holdout record, and its holdout rate is undefined. Empty when no holdout was
        requested.
        """
        if self.config.holdout_fraction == 0:
            return []
        held = self.holdout_counts()
        return sorted({row.stratum_code for row in self.rows} - set(held))

    def _check_outer(self, outer: int) -> None:
        if not 0 <= outer < self.config.n_outer:
            raise FoldError(f"outer fold {outer} outside 0..{self.config.n_outer - 1}")


def build_folds(
    record_ids: Sequence[str],
    strata: Sequence[str],
    *,
    groups: Sequence[str] | None = None,
    config: FoldConfig | None = None,
) -> FoldAssignment:
    """Cut a fold scheme. Run once; write the result; cite its hash thereafter.

    Args:
        record_ids: unique record identifiers.
        strata: the value to stratify on, one per record — the cause, in practice.
        groups: duplicate/near-duplicate grouping, one per record. Records sharing a group
            always land in the same fold. Defaults to one group per record.
        config: see :class:`FoldConfig`.

    Returns:
        A :class:`FoldAssignment`. Groups are the atomic unit throughout, so fold sizes are
        balanced in groups; with mostly singleton groups that is also balance in records.
    """
    config = config or FoldConfig()
    ids = [str(r) for r in record_ids]
    if len(ids) != len(strata):
        raise FoldError(f"{len(ids)} record ids for {len(strata)} strata")
    if not ids:
        raise FoldError("no records to fold")
    duplicates = sorted(r for r, k in Counter(ids).items() if k > 1)
    if duplicates:
        raise FoldError(f"duplicate record ids: {duplicates[:5]}")

    group_of = [str(g) for g in groups] if groups is not None else list(ids)
    if len(group_of) != len(ids):
        raise FoldError(f"{len(group_of)} groups for {len(ids)} records")

    names = sorted({str(s) for s in strata})
    if config.label_space is not None:
        # The declared label space is what the data guard reads to decide whether this fold
        # file may be committed, so the strata must really be its causes.
        try:
            space = get_label_space(config.label_space)
        except (FileNotFoundError, ValueError) as exc:
            raise FoldError(f"label_space {config.label_space!r} cannot be loaded: {exc}") from exc
        unknown = [name for name in names if name not in space.causes]
        if unknown:
            raise FoldError(
                f"{len(unknown)} strata are not causes of label space {config.label_space!r}: "
                f"{unknown[:5]}. A scheme's declared label space must match its strata."
            )
    code_of_name = {name: i for i, name in enumerate(names)}
    stratum_code = [code_of_name[str(s)] for s in strata]

    members: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(group_of):
        members[g].append(i)

    # A group is one unit, so it needs one stratum. Mixed groups take the most common, and
    # ties break on the lower stratum code rather than on insertion order — the caller's
    # record order is exactly what _shuffled() sorts to keep out of the result. A group whose
    # members disagree on cause is a data-quality signal, so it is recorded and surfaced in
    # the coverage report and the meta file rather than silently resolved.
    group_stratum: dict[str, int] = {}
    mixed: list[str] = []
    for g, idx in members.items():
        counts = Counter(stratum_code[i] for i in idx)
        if len(counts) > 1:
            mixed.append(g)
        group_stratum[g] = min(counts, key=lambda code: (-counts[code], code))

    by_stratum: dict[int, list[str]] = defaultdict(list)
    for g, code in group_stratum.items():
        by_stratum[code].append(g)

    rng = np.random.default_rng(config.seed)

    holdout_groups: set[str] = set()
    outer_of_group: dict[str, int] = {}
    # Where the continuous deal starts. Seeded, so different seeds give different schemes.
    position = int(rng.integers(0, config.n_outer))
    for code in sorted(by_stratum):
        shuffled = _shuffled(by_stratum[code], rng)
        n_holdout = int(round(len(shuffled) * config.holdout_fraction))
        holdout_groups.update(shuffled[:n_holdout])
        # Deal the remainder round-robin, with the position carried ACROSS strata rather
        # than restarting (or taking a random offset) per stratum. Restarting makes fold 0
        # collect every stratum's first group; a per-stratum random offset fixes that on
        # average but lets two strata collide, which with few groups per stratum can leave a
        # fold empty. A continuous deal balances fold sizes exactly and cannot collide.
        for g in shuffled[n_holdout:]:
            outer_of_group[g] = position % config.n_outer
            position += 1

    inner_of_group: dict[str, list[int]] = {
        g: [NOT_APPLICABLE] * config.n_outer for g in group_stratum
    }
    for outer in range(config.n_outer):
        inner_rng = np.random.default_rng([config.seed, outer])
        inner_position = int(inner_rng.integers(0, config.n_inner))
        for code in sorted(by_stratum):
            trainable = [
                g
                for g in by_stratum[code]
                if g not in holdout_groups and outer_of_group[g] != outer
            ]
            for g in _shuffled(trainable, inner_rng):
                inner_of_group[g][outer] = inner_position % config.n_inner
                inner_position += 1

    rows = tuple(
        Row(
            record_id=ids[i],
            group=group_of[i],
            stratum_code=stratum_code[i],
            holdout=group_of[i] in holdout_groups,
            outer=outer_of_group.get(group_of[i], NOT_APPLICABLE),
            inner=tuple(inner_of_group[group_of[i]]),
        )
        for i in range(len(ids))
    )

    assignment = FoldAssignment(
        rows=rows,
        config=config,
        stratum_names=tuple(names) if config.public_strata else (),
        mixed_groups=tuple(sorted(mixed)),
    )
    validate_folds(assignment)
    return assignment


def validate_folds(assignment: FoldAssignment) -> FoldAssignment:
    """Check the invariants that make a fold scheme usable. Returns it, or raises."""
    seen: set[str] = set()
    # Group consistency is checked over the FULL placement, inner folds included. Checking
    # only (holdout, outer) would leave a twin free to sit in inner-train and inner-test of
    # the same split — leakage straight into model selection, which is where the comparator,
    # each A6 variant's configuration and P4.2's configuration are chosen.
    group_folds: dict[str, set[tuple[bool, int, tuple[int, ...]]]] = defaultdict(set)
    n_outer, n_inner = assignment.config.n_outer, assignment.config.n_inner
    for row in assignment.rows:
        if row.record_id in seen:
            raise FoldError(f"record {row.record_id!r} appears twice in the fold file")
        seen.add(row.record_id)
        group_folds[row.group].add((row.holdout, row.outer, row.inner))
        if len(row.inner) != n_outer:
            raise FoldError(
                f"record {row.record_id!r} has {len(row.inner)} inner entries for "
                f"{n_outer} outer folds"
            )
        if row.holdout:
            if row.outer != NOT_APPLICABLE:
                raise FoldError(f"holdout record {row.record_id!r} also carries an outer fold")
            if set(row.inner) != {NOT_APPLICABLE}:
                raise FoldError(
                    f"holdout record {row.record_id!r} carries inner assignments "
                    f"{row.inner}; the holdout takes no part in the inner loop"
                )
            continue
        if not 0 <= row.outer < n_outer:
            raise FoldError(
                f"record {row.record_id!r} has outer fold {row.outer}, outside 0..{n_outer - 1}"
            )
        for outer, inner in enumerate(row.inner):
            if outer == row.outer:
                if inner != NOT_APPLICABLE:
                    raise FoldError(
                        f"record {row.record_id!r} is in outer fold {row.outer} but also "
                        "carries an inner assignment for it — it cannot be both test and train"
                    )
                continue
            if not 0 <= inner < n_inner:
                raise FoldError(
                    f"record {row.record_id!r} has inner fold {inner} for outer fold {outer}, "
                    f"outside 0..{n_inner - 1}. A record with no inner assignment silently "
                    "drops out of every inner fold for that outer fold."
                )

    config = assignment.config
    if config.label_space is not None and assignment.stratum_names:
        # build_folds checks this too, but a scheme can be assembled or edited without it, and
        # the guard trusts the declared label space.
        try:
            space = get_label_space(config.label_space)
        except (FileNotFoundError, ValueError) as exc:
            raise FoldError(f"label_space {config.label_space!r} cannot be loaded: {exc}") from exc
        foreign = [name for name in assignment.stratum_names if name not in space.causes]
        if foreign:
            raise FoldError(
                f"{len(foreign)} stratum names are not causes of label space "
                f"{config.label_space!r}: {foreign[:5]}"
            )

    names = list(assignment.stratum_names)
    if names != sorted(set(names)):
        # A stratum code is a position in the sorted list of distinct names (build_folds), so
        # any other list would write a wrong code-to-cause map.
        raise FoldError(
            "stratum names must be distinct and sorted by name, because a stratum code is a "
            f"position in that list; got {names[:5]}"
        )

    codes = {row.stratum_code for row in assignment.rows}
    if any(code < 0 for code in codes):
        raise FoldError(f"negative stratum code(s) {sorted(c for c in codes if c < 0)[:5]}")
    if assignment.stratum_names:
        unmapped = sorted(c for c in codes if c >= len(assignment.stratum_names))
        if unmapped:
            raise FoldError(
                f"stratum code(s) {unmapped[:5]} have no entry in the "
                f"{len(assignment.stratum_names)}-name stratum map"
            )
        unused = [name for i, name in enumerate(assignment.stratum_names) if i not in codes]
        if unused:
            raise FoldError(
                f"stratum name(s) {unused[:5]} are used by no record. The names are exactly the "
                "causes that occur, so an extra name moves every later code onto the wrong cause."
            )

    split = {g: folds for g, folds in group_folds.items() if len(folds) > 1}
    if split:
        names = sorted(split)[:5]
        raise FoldError(
            f"group(s) {names} are split across folds. Duplicates must share a fold, or a "
            "model trains on a record's twin and is scored on its sibling."
        )

    # The mixed-group list is written to the meta file and hashed, so, like the stratum names, it
    # must be the one list the rows imply.
    group_codes: dict[str, set[int]] = defaultdict(set)
    for row in assignment.rows:
        group_codes[row.group].add(row.stratum_code)
    mixed = sorted(g for g, found in group_codes.items() if len(found) > 1)
    if list(assignment.mixed_groups) != mixed:
        raise FoldError(
            "mixed_groups must list, sorted, exactly the groups whose records carry more than one "
            f"stratum code: {mixed[:5]}; got {list(assignment.mixed_groups)[:5]}"
        )

    # An empty fold is not a small fold: a CV loop over it scores nothing and reports a
    # number anyway. It means the scheme asks for more folds than the data can fill.
    empty_outer = [o for o in range(n_outer) if not assignment.outer_test(o)]
    if empty_outer:
        raise FoldError(
            f"outer fold(s) {empty_outer} are empty. {len(assignment)} records over "
            f"{n_outer} outer folds with a {assignment.config.holdout_fraction:.0%} holdout "
            "cannot fill them; reduce n_outer or the holdout."
        )
    empty_inner = [
        (o, i) for o in range(n_outer) for i in range(n_inner) if not assignment.inner_test(o, i)
    ]
    if empty_inner:
        raise FoldError(
            f"{len(empty_inner)} inner fold(s) are empty, first {empty_inner[0]}. "
            f"Reduce n_inner below {n_inner}, or reduce n_outer."
        )
    return assignment


def write_folds(
    assignment: FoldAssignment, path: str | Path, *, overwrite: bool = False
) -> tuple[Path, Path]:
    """Write ``folds_vN.csv`` and its ``.meta.yaml``. Returns both paths.

    The CSV carries record ids, group ids, an opaque stratum code and fold numbers. It
    never carries a cause name; see the module docstring.

    Refuses to overwrite an existing fold file unless ``overwrite=True``. A fold scheme is
    generated once: silently replacing one already cited by a pipeline card, or already used
    to produce stored results, is precisely what makes A6 - A3 stop being a paired
    difference. Write the new scheme to ``folds_v2.csv`` instead, and let the two hashes
    record that something changed.
    """
    validate_folds(assignment)  # never write a scheme that reading would refuse
    path = Path(path)
    meta_path = path.with_suffix(".meta.yaml")
    if not overwrite:
        existing = [p for p in (path, meta_path) if p.exists()]
        if existing:
            raise FoldError(
                f"{', '.join(p.name for p in existing)} already exist(s). A fold scheme is "
                "generated once; results already produced against it would stop being "
                "comparable. Write folds_v2 instead, or pass overwrite=True deliberately."
            )
    path.parent.mkdir(parents=True, exist_ok=True)

    n_outer = assignment.config.n_outer
    header = ["record_id", "group", "stratum_code", "holdout", "outer"]
    header += [f"inner_o{o}" for o in range(n_outer)]

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in assignment.rows:
            writer.writerow(
                [
                    row.record_id,
                    row.group,
                    row.stratum_code,
                    int(row.holdout),
                    "" if row.outer == NOT_APPLICABLE else row.outer,
                    *["" if v == NOT_APPLICABLE else v for v in row.inner],
                ]
            )

    meta: dict[str, object] = {
        "version": FOLD_FILE_VERSION,
        "hash": assignment.hash,
        "n_records": len(assignment),
        "n_holdout": len(assignment.holdout_ids),
        "config": assignment.config.as_dict(),
        "thin_strata": {str(k): v for k, v in assignment.thin_strata().items()},
        "holdout_missing_strata": assignment.strata_missing_from_holdout(),
        "mixed_groups": list(assignment.mixed_groups),
    }
    if assignment.config.public_strata and assignment.stratum_names:
        meta["stratum_names"] = list(assignment.stratum_names)
    else:
        meta["stratum_names"] = None
        meta["stratum_names_note"] = (
            "Withheld. Folds are cause-stratified, so the stratum is the cause; writing the "
            "map here would make this file a record-id-to-cause table. See DATA_POLICY.md."
        )

    with meta_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(meta, fh, sort_keys=False, allow_unicode=True)
    return path, meta_path


class _UniqueKeyLoader(yaml.SafeLoader):
    """A safe YAML loader that refuses a repeated mapping key.

    PyYAML otherwise keeps the last value silently, so a meta file with two ``config`` entries
    would read as the second one. The data guard refuses a repeated key, so reading does too.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        self.flatten_mapping(node)
        seen: set[object] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                repeated = key in seen
                seen.add(key)
            except TypeError:  # an unhashable key: the base class reports it
                continue
            if repeated:
                raise yaml.constructor.ConstructorError(
                    None, None, f"repeated key {key!r}", key_node.start_mark
                )
        return super().construct_mapping(node, deep=deep)


def read_folds(path: str | Path) -> FoldAssignment:
    """Read a fold file back and check its hash against the meta file.

    Every way the pair can be damaged — a missing or unreadable file, bytes that are not
    UTF-8, malformed YAML or CSV, a repeated YAML key, a value of the wrong type — raises
    :class:`FoldError`, so callers and the CLI handle one error type.
    """
    path = Path(path)
    meta_path = path.with_suffix(".meta.yaml")
    if not meta_path.exists():
        raise FoldError(f"{path} has no {meta_path.name}; the hash cannot be checked")
    try:
        with meta_path.open(encoding="utf-8") as fh:
            meta = yaml.load(fh, Loader=_UniqueKeyLoader)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise FoldError(f"cannot read {meta_path.name}: {exc}") from exc
    if not isinstance(meta, dict):
        raise FoldError(f"{meta_path.name} is not a mapping")
    for key in ("version", "hash", "config"):
        if key not in meta:
            raise FoldError(f"{meta_path.name} is missing {key!r}")
    unknown = sorted(str(key) for key in meta if key not in META_KEYS)
    if unknown:
        # The data guard refuses these, so reading must too: one rule for the fold-file form.
        raise FoldError(f"{meta_path.name} has key(s) write_folds never writes: {unknown[:5]}")
    if meta["version"] != FOLD_FILE_VERSION:
        raise FoldError(
            f"{meta_path.name} is fold-file version {meta['version']!r}, this code reads "
            f"version {FOLD_FILE_VERSION}. Columns and hash payload may differ between "
            "versions, so reading it here could misparse silently."
        )
    if not isinstance(meta["config"], dict):
        raise FoldError(f"{meta_path.name} has an unreadable config block: not a mapping")
    try:
        config = FoldConfig(**meta["config"])
    except TypeError as exc:
        raise FoldError(f"{meta_path.name} has an unreadable config block: {exc}") from exc
    expected = ["record_id", "group", "stratum_code", "holdout", "outer"]
    expected += [f"inner_o{o}" for o in range(config.n_outer)]
    rows: list[Row] = []
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            fieldnames = list(reader.fieldnames or [])
            missing = [c for c in expected if c not in fieldnames]
            if missing:
                raise FoldError(f"{path.name} is missing column(s) {missing}; expected {expected}")
            extra = [c for c in fieldnames if c not in expected]
            if extra:
                # A fold file carries these columns and nothing else; the data guard refuses
                # any other column, so reading must too.
                raise FoldError(f"{path.name} has column(s) a fold file never has: {extra[:5]}")
            if fieldnames != expected:
                raise FoldError(
                    f"{path.name} has columns {fieldnames}; a fold file has each of {expected} "
                    "once, in that order"
                )
            for line, record in enumerate(reader, start=2):
                try:
                    # DictReader keeps surplus cells under the key None and fills missing cells
                    # with None. The data guard refuses such a row, so reading does too.
                    if None in record or None in record.values():
                        raise ValueError("the row does not have one cell per column")
                    if record["holdout"] not in ("0", "1"):
                        raise ValueError(f"holdout must be 0 or 1, got {record['holdout']!r}")
                    inner = tuple(
                        NOT_APPLICABLE
                        if record[f"inner_o{o}"] == ""
                        else int(record[f"inner_o{o}"])
                        for o in range(config.n_outer)
                    )
                    rows.append(
                        Row(
                            record_id=record["record_id"],
                            group=record["group"],
                            stratum_code=int(record["stratum_code"]),
                            holdout=record["holdout"] == "1",
                            outer=NOT_APPLICABLE if record["outer"] == "" else int(record["outer"]),
                            inner=inner,
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise FoldError(f"{path.name} line {line}: {exc}") from exc
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise FoldError(f"cannot read {path.name}: {exc}") from exc

    names = meta.get("stratum_names") or ()
    mixed = meta.get("mixed_groups") or ()
    if not isinstance(names, list | tuple) or not isinstance(mixed, list | tuple):
        raise FoldError(f"{meta_path.name}: stratum_names and mixed_groups must be lists")
    assignment = FoldAssignment(
        rows=tuple(rows),
        config=config,
        stratum_names=tuple(str(n) for n in names),
        mixed_groups=tuple(str(g) for g in mixed),
    )
    if assignment.hash != meta["hash"]:
        raise FoldError(
            f"{path.name} hashes to {assignment.hash} but {meta_path.name} records "
            f"{meta['hash']} — the fold file changed after it was written. Every result "
            "produced against the recorded hash is no longer comparable to one produced now."
        )
    validate_folds(assignment)
    # The derived counts are not hashed, so check them here: a meta file edited to report a
    # different holdout size or coverage must not read as consistent.
    derived = {
        "n_records": len(assignment),
        "n_holdout": len(assignment.holdout_ids),
        "thin_strata": {str(k): v for k, v in assignment.thin_strata().items()},
        "holdout_missing_strata": assignment.strata_missing_from_holdout(),
    }
    wrong = sorted(key for key, value in derived.items() if key in meta and meta[key] != value)
    if wrong:
        raise FoldError(
            f"{meta_path.name} records {wrong} that do not match {path.name}; the meta file "
            "was edited after it was written"
        )
    return assignment


def fold_file_commit_problem(path: str | Path) -> str | None:
    """Why a fold file may not be committed, read as PyYAML reads it; ``None`` if it may.

    The data guard checks fold files line by line and cannot follow a quoted meta value that
    spans lines (DATA_POLICY.md). So the pre-commit hook and a CI test also read fold files with
    this: :func:`read_folds` must accept the pair, and its label space must be in
    :data:`PUBLIC_LABEL_SPACES`.
    """
    try:
        label_space = read_folds(path).config.label_space
    except FoldError as exc:
        return f"read_folds refuses it: {exc}"
    if label_space not in PUBLIC_LABEL_SPACES:
        return f"it declares label space {label_space!r}, which is not public"
    return None


def coverage_report(
    assignment: FoldAssignment, stratum_names: Mapping[int, str] | None = None
) -> str:
    """A human-readable table of records per stratum per outer fold, and in the holdout."""
    counts = assignment.stratum_counts()
    holdout = assignment.holdout_counts()
    n_outer = assignment.config.n_outer
    lines = [
        f"fold scheme {assignment.hash}  "
        f"{len(assignment)} records, {len(assignment.holdout_ids)} sequestered, "
        f"{n_outer} outer x {assignment.config.n_inner} inner",
        "stratum".ljust(34)
        + "".join(f"  f{o}".rjust(6) for o in range(n_outer))
        + "   total"
        + " holdout",
    ]
    for code in sorted(set(counts) | set(holdout)):
        name = (stratum_names or {}).get(code)
        if name is None and assignment.stratum_names:
            name = assignment.stratum_names[code]
        label = name if name is not None else f"stratum {code}"
        per_fold = [counts.get(code, Counter()).get(o, 0) for o in range(n_outer)]
        lines.append(
            label[:33].ljust(34)
            + "".join(str(v).rjust(6) for v in per_fold)
            + str(sum(per_fold)).rjust(8)
            + str(holdout.get(code, 0)).rjust(8)
        )
    thin = assignment.thin_strata()
    if thin:
        lines.append("")
        lines.append(
            f"{len(thin)} stratum/strata are absent from at least one outer fold; "
            "per-cause rates are undefined there."
        )
    missing_from_holdout = assignment.strata_missing_from_holdout()
    if missing_from_holdout:
        lines.append("")
        lines.append(
            f"{len(missing_from_holdout)} stratum/strata have no record in the holdout; "
            "their holdout rates are undefined."
        )
    if assignment.mixed_groups:
        lines.append("")
        lines.append(
            f"{len(assignment.mixed_groups)} group(s) had members disagreeing on stratum and "
            f"were placed by majority: {list(assignment.mixed_groups[:5])}"
            f"{' ...' if len(assignment.mixed_groups) > 5 else ''}"
        )
    return "\n".join(lines)


def _shuffled(items: Sequence[str], rng: np.random.Generator) -> list[str]:
    """Deterministic shuffle: sort first so input order cannot leak into the result."""
    ordered = sorted(items)
    index = rng.permutation(len(ordered))
    return [ordered[i] for i in index]
