"""The real study's shape, as published by the anchor study.

The format twin copies these figures so its records have the same size, site split, year
spread, sex and age mix, physician-review coverage and cause mix as the data the partner will send.
They are transcribed from Tables 1-3 and S2 of Nabukalu et al. (2026) into
``study_shape.yaml``, and :func:`load_study_shape` checks them against the tables' own totals.

Two things here are decisions rather than transcription, and docs/stand-ins/format-twin.md
records both:

* **Broad totals win over specific rows.** In Table 3 the nine male external-cause rows add up
  to 21.46%, while the broad row says 18.57% and the broad rows add up to exactly 100%. So
  specific causes are rescaled within each broad group to that group's published total.
  Elsewhere the rescaling only absorbs rounding.
* **The number of undetermined deaths is a parameter.** The paper does not say whether its
  236 undetermined deaths are among the 876 reviewed deaths; arithmetic forces at least 75 of
  them to be. The default places all 236 inside, and the generator accepts any feasible value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from va.population import ADULT_MIN_AGE, AGE_BANDS

SHAPE_FILE = Path(__file__).with_name("study_shape.yaml")
SEXES: tuple[str, ...] = ("male", "female")
BANDS: tuple[str, ...] = tuple(band.label for band in AGE_BANDS)

#: How far a set of published percentages may sit from 100 before it is refused.
PERCENT_TOL = 0.05

SexAgeCounts = dict[str, dict[str, int]]


class ShapeError(ValueError):
    """The transcribed study shape is missing something or does not add up."""


@dataclass(frozen=True)
class CauseRow:
    """One specific cause from Table 3, with its physician-review CSMF in percent."""

    broad: str
    cause: str
    male: float
    female: float

    def percent(self, sex: str) -> float:
        return self.male if sex == "male" else self.female


@dataclass(frozen=True)
class SiteShape:
    """One HDSS site: VA counts, and physician-reviewed counts where review happened."""

    name: str
    code: str
    physician_review: bool
    vas_by_year: dict[int, int]
    vas_by_sex_age: SexAgeCounts
    reviewed_by_year: dict[int, int] = field(default_factory=dict)
    reviewed_by_sex_age: SexAgeCounts = field(default_factory=dict)

    @property
    def n_vas(self) -> int:
        return sum(self.vas_by_year.values())

    @property
    def n_reviewed(self) -> int:
        return sum(self.reviewed_by_year.values())

    @property
    def n_unreviewed(self) -> int:
        return self.n_vas - self.n_reviewed

    def reviewed_by_sex(self) -> dict[str, int]:
        return {s: sum(self.reviewed_by_sex_age.get(s, {}).values()) for s in SEXES}

    def unreviewed_by_year(self) -> dict[int, int]:
        return {y: n - self.reviewed_by_year.get(y, 0) for y, n in self.vas_by_year.items()}

    def unreviewed_by_sex_age(self) -> SexAgeCounts:
        return {
            s: {
                b: self.vas_by_sex_age[s][b] - self.reviewed_by_sex_age.get(s, {}).get(b, 0)
                for b in BANDS
            }
            for s in SEXES
        }


@dataclass(frozen=True)
class StudyShape:
    """The whole published shape, checked."""

    sites: tuple[SiteShape, ...]
    first_year: int
    last_year: int
    undetermined: int
    broad_totals: dict[str, dict[str, float]]
    causes: tuple[CauseRow, ...]
    source: dict[str, Any]
    known_inconsistencies: tuple[str, ...]

    @property
    def n_vas(self) -> int:
        return sum(site.n_vas for site in self.sites)

    @property
    def n_reviewed(self) -> int:
        return sum(site.n_reviewed for site in self.sites)

    @property
    def cause_names(self) -> tuple[str, ...]:
        return tuple(row.cause for row in self.causes)

    @property
    def undetermined_minimum_among_reviewed(self) -> int:
        """How many undetermined deaths must be among the reviewed ones, by arithmetic."""
        unreviewed_at_reviewing_sites = sum(
            site.n_unreviewed for site in self.sites if site.physician_review
        )
        return max(0, self.undetermined - unreviewed_at_reviewing_sites)

    def site(self, name: str) -> SiteShape:
        for site in self.sites:
            if site.name == name:
                return site
        raise KeyError(f"no site {name!r}; sites are {[s.name for s in self.sites]}")

    def cause_fractions(self, sex: str) -> dict[str, float]:
        """Physician-review cause mix among determinate deaths, as proportions summing to 1.

        Each specific cause is rescaled within its broad group so the group matches the
        published broad total; the result is then normalised. Causes keep Table 3's order.
        """
        if sex not in SEXES:
            raise ShapeError(f"sex must be one of {SEXES}, got {sex!r}")
        raw: dict[str, float] = {}
        for broad, totals in self.broad_totals.items():
            rows = [row for row in self.causes if row.broad == broad]
            group_sum = sum(row.percent(sex) for row in rows)
            target = totals[sex]
            if target == 0:
                raw.update({row.cause: 0.0 for row in rows})
                continue
            if group_sum == 0:
                raise ShapeError(
                    f"{broad} has a {sex} broad total of {target}% but every specific row is 0"
                )
            for row in rows:
                raw[row.cause] = row.percent(sex) / group_sum * target
        total = sum(raw.values())
        return {cause: raw[cause] / total for cause in self.cause_names}


def load_study_shape(path: str | Path = SHAPE_FILE) -> StudyShape:
    """Load ``study_shape.yaml`` and refuse it unless every published total adds up."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    population = raw["population"]
    if population["min_age"] != ADULT_MIN_AGE:
        raise ShapeError(
            f"study shape min_age {population['min_age']} disagrees with ADULT_MIN_AGE "
            f"{ADULT_MIN_AGE}"
        )
    first, last = int(population["first_year"]), int(population["last_year"])

    sites = tuple(_site(name, spec, first, last) for name, spec in raw["sites"].items())

    review = raw["physician_review"]
    broad_totals = {
        broad: {s: float(v[s]) for s in SEXES}
        for broad, v in review["broad_totals_percent"].items()
    }
    for sex in SEXES:
        total = sum(t[sex] for t in broad_totals.values())
        if abs(total - 100.0) > PERCENT_TOL:
            raise ShapeError(f"{sex} broad totals sum to {total:.2f}%, not 100%")

    causes = tuple(
        CauseRow(
            broad=row["broad"],
            cause=row["cause"],
            male=float(row["male"]),
            female=float(row["female"]),
        )
        for row in review["causes_percent"]
    )
    names = [row.cause for row in causes]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ShapeError(f"duplicate causes: {duplicates}")
    unknown_broad = sorted({row.broad for row in causes} - set(broad_totals))
    if unknown_broad:
        raise ShapeError(f"causes name broad groups with no total: {unknown_broad}")
    empty_broad = sorted(set(broad_totals) - {row.broad for row in causes})
    if empty_broad:
        raise ShapeError(f"broad groups with no specific causes: {empty_broad}")

    shape = StudyShape(
        sites=sites,
        first_year=first,
        last_year=last,
        undetermined=int(review["undetermined"]),
        broad_totals=broad_totals,
        causes=causes,
        source=dict(raw["source"]),
        known_inconsistencies=tuple(raw.get("known_inconsistencies") or ()),
    )
    if not 0 <= shape.undetermined <= shape.n_reviewed:
        raise ShapeError(
            f"{shape.undetermined} undetermined deaths cannot fit in {shape.n_reviewed} reviewed"
        )
    for sex in SEXES:
        shape.cause_fractions(sex)  # raises if a broad total has nothing to spread over
    return shape


def _site(name: str, spec: dict[str, Any], first: int, last: int) -> SiteShape:
    vas_by_year = {int(y): int(n) for y, n in spec["vas_by_year"].items()}
    reviewed_by_year = {int(y): int(n) for y, n in (spec.get("reviewed_by_year") or {}).items()}
    site = SiteShape(
        name=name,
        code=str(spec["code"]),
        physician_review=bool(spec["physician_review"]),
        vas_by_year=vas_by_year,
        vas_by_sex_age=_sex_age(spec["vas_by_sex_age"], f"{name} vas_by_sex_age"),
        reviewed_by_year=reviewed_by_year,
        reviewed_by_sex_age=(
            _sex_age(spec["reviewed_by_sex_age"], f"{name} reviewed_by_sex_age")
            if spec.get("reviewed_by_sex_age")
            else {}
        ),
    )
    outside = sorted(y for y in vas_by_year if not first <= y <= last)
    if outside:
        raise ShapeError(f"{name}: years {outside} fall outside {first}-{last}")

    declared = spec.get("declared") or {}
    _equal(f"{name} VAs by year", site.n_vas, declared.get("vas"))
    _equal(
        f"{name} VAs by sex and age",
        sum(sum(b.values()) for b in site.vas_by_sex_age.values()),
        site.n_vas,
    )
    for sex in SEXES:
        _equal(
            f"{name} {sex} VAs", sum(site.vas_by_sex_age[sex].values()), declared.get(f"vas_{sex}")
        )

    if not site.physician_review:
        if site.reviewed_by_year or site.reviewed_by_sex_age:
            raise ShapeError(f"{name} has no physician review but lists reviewed deaths")
        return site

    _equal(f"{name} reviewed by year", site.n_reviewed, declared.get("reviewed"))
    _equal(
        f"{name} reviewed by sex and age",
        sum(site.reviewed_by_sex().values()),
        site.n_reviewed,
    )
    for sex in SEXES:
        _equal(
            f"{name} {sex} reviewed", site.reviewed_by_sex()[sex], declared.get(f"reviewed_{sex}")
        )
    negative_years = {y: n for y, n in site.unreviewed_by_year().items() if n < 0}
    negative_cells = {
        (s, b): n
        for s, bands in site.unreviewed_by_sex_age().items()
        for b, n in bands.items()
        if n < 0
    }
    if negative_years or negative_cells:
        raise ShapeError(
            f"{name}: more reviewed deaths than VAs in {negative_years or negative_cells}"
        )
    return site


def _sex_age(spec: dict[str, Any], where: str) -> SexAgeCounts:
    if set(spec) != set(SEXES):
        raise ShapeError(f"{where}: expected sexes {SEXES}, got {sorted(spec)}")
    out: SexAgeCounts = {}
    for sex in SEXES:
        bands = {str(b): int(n) for b, n in spec[sex].items()}
        if set(bands) != set(BANDS):
            raise ShapeError(f"{where} {sex}: expected bands {BANDS}, got {sorted(bands)}")
        if any(n < 0 for n in bands.values()):
            raise ShapeError(f"{where} {sex}: negative count")
        out[sex] = {b: bands[b] for b in BANDS}
    return out


def _equal(what: str, actual: int, expected: int | None) -> None:
    if expected is not None and actual != int(expected):
        raise ShapeError(f"{what} adds up to {actual}, but the paper says {expected}")
