"""Stage 1 of the format twin: who died, where, when, and what the physician said.

This stage needs nothing but the study's published shape (:mod:`va.synth.study_shape`).
Later stages attach WHO 2012 indicators and a narrative to each skeleton record.

How each field is produced, so the output can be checked against the paper table by table:

* **Site, year, sex and age band.** Records are built in parts, and each part has both
  marginals published: Rakai's reviewed deaths (Table 1 PCVA column by year, Table 2 by sex
  and age band), Rakai's unreviewed deaths (the VA columns minus the PCVA columns), and
  Kyamulibwa. Within a part, the list of years and the list of sex-and-band cells are shuffled
  independently and paired. Both published marginals are reproduced exactly. Their joint
  distribution, which the paper does not give, is independent by construction.
* **Age.** A uniform whole number of years within the band. The open 50+ band is capped at
  ``max_age``.
* **Latent cause.** Every record gets one, reviewed or not, because later stages need a true
  cause to draw symptoms from. Within each group of records — site part, sex, and
  undetermined-or-not — counts are apportioned from the Table 3 physician-review mix by largest
  remainder, then shuffled. So the mix is reproduced as exactly as whole numbers allow.
  Kyamulibwa has no published physician mix and uses Rakai's; that is an assumption.
* **Maternal causes go to women aged 15-49 only.** Within a group, maternal causes are paired
  with the group's women in the 15-29 and 30-49 bands before any other cause is placed. The
  counts in every table are unchanged; only which woman gets which cause is constrained.
  Without this, about two in three maternal deaths would land on women aged 50 or over, for
  whom InterVA-4's own rules clear every pregnancy indicator.
* **Physician cause.** Only reviewed records have one. ``undetermined`` of them, split between
  the sexes in proportion to reviewed deaths, are labelled ``Undetermined``; the rest carry
  their latent cause. The determinate labels therefore reproduce Table 3 up to rounding.
* **Record id.** Assigned after each site's records are shuffled, so an id carries no
  information about year, review status or cause.

The latent cause is the generator's truth. It must never be written where a pipeline can read
it: for undetermined and unreviewed records it is exactly the label the study does not have.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from va.population import AGE_BANDS
from va.synth.study_shape import SEXES, SiteShape, StudyShape

UNDETERMINED = "Undetermined"

#: Upper age for the open-ended 50+ band, in completed years.
DEFAULT_MAX_AGE = 90

#: The broad group in Table 3 whose causes only apply to women of reproductive age.
MATERNAL_BROAD = "Maternal causes of death"

#: Age bands in which a woman can carry a maternal cause.
REPRODUCTIVE_BANDS = frozenset({"15-29", "30-49"})

K = TypeVar("K")


class SkeletonError(ValueError):
    """A skeleton was requested with parameters the study shape cannot satisfy."""


@dataclass(frozen=True)
class SkeletonRecord:
    record_id: str
    site: str
    year: int
    sex: str
    age: int
    age_band: str
    reviewed: bool
    #: ``None`` when not reviewed; ``"Undetermined"`` for undetermined reviews.
    physician_cause: str | None
    #: Generator truth. Never written where a pipeline can read it.
    latent_cause: str


def apportion(weights: Mapping[K, float], n: int) -> dict[K, int]:
    """Split ``n`` into whole counts proportional to ``weights`` (largest remainder).

    Ties in the remainder go to the key that comes first in ``weights``, so the result is
    deterministic.
    """
    if n < 0:
        raise SkeletonError(f"cannot apportion a negative count ({n})")
    keys = list(weights)
    if n == 0:
        return {k: 0 for k in keys}
    if any(w < 0 for w in weights.values()):
        raise SkeletonError("apportion weights must be non-negative")
    total = float(sum(weights.values()))
    if total <= 0:
        raise SkeletonError("apportion weights must not all be zero")
    exact = {k: weights[k] / total * n for k in keys}
    counts = {k: math.floor(exact[k] + 1e-9) for k in keys}
    short = n - sum(counts.values())
    by_remainder = sorted(keys, key=lambda k: (-(exact[k] - counts[k]), keys.index(k)))
    for k in by_remainder[:short]:
        counts[k] += 1
    return counts


def maternal_causes(shape: StudyShape) -> frozenset[str]:
    return frozenset(row.cause for row in shape.causes if row.broad == MATERNAL_BROAD)


def build_skeleton(
    shape: StudyShape,
    *,
    seed: int,
    undetermined: int | None = None,
    max_age: int = DEFAULT_MAX_AGE,
) -> tuple[SkeletonRecord, ...]:
    """Build the record skeleton. Same shape, parameters and seed give the same records."""
    n_undetermined = shape.undetermined if undetermined is None else int(undetermined)
    if not 0 <= n_undetermined <= shape.n_reviewed:
        raise SkeletonError(
            f"undetermined={n_undetermined} must lie between 0 and the {shape.n_reviewed} "
            "reviewed deaths"
        )
    if max_age < AGE_BANDS[-1].lower:
        raise SkeletonError(f"max_age={max_age} is below the last band's lower bound")

    rng = np.random.default_rng(seed)
    fractions = {sex: shape.cause_fractions(sex) for sex in SEXES}
    maternal = maternal_causes(shape)
    reviewed_cells = {
        (site.name, sex): count
        for site in shape.sites
        if site.physician_review
        for sex, count in site.reviewed_by_sex().items()
        if count
    }
    undetermined_split = apportion(reviewed_cells, n_undetermined) if reviewed_cells else {}

    records: list[SkeletonRecord] = []
    for site in shape.sites:
        records.extend(_site_records(site, rng, fractions, maternal, undetermined_split, max_age))
    return tuple(sorted(records, key=lambda r: r.record_id))


def _site_records(
    site: SiteShape,
    rng: np.random.Generator,
    fractions: Mapping[str, Mapping[str, float]],
    maternal: frozenset[str],
    undetermined_split: Mapping[tuple[str, str], int],
    max_age: int,
) -> list[SkeletonRecord]:
    parts = (
        [
            (True, site.reviewed_by_year, site.reviewed_by_sex_age),
            (False, site.unreviewed_by_year(), site.unreviewed_by_sex_age()),
        ]
        if site.physician_review
        else [(False, site.vas_by_year, site.vas_by_sex_age)]
    )

    drafts: list[dict[str, object]] = []
    for reviewed, by_year, by_sex_age in parts:
        years = _expand(by_year)
        cells = [(sex, band) for sex in SEXES for band in _expand(by_sex_age[sex])]
        if len(years) != len(cells):
            raise SkeletonError(f"{site.name}: year and sex-age counts disagree in a part")
        rng.shuffle(years)
        rng.shuffle(cells)
        part = [
            {"year": int(year), "sex": sex, "age_band": band, "reviewed": reviewed}
            for year, (sex, band) in zip(years, cells, strict=True)
        ]

        for sex in SEXES:
            members = [row for row in part if row["sex"] == sex]
            rng.shuffle(members)
            n_und = undetermined_split.get((site.name, sex), 0) if reviewed else 0
            if n_und > len(members):
                raise SkeletonError(
                    f"{site.name} {sex}: {n_und} undetermined exceeds {len(members)} reviewed"
                )
            groups = [(True, members[:n_und]), (False, members[n_und:])]
            for is_undetermined, group in groups:
                causes = _expand(apportion(fractions[sex], len(group)))
                rng.shuffle(causes)
                causes = _place_maternal(group, causes, maternal, f"{site.name} {sex}")
                for row, cause in zip(group, causes, strict=True):
                    row["latent_cause"] = cause
                    if not reviewed:
                        row["physician_cause"] = None
                    else:
                        row["physician_cause"] = UNDETERMINED if is_undetermined else cause
        for row in part:
            lower, upper = _band_limits(str(row["age_band"]), max_age)
            row["age"] = int(rng.integers(lower, upper + 1))
        drafts.extend(part)

    rng.shuffle(drafts)
    return [
        SkeletonRecord(
            record_id=f"{site.code}-{i:05d}",
            site=site.name,
            year=int(row["year"]),
            sex=str(row["sex"]),
            age=int(row["age"]),
            age_band=str(row["age_band"]),
            reviewed=bool(row["reviewed"]),
            physician_cause=row["physician_cause"],  # type: ignore[arg-type]
            latent_cause=str(row["latent_cause"]),
        )
        for i, row in enumerate(drafts, start=1)
    ]


def _place_maternal(
    group: Sequence[Mapping[str, object]],
    causes: list[str],
    maternal: frozenset[str],
    where: str,
) -> list[str]:
    """Reorder ``causes`` so every maternal cause pairs with a woman aged 15-49.

    The multiset of causes is unchanged. Group members are already in random order, so the
    women who receive maternal causes are a random choice among the eligible.
    """
    maternal_list = [c for c in causes if c in maternal]
    if not maternal_list:
        return causes
    eligible = [
        i
        for i, row in enumerate(group)
        if row["sex"] == "female" and row["age_band"] in REPRODUCTIVE_BANDS
    ]
    if len(maternal_list) > len(eligible):
        raise SkeletonError(
            f"{where}: {len(maternal_list)} maternal causes but only {len(eligible)} women "
            "aged 15-49 to carry them"
        )
    placed: list[str | None] = [None] * len(group)
    for i, cause in zip(eligible, maternal_list, strict=False):
        placed[i] = cause
    others = iter(c for c in causes if c not in maternal)
    return [cause if cause is not None else next(others) for cause in placed]


def _expand(counts: Mapping[K, int]) -> list[K]:
    out: list[K] = []
    for key, count in counts.items():
        out.extend([key] * int(count))
    return out


def _band_limits(label: str, max_age: int) -> tuple[int, int]:
    for band in AGE_BANDS:
        if band.label == label:
            return band.lower, band.upper if band.upper is not None else max_age
    raise SkeletonError(f"unknown age band {label!r}")


def summarise(records: Sequence[SkeletonRecord]) -> dict[str, object]:
    """Counts a person can check against Tables 1-3 of the paper."""
    return {
        "records": len(records),
        "by_site": dict(Counter(r.site for r in records)),
        "reviewed": sum(r.reviewed for r in records),
        "undetermined": sum(r.physician_cause == UNDETERMINED for r in records),
        "by_site_year": dict(Counter(f"{r.site}/{r.year}" for r in records)),
        "by_site_sex_band": dict(Counter(f"{r.site}/{r.sex}/{r.age_band}" for r in records)),
    }
