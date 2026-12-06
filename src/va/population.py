"""Study population: adults aged 15 and over.

The study covers adult deaths only. Every document of record says so:

* the concept note: "Apply the pipeline to the 1,564 adult VA records collected at Rakai
  (n = 1,037) and Kyamulibwa (n = 527) between 2013 and 2021";
* the Delivery Outline, Rev. 5: "Adult (15+) VA records", with "Pediatric/neonatal VA"
  listed as future work;
* the anchor study (Nabukalu et al. 2026): "all data on adult deaths (15 years and above)
  were used", reported in the age bands 15-29, 30-49 and 50+.

Children and neonates are therefore out of scope, and every stand-in dataset is filtered to
match. The bands below are the anchor study's, and they are the bands the concept note's
pre-specified age subgroup is reported in.

Stand-in data needs the filter most: PHMRC's "adult" module starts at age 12. See
docs/data.md for the counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

#: Youngest age in scope, in completed years.
ADULT_MIN_AGE = 15


@dataclass(frozen=True)
class AgeBand:
    """An age band in completed years. ``upper`` is inclusive; ``None`` means open-ended."""

    label: str
    lower: int
    upper: int | None

    def contains(self, years: int) -> bool:
        return years >= self.lower and (self.upper is None or years <= self.upper)


#: The anchor study's age bands, youngest first.
AGE_BANDS: tuple[AgeBand, ...] = (
    AgeBand("15-29", 15, 29),
    AgeBand("30-49", 30, 49),
    AgeBand("50+", 50, None),
)


def _usable_age(age: Any) -> float | None:
    """A non-negative number, or None for anything that is not a usable age."""
    if age is None or isinstance(age, bool):
        return None
    try:
        value = float(age)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or value < 0:
        return None
    return value


def in_scope(age: Any) -> bool:
    """Whether a death at this age belongs to the study.

    An unknown age is not in scope: such a record cannot be placed in an age band, and age
    band is a pre-specified reporting subgroup.
    """
    value = _usable_age(age)
    return value is not None and value >= ADULT_MIN_AGE


def age_band(age: Any) -> str | None:
    """The anchor-study band for an age, or None when the age is unknown or under 15."""
    value = _usable_age(age)
    if value is None or value < ADULT_MIN_AGE:
        return None
    years = math.floor(value)
    for band in AGE_BANDS:
        if band.contains(years):
            return band.label
    return None
