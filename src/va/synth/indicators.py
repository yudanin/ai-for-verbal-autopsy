"""Stage 2 of the format twin: the 245 WHO 2012 indicators for each record.

For each skeleton record:

1. **Pick an InterVA-4 cause.** The record's study cause links to one or more InterVA-4.03
   causes (``crosswalk_interva4.yaml``). One is chosen in proportion to InterVA-4's prior.
2. **Set the demographic indicators from the skeleton, never draw them.** Age group (ADULT
   15-49, MIDAGE 50-64, ELDER 65+), sex, and for women aged 15-49 the maternal age group.
3. **Draw every other indicator independently** as a Bernoulli variable with probability
   P(indicator | cause) from InterVA-4.03's table.
4. **Apply InterVA-4's own skip rules until nothing changes.** If an indicator is present and
   any of its "don't ask" indicators is present, it is cleared; if it is still present and its
   "ask if" indicator is absent, that one is set. This is InterVA's cleaning step, repeated to
   a fixed point, so running InterVA on the result changes nothing. It is also what clears
   every neonatal and pregnancy-outcome indicator for adults: their "don't ask" lists include
   the adult age groups.
5. **Redraw a record with no symptom at all**, up to ``max_redraws`` times. InterVA-4 rejects a
   record whose symptom indicators (inputs 23-223) are all absent.
6. **Code the values as openVA's WHO 2012 input expects:** ``Y`` present, empty absent, ``.``
   missing. Missing is applied only to indicators that are absent, and never to demographics.
   InterVA reads missing and absent alike, so this exercises missing-value handling without
   changing any InterVA result.

Because every indicator is drawn from InterVA-4's own table and depends only on the cause,
this data favours InterVA-4 and InSilicoVA, and has none of the correlation between symptoms
that real data has. Never compare arms on it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from va.population import ADULT_MIN_AGE
from va.synth.inputs import Probbase
from va.synth.skeleton import SkeletonRecord

CROSSWALK_FILE = Path(__file__).with_name("crosswalk_interva4.yaml")

PRESENT = "Y"
ABSENT = ""
MISSING = "."

AGE_INDICATORS = ("elder", "midage", "adult", "child", "under5", "infant", "neonate")
SEX_INDICATORS = ("male", "female")
MATERNAL_AGE_INDICATORS = ("magegp1", "magegp2", "magegp3")
DEMOGRAPHIC = frozenset(AGE_INDICATORS + SEX_INDICATORS + MATERNAL_AGE_INDICATORS)

#: Indicator positions InterVA-4 counts as symptoms (input columns 23-223).
SYMPTOM_POSITIONS = range(22, 223)

DEFAULT_MISSING_RATE = 0.02
DEFAULT_MAX_REDRAWS = 20


class IndicatorError(ValueError):
    """Indicators could not be generated consistently."""


@dataclass(frozen=True)
class Crosswalk:
    causes: dict[str, tuple[str, ...]]
    excluded: dict[str, str]
    hiv: str
    malaria: str
    verified: bool

    def weights(self, cause: str, probbase: Probbase) -> dict[str, float]:
        """InterVA-4 causes for a study cause, weighted by prior and normalised."""
        if cause not in self.causes:
            raise IndicatorError(f"no crosswalk entry for study cause {cause!r}")
        raw = {c: probbase.prior(c, hiv=self.hiv, malaria=self.malaria) for c in self.causes[cause]}
        total = sum(raw.values())
        if total <= 0:
            raise IndicatorError(f"every InterVA-4 cause linked to {cause!r} has a zero prior")
        return {c: w / total for c, w in raw.items()}


def load_crosswalk(
    probbase: Probbase, cause_names: Sequence[str], path: str | Path = CROSSWALK_FILE
) -> Crosswalk:
    """Load the crosswalk and refuse it unless it accounts for every cause on both sides."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    causes = {str(k): tuple(str(c) for c in v) for k, v in raw["causes"].items()}
    excluded = {str(k): str(v) for k, v in (raw.get("excluded") or {}).items()}

    missing = sorted(set(cause_names) - set(causes))
    extra = sorted(set(causes) - set(cause_names))
    if missing or extra:
        raise IndicatorError(
            f"crosswalk causes differ from the study: missing {missing}, extra {extra}"
        )
    used = [code for codes in causes.values() for code in codes]
    twice = sorted({c for c in used if used.count(c) > 1})
    if twice:
        raise IndicatorError(f"InterVA-4 causes linked to more than one study cause: {twice}")
    unknown = sorted((set(used) | set(excluded)) - set(probbase.cause_codes))
    if unknown:
        raise IndicatorError(f"crosswalk names codes probbase3 does not have: {unknown}")
    overlap = sorted(set(used) & set(excluded))
    if overlap:
        raise IndicatorError(f"codes both used and excluded: {overlap}")
    unaccounted = sorted(set(probbase.cause_codes) - set(used) - set(excluded))
    if unaccounted:
        raise IndicatorError(f"InterVA-4 causes neither used nor excluded: {unaccounted}")

    crosswalk = Crosswalk(
        causes=causes,
        excluded=excluded,
        hiv=str(raw.get("hiv", "h")),
        malaria=str(raw.get("malaria", "h")),
        verified=bool(raw.get("verified", False)),
    )
    for cause in causes:
        crosswalk.weights(cause, probbase)
    return crosswalk


def demographic_values(age: int, sex: str) -> dict[str, int]:
    """The demographic indicators for an adult of this age and sex."""
    if age < ADULT_MIN_AGE:
        raise IndicatorError(f"age {age} is below the study's minimum of {ADULT_MIN_AGE}")
    if sex not in SEX_INDICATORS:
        raise IndicatorError(f"sex must be one of {SEX_INDICATORS}, got {sex!r}")
    values = dict.fromkeys(DEMOGRAPHIC, 0)
    values["elder" if age >= 65 else "midage" if age >= 50 else "adult"] = 1
    values[sex] = 1
    if sex == "female" and age <= 49:
        values["magegp1" if age <= 19 else "magegp2" if age <= 34 else "magegp3"] = 1
    return values


def clean(values: Mapping[str, int], probbase: Probbase, *, max_passes: int = 20) -> dict[str, int]:
    """Apply InterVA-4's "don't ask" and "ask if" rules until nothing changes."""
    v = dict(values)
    for _ in range(max_passes):
        changed = False
        for ind in probbase.indicators:
            name = ind.probbase_name
            if v.get(name, 0) != 1:
                continue
            if any(v.get(d, 0) == 1 for d in ind.dont_ask):
                v[name] = 0
                changed = True
                continue
            if ind.ask_if and v.get(ind.ask_if, 0) == 0:
                v[ind.ask_if] = 1
                changed = True
        if not changed:
            return v
    raise IndicatorError(f"indicator cleaning did not settle within {max_passes} passes")


def decode(values: Sequence[str], probbase: Probbase) -> dict[str, int]:
    """Coded values back to 0/1, the way InterVA reads them: only ``Y`` counts as present."""
    return {
        ind.probbase_name: int(value == PRESENT)
        for ind, value in zip(probbase.indicators, values, strict=True)
    }


@dataclass(frozen=True)
class IndicatorRecord:
    record_id: str
    #: Generator truth: the InterVA-4 cause the indicators were drawn from.
    interva_code: str
    #: Coded values in InterVA-4 input order: ``Y``, empty, or ``.``.
    values: tuple[str, ...]
    #: How many times the symptoms were redrawn because none was present.
    redraws: int


def draw_indicators(
    records: Sequence[SkeletonRecord],
    probbase: Probbase,
    crosswalk: Crosswalk,
    *,
    seed: int,
    missing_rate: float = DEFAULT_MISSING_RATE,
    max_redraws: int = DEFAULT_MAX_REDRAWS,
) -> tuple[IndicatorRecord, ...]:
    """Draw indicators for every record. Same inputs and seed give the same values."""
    if not 0.0 <= missing_rate < 1.0:
        raise IndicatorError(f"missing_rate must lie in [0, 1), got {missing_rate}")
    rng = np.random.default_rng([seed, 2])
    names = [ind.probbase_name for ind in probbase.indicators]
    drawn = np.array([n not in DEMOGRAPHIC for n in names])
    symptoms = [i for i, ind in enumerate(probbase.indicators) if ind.position in SYMPTOM_POSITIONS]

    out: list[IndicatorRecord] = []
    for record in sorted(records, key=lambda r: r.record_id):
        weights = crosswalk.weights(record.latent_cause, probbase)
        code = str(rng.choice(list(weights), p=np.array(list(weights.values()))))
        probs = probbase.probability_table[code]
        demographics = demographic_values(record.age, record.sex)

        redraws = 0
        while True:
            hits = rng.random(len(names)) < probs
            values = {n: int(h) for n, h, d in zip(names, hits, drawn, strict=True) if d}
            values.update(demographics)
            values = clean(values, probbase)
            if any(values[n] != demographics[n] for n in demographics):
                raise IndicatorError(
                    f"{record.record_id}: cleaning changed a demographic indicator"
                )
            if any(values[names[i]] == 1 for i in symptoms) or redraws >= max_redraws:
                break
            redraws += 1

        coded = []
        for n in names:
            if values[n] == 1:
                coded.append(PRESENT)
            elif n not in DEMOGRAPHIC and rng.random() < missing_rate:
                coded.append(MISSING)
            else:
                coded.append(ABSENT)
        out.append(IndicatorRecord(record.record_id, code, tuple(coded), redraws))
    return tuple(out)
