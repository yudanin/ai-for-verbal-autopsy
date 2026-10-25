"""Cause groupings: a run scored at coarser levels of the cause list (Chu 2025, Table 3.6).

Approved by Michael on 2026-10-25 (docs/decisions.md ``cause-groupings``). A record's probability
for a group is the sum of its probabilities for the group's causes; its reference group is the
group of its reference cause. The grouped predictions are then scored by the same metric layer
as the 34 causes. This regroups the predictions of models trained on the 34 causes; Chu retrained
her models at each level, so the two are not the same experiment, and reports say so. H1 and H5
are defined on the 34 causes, never on a grouped level.

The levels for PHMRC's adult label space:

* **WHO 2022 VA cause categories**, 11 groups: the categories VAs-01 to VAs-12 of the WHO target
  list of causes of death for VA (World Health Organization 2022, *Verbal autopsy standards: the
  2022 WHO verbal autopsy instrument*, Annex Table A1.1), for the 34 PHMRC causes. VAs-10
  (neonatal) and VAs-11 (stillbirth) do not apply to adults; "Other Non-communicable Diseases"
  spans several WHO chapters and is kept as its own group. Four placements are a reading of the
  table's names and ICD-10 codes: Pneumonia to VAs-01.02 (acute respiratory infection, including
  pneumonia), Acute Myocardial Infarction to VAs-04.01 (acute cardiac disease), Other Injuries to
  VAs-12.99, and Other Non-communicable Diseases as above.
* **Chu 2025 Level 3**, 5 groups: Chu's six broad groups (dissertation §3 and Appendix A.2) less
  "indeterminate causes", which PHMRC's reference causes do not include.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from va.contract import PredictionSet
from va.labels import LabelSpace


class GroupingError(ValueError):
    """A grouping does not fit the label space it is applied to."""


@dataclass(frozen=True)
class Grouping:
    """One coarser level of a label space: an ordered list of groups and each cause's group."""

    key: str
    label: str
    source: str
    groups: tuple[str, ...]
    cause_group: Mapping[str, str]

    def check(self, label_space: LabelSpace) -> None:
        """Every cause in exactly one group, and every group used."""
        causes = set(label_space.causes)
        mapped = set(self.cause_group)
        if causes != mapped:
            raise GroupingError(
                f"grouping {self.key!r} maps {sorted(mapped - causes)} not in {label_space.id} "
                f"and misses {sorted(causes - mapped)}"
            )
        unused = set(self.groups) - set(self.cause_group.values())
        unknown = set(self.cause_group.values()) - set(self.groups)
        if unused or unknown:
            raise GroupingError(f"grouping {self.key!r}: unused {unused}, unknown {unknown}")

    def label_space(self, base: LabelSpace) -> LabelSpace:
        return LabelSpace(
            id=f"{base.id}/{self.key}",
            version=base.version,
            causes=self.groups,
            verified=base.verified,
            source=self.source,
        )


_INFECTIOUS = (
    "AIDS",
    "TB",
    "Malaria",
    "Diarrhea/Dysentery",
    "Pneumonia",
    "Other Infectious Diseases",
)
_CANCERS = (
    "Breast Cancer",
    "Cervical Cancer",
    "Colorectal Cancer",
    "Esophageal Cancer",
    "Lung Cancer",
    "Prostate Cancer",
    "Stomach Cancer",
    "Leukemia/Lymphomas",
)
_CIRCULATORY = ("Acute Myocardial Infarction", "Stroke", "Other Cardiovascular Diseases")
_INJURIES = (
    "Road Traffic",
    "Falls",
    "Drowning",
    "Fires",
    "Poisonings",
    "Bite of Venomous Animal",
    "Suicide",
    "Homicide",
    "Other Injuries",
)


def _mapping(*pairs: tuple[str, tuple[str, ...]]) -> dict[str, str]:
    return {cause: group for group, causes in pairs for cause in causes}


WHO_2022 = Grouping(
    key="who2022",
    label="WHO 2022 VA cause categories (11 groups)",
    source="WHO 2022 verbal autopsy instrument, Annex Table A1.1 (VAs-01 to VAs-12)",
    groups=(
        "VAs-01 Infectious and parasitic diseases",
        "VAs-02 Neoplasms",
        "VAs-03 Nutritional and endocrine disorders",
        "VAs-04 Diseases of the circulatory system",
        "VAs-05 Respiratory disorders",
        "VAs-06 Gastrointestinal disorders",
        "VAs-07 Renal disorders",
        "VAs-08 Mental and nervous system disorders",
        "VAs-09 Pregnancy-related",
        "VAs-12 External causes of death",
        "Other non-communicable diseases",
    ),
    cause_group=_mapping(
        ("VAs-01 Infectious and parasitic diseases", _INFECTIOUS),
        ("VAs-02 Neoplasms", _CANCERS),
        ("VAs-03 Nutritional and endocrine disorders", ("Diabetes",)),
        ("VAs-04 Diseases of the circulatory system", _CIRCULATORY),
        ("VAs-05 Respiratory disorders", ("COPD", "Asthma")),
        ("VAs-06 Gastrointestinal disorders", ("Cirrhosis",)),
        ("VAs-07 Renal disorders", ("Renal Failure",)),
        ("VAs-08 Mental and nervous system disorders", ("Epilepsy",)),
        ("VAs-09 Pregnancy-related", ("Maternal",)),
        ("VAs-12 External causes of death", _INJURIES),
        ("Other non-communicable diseases", ("Other Non-communicable Diseases",)),
    ),
)

CHU_LEVEL_3 = Grouping(
    key="chu_level3",
    label="Chu 2025 Level 3 (5 groups)",
    source="Chu 2025, dissertation §3 and Appendix A.2, Level 3 (indeterminate causes excluded)",
    groups=(
        "HIV and pulmonary TB",
        "Non-HIV/TB infections",
        "Non-communicable causes",
        "Injuries",
        "Maternal conditions",
    ),
    cause_group=_mapping(
        ("HIV and pulmonary TB", ("AIDS", "TB")),
        (
            "Non-HIV/TB infections",
            ("Malaria", "Diarrhea/Dysentery", "Pneumonia", "Other Infectious Diseases"),
        ),
        (
            "Non-communicable causes",
            (
                *_CANCERS,
                *_CIRCULATORY,
                "COPD",
                "Asthma",
                "Diabetes",
                "Cirrhosis",
                "Renal Failure",
                "Epilepsy",
                "Other Non-communicable Diseases",
            ),
        ),
        ("Injuries", _INJURIES),
        ("Maternal conditions", ("Maternal",)),
    ),
)

#: The grouped levels each label space is also scored at, finest first.
GROUPINGS: dict[str, tuple[Grouping, ...]] = {"phmrc_adult_gs34": (WHO_2022, CHU_LEVEL_3)}


def groupings_for(label_space: LabelSpace) -> tuple[Grouping, ...]:
    """The grouped levels of a label space (none for a label space without groupings)."""
    levels = GROUPINGS.get(label_space.id, ())
    for grouping in levels:
        grouping.check(label_space)
    return levels


def regroup(
    predictions: PredictionSet, label_space: LabelSpace, grouping: Grouping
) -> tuple[PredictionSet, LabelSpace]:
    """The prediction set over the grouping's groups: each group's probability is the sum of its
    causes'. Abstentions are dropped, so a threshold policy is applied to the grouped set
    afresh."""
    grouped = grouping.label_space(label_space)
    matrix = np.zeros((len(label_space), len(grouped)))
    for j, cause in enumerate(label_space.causes):
        matrix[j, grouped.index(grouping.cause_group[cause])] = 1.0
    provenance = replace(
        predictions.provenance,
        label_space_id=grouped.id,
        label_space_hash=grouped.hash,
        abstention_policy=None,
    )
    # Summing can land a hair above 1 in floating point; the contract wants [0, 1].
    probs = np.clip(predictions.probs @ matrix, 0.0, 1.0)
    return PredictionSet(predictions.record_ids, probs, provenance), grouped


def regroup_truth(truth: Mapping[str, str], grouping: Grouping) -> dict[str, str]:
    """Each record's reference group."""
    return {
        record: grouping.cause_group[cause]
        for record, cause in truth.items()
        if cause in grouping.cause_group
    }
