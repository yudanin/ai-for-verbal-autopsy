"""The coded responses as a feature matrix, for P3 and any later arm that reads them.

WHO 2012 export coding has five states per question: ``yes``, ``no``, ``dk``, ``ref`` and empty.
Each question becomes **three indicator columns** — yes, no, and asked-but-unknown (``dk`` or
``ref``) — and an empty answer is all three zero. Three reasons for that shape:

* **No imputation.** Every column is 0 or 1, so the four classifier families read the same
  matrix. A single column per question with a missing value would force an imputation choice,
  and scikit-learn's random forest cannot take NaN at all.
* **Empty is information.** The questionnaire skips questions, so an empty answer usually means
  "not asked because an earlier answer ruled it out". That is different from "asked, unknown",
  and the encoding keeps them apart.
* **Permutation stays meaningful.** A question's three columns move together
  (:mod:`va.explain`): shuffling one alone would make states that cannot occur, such as yes and
  no at once.

Sex and the study's age bands are coded responses too, so they are columns as well. Site and
year are not: they are not clinical, and an arm should not learn which site a death came from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from va.ingest import Dataset
from va.population import AGE_BANDS, age_band

#: The answer states that become their own indicator. Empty is all three zero.
YES, NO, UNKNOWN = "yes", "no", "unknown"
STATES = (YES, NO, UNKNOWN)

#: WHO 2012 answers that count as asked-but-unknown.
UNKNOWN_ANSWERS = frozenset({"dk", "ref"})

#: Groups that are not questions. A record that has only these has answered nothing.
CONTEXT_GROUPS = ("sex", "age")


@dataclass(frozen=True)
class FeatureMatrix:
    """A numeric matrix, its column names, and the groups a permutation must move together."""

    values: np.ndarray
    columns: tuple[str, ...]
    #: Group name to the column indices that belong to it: one group per question.
    groups: dict[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        if self.values.shape[1] != len(self.columns):
            raise ValueError(f"{self.values.shape[1]} columns of values, {len(self.columns)} names")

    @property
    def group_names(self) -> tuple[str, ...]:
        return tuple(self.groups)

    @property
    def question_columns(self) -> np.ndarray:
        """The columns that come from questions, so sex and age alone do not count as answers."""
        columns = [
            index
            for name, indices in self.groups.items()
            if name not in CONTEXT_GROUPS
            for index in indices
        ]
        return np.array(columns, dtype=int)


def encode_answers(dataset: Dataset) -> FeatureMatrix:
    """Encode a dataset's coded responses, sex and age band as indicator columns."""
    answers = dataset.answers()
    n_records, n_questions = answers.shape
    columns: list[str] = []
    groups: dict[str, tuple[int, ...]] = {}
    blocks: list[np.ndarray] = []

    for q, question in enumerate(dataset.questions):
        answer = np.char.strip(np.char.lower(answers[:, q]))
        block = np.zeros((n_records, len(STATES)), dtype=np.float64)
        block[:, 0] = answer == YES
        block[:, 1] = answer == NO
        block[:, 2] = np.isin(answer, sorted(UNKNOWN_ANSWERS))
        start = len(columns)
        columns.extend(f"{question}={state}" for state in STATES)
        groups[question] = tuple(range(start, len(columns)))
        blocks.append(block)

    sex = np.array([str(record.sex).strip().lower() for record in dataset.records])
    sex_block = np.zeros((n_records, 2), dtype=np.float64)
    sex_block[:, 0] = sex == "female"
    sex_block[:, 1] = sex == "male"
    start = len(columns)
    columns.extend(["sex=female", "sex=male"])
    groups["sex"] = tuple(range(start, len(columns)))
    blocks.append(sex_block)

    bands = [age_band(record.age_years) for record in dataset.records]
    band_block = np.zeros((n_records, len(AGE_BANDS)), dtype=np.float64)
    for b, band in enumerate(AGE_BANDS):
        band_block[:, b] = [value == band.label for value in bands]
    start = len(columns)
    columns.extend(f"age={band.label}" for band in AGE_BANDS)
    groups["age"] = tuple(range(start, len(columns)))
    blocks.append(band_block)

    return FeatureMatrix(np.hstack(blocks), tuple(columns), groups)


def informative_columns(values: np.ndarray) -> np.ndarray:
    """Which columns vary in these records. Decided per fit, never over the whole dataset."""
    return values.min(axis=0) != values.max(axis=0)
