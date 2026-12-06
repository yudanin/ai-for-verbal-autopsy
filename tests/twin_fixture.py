"""A small data file in the format twin's layout, for harness tests. CI has no real data.

Each labelled record answers "yes" to the question of its cause's position and "no" to the
others, so a test arm can recover the cause from the answers.
"""

from __future__ import annotations

import csv
from pathlib import Path

#: Three of rakai_study34's causes.
CAUSES = ("Malaria", "HIV/AIDS/TB", "Cardiac disease")
QUESTIONS = ("3E100", "3E200", "3E300")
CONTEXT = (
    "sid",
    "study",
    "site",
    "module",
    "physician_reviewed",
    "physician_cause",
    "year",
    "sex",
    "age_years",
)
HEADER = (*CONTEXT, *QUESTIONS, "narrative")


def rows(n_per_cause: int = 20, n_undetermined: int = 4, n_unreviewed: int = 6) -> list[dict]:
    """Labelled records first, cause by cause, then Undetermined, then unreviewed records.

    Every seventh record has no narrative.
    """
    out: list[dict] = []

    def add(cause_index: int | None, reviewed: bool, cause: str) -> None:
        i = len(out) + 1
        answers = {q: ("yes" if cause_index == j else "no") for j, q in enumerate(QUESTIONS)}
        out.append(
            {
                "sid": f"RAK-{i:05d}",
                "study": "format-twin",
                "site": "rakai",
                "module": "adult",
                "physician_reviewed": "1" if reviewed else "0",
                "physician_cause": cause,
                "year": "2015",
                "sex": "female" if i % 2 else "male",
                "age_years": str(20 + i % 60),
                **answers,
                "narrative": "" if i % 7 == 0 else f"narrative for record {i}",
            }
        )

    for c, cause in enumerate(CAUSES):
        for _ in range(n_per_cause):
            add(c, True, cause)
    for _ in range(n_undetermined):
        add(None, True, "Undetermined")
    for _ in range(n_unreviewed):
        add(None, False, "")
    return out


def write_data_file(
    path: Path, records: list[dict] | None = None, header: tuple[str, ...] = HEADER
) -> Path:
    records = rows() if records is None else records
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for record in records:
            writer.writerow([record.get(column, "") for column in header])
    return path


def write_codebook(path: Path, header: tuple[str, ...] = HEADER) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            ["variable", "question", "module", "type", "coding", "interva4_indicators", "note"]
        )
        for column in header:
            writer.writerow([column, "", "", "", "", "", ""])
    return path
