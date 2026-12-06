"""M8: narrative word lens (plan §3, M8; question 4, descriptive only).

PHMRC's 679 ``word_*`` columns (stemmed word indicators in the released data; no pipeline uses
them) for the cases P6.1.4 rescued (right where P3 was wrong). For each cause with at least
:data:`MIN_RESCUED` rescued cases, each word's share among the rescued cases against its share
among all cases of that cause, with a paired-bootstrap interval for the difference. A word that
stands out is an association, not a clinical sign, and not evidence that a model used it; a word
that names a diagnosis the family heard during earlier care is reported as such.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from va.interpret import stats
from va.interpret.data import Bundle, InterpretError
from va.interpret.scope import COMPARATOR

METHOD = "M8"
FUSION = "P6.1.4"
MIN_RESCUED = 10
TOP_WORDS = 10
ID_COLUMN = "newid"


def read_words(path: str | Path, record_ids: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    """The ``word_*`` indicators of ``record_ids`` from the IHME release, rows in that order."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = [c for c in (reader.fieldnames or []) if c.startswith("word_")]
        if not columns or ID_COLUMN not in (reader.fieldnames or []):
            raise InterpretError(f"{path} has no {ID_COLUMN} or no word_* columns")
        wanted = set(record_ids)
        rows = {
            row[ID_COLUMN]: [float(row[c] or 0) > 0 for c in columns]
            for row in reader
            if row[ID_COLUMN] in wanted
        }
    missing = [r for r in record_ids if r not in rows]
    if missing:
        raise InterpretError(f"{len(missing)} case(s) are not in {path}: {missing[:5]}")
    return np.array([rows[r] for r in record_ids], dtype=np.float64), columns


def analyse(
    bundle: Bundle, words_file: str | Path, *, n_bootstrap: int = stats.N_BOOTSTRAP
) -> dict:
    words, names = read_words(words_file, bundle.record_ids)
    y = bundle.truth
    rescued = bundle.hits(FUSION) & ~bundle.hits(COMPARATOR)
    causes = [c for c in range(bundle.n_causes) if np.sum(rescued & (y == c)) >= MIN_RESCUED]
    out = []
    for c in causes:
        in_cause = (y == c).astype(np.float64)
        in_rescued = (rescued & (y == c)).astype(np.float64)
        rows = np.flatnonzero(in_cause)
        w_sub, r_sub, c_sub = words[rows], in_rescued[rows], in_cause[rows]

        def difference(
            weights: np.ndarray, rows=rows, w_sub=w_sub, r_sub=r_sub, c_sub=c_sub
        ) -> np.ndarray:
            sub = weights[rows]
            wr, wc = sub * r_sub, sub * c_sub
            return (wr @ w_sub) / max(wr.sum(), 1e-12) - (wc @ w_sub) / max(wc.sum(), 1e-12)

        intervals = stats.statistic_intervals(difference, bundle.n, n_bootstrap=n_bootstrap)
        share_rescued = (r_sub @ w_sub) / r_sub.sum()
        share_cause = (c_sub @ w_sub) / c_sub.sum()
        order = np.argsort(-np.array([i["estimate"] for i in intervals]))
        out.append(
            {
                "cause": bundle.label_space.causes[c],
                "cases": int(in_cause.sum()),
                "rescued": int(in_rescued.sum()),
                "words": [
                    {
                        "word": names[j].removeprefix("word_"),
                        "share_rescued": float(share_rescued[j]),
                        "share_cause": float(share_cause[j]),
                        "difference": intervals[j],
                    }
                    for j in order[:TOP_WORDS]
                ],
            }
        )
    return {"result": {"fusion": FUSION, "min_rescued": MIN_RESCUED, "by_cause": out}}


def summary(result: dict) -> list[str]:
    lines = []
    for row in result["by_cause"]:
        stand_out = [
            f"{w['word']} {100 * w['share_rescued']:.0f}% vs {100 * w['share_cause']:.0f}%"
            for w in row["words"][:5]
            if w["difference"]["low"] > 0
        ]
        lines.append(f"{row['cause']:<30} {row['rescued']:>3} rescued: " + ", ".join(stand_out))
    return lines
