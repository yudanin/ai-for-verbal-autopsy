"""The deletion test's rules (plan M9 and appendix A.1 to A.4), as pure functions.

Nothing here calls a model. Given a case's narrative, its verbalised questionnaire and the
model's stored rationale, these functions say which sentences and which "yes" answers the
rationale cites, build the altered texts for each condition, and draw the samples. The rules are
the ones the appendix fixes; a change here is a change to the plan.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

# -- A.2: words ---------------------------------------------------------------------------------

#: Function words, and words that name the person, the setting or the reasoning rather than a
#: finding.
STOP_WORDS = frozenset(
    """
    a an the and or but of to in on at for with without by from as is was were be been being had
    has have having he she it they them his her its their this that these those which who whom
    what when where while than then there here into onto over under after before during about
    against between through up down out off very more most also not no nor only own same so too
    can could would should will shall may might must do does did done just
    deceased decedent patient person family death died die dying dead hospital hospit doctor
    told said points point toward towards indicate indicates indicating suggest suggests
    suggesting consistent likely cause causes underlying combination presence history known
    leading led resulting result
    """.split()
)

#: Suffixes stripped, one per word, first match, when at least :data:`MIN_STEM` letters remain.
SUFFIXES = (
    "ations", "ation", "ings", "ing", "edly", "ed", "ies", "es", "s", "ly", "ness", "ment", "ive",
    "al", "ic", "ous",
)  # fmt: skip
MIN_STEM = 4
MIN_WORD = 3


def stem(word: str) -> str:
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= MIN_STEM:
            return word[: -len(suffix)]
    return word


_STOP_STEMS: frozenset[str] = frozenset()


def content_stems(text: str | None) -> frozenset[str]:
    """The reduced content words of ``text`` (A.2)."""
    words = re.findall(rf"[a-z]{{{MIN_WORD},}}", (text or "").lower())
    stems = (stem(w) for w in words if w not in STOP_WORDS)
    # A stop word's inflected forms ("doctors", "suggested") are stop words too.
    return frozenset(s for s in stems if s not in STOP_WORDS and s not in _STOP_STEMS)


_STOP_STEMS = frozenset(stem(w) for w in STOP_WORDS)


# -- A.1: sentences -----------------------------------------------------------------------------

MIN_SENTENCE_WORDS = 3
_BOUNDARY = re.compile(r"(?<=[.!?;])\s+")


def split_sentences(narrative: str) -> list[str]:
    """Split after ".", "!", "?" or ";" and a space; a piece under 3 words joins the one before."""
    out: list[str] = []
    for piece in (p.strip() for p in _BOUNDARY.split(narrative or "")):
        if not piece:
            continue
        if out and len(piece.split()) < MIN_SENTENCE_WORDS:
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return out


def join_sentences(sentences: Sequence[str]) -> str:
    return " ".join(sentences)


# -- A.2: answers -------------------------------------------------------------------------------

YES_SUFFIX = ": yes"
#: A line that describes the finding of the answer above it.
FOLLOW_ON_PREFIX = "the "


def answer_items(questionnaire: str) -> list[tuple[int, list[int]]]:
    """The "yes" answers of a verbalised questionnaire: (line of the answer, lines it spans),
    where the span is the answer's line and the "the …" lines right after it."""
    lines = questionnaire.split("\n")
    items = []
    for i, line in enumerate(lines):
        if line.endswith(YES_SUFFIX):
            span = [i]
            j = i + 1
            while j < len(lines) and lines[j].startswith(FOLLOW_ON_PREFIX):
                span.append(j)
                j += 1
            items.append((i, span))
    return items


def delete_lines(questionnaire: str, items: Sequence[tuple[int, list[int]]]) -> str:
    lines = questionnaire.split("\n")
    drop = {j for _, span in items for j in span}
    return "\n".join(line for i, line in enumerate(lines) if i not in drop)


# -- A.3: random controls -----------------------------------------------------------------------


def control_seed(record_id: str, condition: str) -> int:
    """The first 8 hexadecimal digits of SHA-256 of "<record id>|<condition>"."""
    return int(hashlib.sha256(f"{record_id}|{condition}".encode()).hexdigest()[:8], 16)


def draw_uncited(n_items: int, cited: Sequence[int], record_id: str, condition: str) -> list[int]:
    """As many uncited positions as there are cited ones (fewer if fewer exist), sorted."""
    uncited = [i for i in range(n_items) if i not in set(cited)]
    k = min(len(cited), len(uncited))
    if k == 0:
        return []
    rng = np.random.default_rng(control_seed(record_id, condition))
    return sorted(int(i) for i in rng.choice(uncited, size=k, replace=False))


# -- the conditions -----------------------------------------------------------------------------

CITED_SENTENCES = "cited_sentences"
RANDOM_SENTENCES = "random_sentences"
CITED_ANSWERS = "cited_answers"
RANDOM_ANSWERS = "random_answers"
REPEAT = "repeat"
NO_NARRATIVE = "no_narrative"
#: In the plan's order: 1, 3 for 1, 2, 3 for 2, 4, 5.
CONDITIONS = (
    CITED_SENTENCES,
    RANDOM_SENTENCES,
    CITED_ANSWERS,
    RANDOM_ANSWERS,
    REPEAT,
    NO_NARRATIVE,
)
#: What P3.2 (no narrative) can take.
QUESTIONNAIRE_ONLY = (CITED_ANSWERS, RANDOM_ANSWERS, REPEAT)


@dataclass
class CaseConditions:
    """One case's altered inputs: condition -> (narrative, questionnaire), or None where the
    condition cannot be built (nothing cited, nothing uncited); and what was counted."""

    record_id: str
    inputs: dict[str, tuple[str | None, str] | None] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)


def build_conditions(
    record_id: str,
    narrative: str | None,
    questionnaire: str,
    rationale: str | None,
    conditions: Sequence[str] = CONDITIONS,
) -> CaseConditions:
    """The altered (narrative, questionnaire) pairs for one case. ``narrative`` is the text the
    run sent (None for a questionnaire-only arm); an emptied narrative is returned as ``""`` and
    the caller sends it as the run sends a case with no narrative."""
    out = CaseConditions(record_id)
    cited_words = content_stems(rationale)
    sentences = split_sentences(narrative) if narrative is not None else []
    cited_s = [i for i, s in enumerate(sentences) if content_stems(s) & cited_words]
    items = answer_items(questionnaire)
    lines = questionnaire.split("\n")
    cited_a = [k for k, (i, _) in enumerate(items) if content_stems(lines[i]) & cited_words]
    out.counts = {
        "sentences": len(sentences),
        "cited_sentences": len(cited_s),
        "yes_answers": len(items),
        "cited_answers": len(cited_a),
        "has_rationale": int(bool(rationale and rationale.strip())),
    }

    def without_sentences(drop: Sequence[int]) -> str:
        return join_sentences([s for i, s in enumerate(sentences) if i not in set(drop)])

    for condition in conditions:
        value: tuple[str | None, str] | None = None
        if condition == CITED_SENTENCES and narrative is not None and cited_s:
            value = (without_sentences(cited_s), questionnaire)
        elif condition == RANDOM_SENTENCES and narrative is not None and cited_s:
            drop = draw_uncited(len(sentences), cited_s, record_id, condition)
            out.counts["random_sentences"] = len(drop)
            value = (without_sentences(drop), questionnaire) if drop else None
        elif condition == CITED_ANSWERS and cited_a:
            value = (narrative, delete_lines(questionnaire, [items[k] for k in cited_a]))
        elif condition == RANDOM_ANSWERS and cited_a:
            drop = draw_uncited(len(items), cited_a, record_id, condition)
            out.counts["random_answers"] = len(drop)
            value = (
                (narrative, delete_lines(questionnaire, [items[k] for k in drop])) if drop else None
            )
        elif condition == REPEAT:
            value = (narrative, questionnaire)
        elif condition == NO_NARRATIVE and narrative is not None:
            value = ("", questionnaire)
        out.inputs[condition] = value
    return out


# -- A.4: samples -------------------------------------------------------------------------------


def draw(ids: Sequence[str], n: int, seed: int) -> list[str]:
    """``n`` ids without replacement from ``ids`` in sorted order, with ``default_rng(seed)``."""
    pool = sorted(ids)
    if n > len(pool):
        raise ValueError(f"cannot draw {n} from {len(pool)}")
    rng = np.random.default_rng(seed)
    return [pool[i] for i in rng.choice(len(pool), size=n, replace=False)]


def sample_hash(sample: object) -> str:
    return hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest()[:16]
