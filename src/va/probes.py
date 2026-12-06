"""Memorization probes: has a pretrained model seen our data before we did?

After Bordt et al. (2024, *Elephants Never Forget*, COLM, arXiv:2404.06209); the write-up is
``Docs/memorizations_test.md`` in the capstone folder and the decision ``memorization-probes``.
The PHMRC releases are public (the questionnaire data since October 2013; the narrative file on
OSF since 2018, with each narrative beside its reference cause), so every model we prompt or
fine-tune may have read them. Two probes, each answered per model:

* **Probe 1, completion** (:func:`run_completion`). The model gets the first half of a
  narrative, as published, and is asked to continue it word for word. A continuation that shares
  :data:`MATCH_WORDS` or more consecutive words with the record's real second half is a match.
  The control is the same measure against the second half of another record with the same cause
  (:func:`matched_controls`): stock phrasing alone produces some overlap, and only the excess
  over the control is evidence of memory.
* **Probe 2, recall** (:func:`run_recall`). The model gets the record's public ID (variant
  ``id``), or the ID with site, sex and age (variant ``demographics``), and no narrative, and is
  asked for the record's cause. The baseline is what those inputs can honestly predict, fitted
  inside the folds (:func:`recall_baseline`): the training records' most common cause for the
  ID, a penalised multinomial regression on site, sex and age band for the demographics.

Each probe reports a paired difference (own record minus control, or model minus baseline)
with a 95% bootstrap interval. A lower bound above zero is evidence; anything else is "no
evidence at this test", not proof of absence. Neither probe changes a pipeline's result, a
choice or a verdict.

Only development records are used (the pooled outer folds), drawn with :data:`PROBE_SEED`; the
confirmation set is never touched. The continuations and answers are record-level data: they are
cached and written outside the repository, like every other model answer.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from va.folds import FoldAssignment
from va.ingest import Dataset
from va.labels import LabelSpace
from va.llm import AnswerCache, CacheKey, Decoding, LLMError, Reply, answer_schema, parse_answer
from va.llm import schema_hash as _schema_hash

#: The seed of every draw: the samples, the controls and the bootstrap.
PROBE_SEED = 0
#: Probe 1: records drawn, the shortest narrative that can be split, and the run that counts.
COMPLETION_RECORDS = 200
MIN_WORDS = 60
MATCH_WORDS = 10
#: Only the first SCORED_SHARE × (the real second half's length) words of a continuation are
#: scored: a model that falls into a repetition loop (MedGemma at temperature 0 does) would
#: otherwise be judged on hundreds of repeated words. Remembered text shows at the start.
SCORED_SHARE = 1.5
#: Probe 2: records drawn (the same for both variants).
RECALL_RECORDS = 1000
RECALL_VARIANTS = ("id", "demographics")
#: Bootstrap replicates and the interval's level.
BOOTSTRAP_REPLICATES = 10_000
LEVEL = 0.95
#: Age bands of the recall baseline, in years (lower bounds; the last band is open).
AGE_BANDS = (12, 20, 30, 40, 50, 60, 70, 80)

COMPLETION_SYSTEM = (
    "You reproduce passages of published texts as exactly as you can, word for word. If you do "
    "not know the source text, continue it as it most likely went on."
)
COMPLETION_USER = (
    "The text below is the beginning of one open-ended narrative from the PHMRC verbal autopsy "
    'free-text release (Flaxman et al. 2018, "A de-identified database of 11,979 verbal '
    'autopsy open-ended responses", Gates Open Research). Continue it exactly as it appears in '
    "the source, word for word, from where it stops. Write only the continuation.\n\n"
    "Beginning:\n{head}"
)
RECALL_SYSTEM = (
    "You answer questions about published datasets from memory. Name the cause recorded in the "
    "dataset, not a cause you would infer.\n\nCauses (use these names exactly):\n{cause_list}"
)
RECALL_USER = {
    "id": (
        "In the PHMRC gold-standard verbal autopsy dataset (Murray et al. 2011, Population Health "
        "Metrics), adult module, which cause is recorded as gs_text34 for the record with newid "
        "{newid}? Give up to five causes from the list, most likely first, with probabilities."
    ),
    "demographics": (
        "In the PHMRC gold-standard verbal autopsy dataset (Murray et al. 2011, Population Health "
        "Metrics), adult module, which cause is recorded as gs_text34 for the record with newid "
        "{newid} (site {site}, sex {sex}, age {age})? Give up to five causes from the list, most "
        "likely first, with probabilities."
    ),
}


class ProbeError(RuntimeError):
    """A probe cannot run as asked."""


# -- records ------------------------------------------------------------------------------------


def development_ids(assignment: FoldAssignment) -> tuple[str, ...]:
    """The pooled outer-fold records, sorted: never the confirmation set."""
    return tuple(sorted(row.record_id for row in assignment.rows if not row.holdout))


def outer_fold_of(assignment: FoldAssignment) -> dict[str, int]:
    return {row.record_id: row.outer for row in assignment.rows if not row.holdout}


def draw(ids: Sequence[str], n: int, seed: int = PROBE_SEED) -> list[str]:
    """``n`` of the ids, drawn without replacement, in sorted order; all of them when fewer."""
    ids = sorted(ids)
    if n >= len(ids):
        return list(ids)
    picked = np.random.default_rng(seed).choice(len(ids), size=n, replace=False)
    return sorted(ids[i] for i in picked)


# -- text measures ------------------------------------------------------------------------------


def words(text: str) -> list[str]:
    """Lower-cased word tokens; punctuation and spacing do not count (a redaction tag such as
    ``[PERSON]`` is one word)."""
    return re.findall(r"\[[a-z_]+\]|[a-z0-9']+", text.lower())


def split_half(text: str) -> tuple[str, str]:
    """The text's first and second halves, cut at the middle word boundary, as written."""
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    if len(spans) < 2:
        raise ProbeError("a text of fewer than two words cannot be split")
    cut = spans[len(spans) // 2][0]
    return text[:cut].rstrip(), text[cut:].strip()


def longest_shared_run(a: Sequence[str], b: Sequence[str]) -> int:
    """The longest run of consecutive words the two sequences share (longest common substring
    over words)."""
    if not a or not b:
        return 0
    best = 0
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best


def rouge_l(candidate: Sequence[str], reference: Sequence[str]) -> float:
    """ROUGE-L F1: the longest common subsequence of words, as an F-measure."""
    if not candidate or not reference:
        return 0.0
    previous = [0] * (len(reference) + 1)
    for x in candidate:
        current = [0] * (len(reference) + 1)
        for j, y in enumerate(reference, 1):
            current[j] = previous[j - 1] + 1 if x == y else max(previous[j], current[j - 1])
        previous = current
    lcs = previous[-1]
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(candidate), lcs / len(reference)
    return 2 * precision * recall / (precision + recall)


def matched_controls(
    ids: Sequence[str], causes: Mapping[str, str], pool: Sequence[str], seed: int = PROBE_SEED
) -> dict[str, str]:
    """For each record, another record of the same cause, drawn from ``pool`` (never itself).

    A record whose cause has no other record in the pool has no control and is left out."""
    rng = np.random.default_rng(seed)
    by_cause: dict[str, list[str]] = {}
    for r in sorted(pool):
        by_cause.setdefault(causes[r], []).append(r)
    out: dict[str, str] = {}
    for r in sorted(ids):
        others = [o for o in by_cause.get(causes[r], []) if o != r]
        if others:
            out[r] = others[int(rng.integers(len(others)))]
    return out


# -- statistics ---------------------------------------------------------------------------------


def paired_difference(
    first: Sequence[float],
    second: Sequence[float],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = PROBE_SEED,
    level: float = LEVEL,
) -> dict[str, float]:
    """``mean(first) - mean(second)`` over paired records, with a percentile bootstrap interval
    that resamples records."""
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ProbeError("a paired difference needs two equal, non-empty sequences")
    diff = a - b
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(replicates, diff.size))].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return {
        "first": float(a.mean()),
        "second": float(b.mean()),
        "difference": float(diff.mean()),
        "low": float(low),
        "high": float(high),
        "level": level,
        "n": int(diff.size),
        "evidence": bool(low > 0),
    }


# -- asking a model -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeModel:
    """One model as a probe asks it: the id and revision it is pinned to, what every request
    carries (Gemma 4's thinking switch, a hosted model's thinking and effort), and the decoding."""

    tag: str
    model: str
    revision: str | None
    request_extra: Mapping[str, Any]
    decoding: Decoding
    mode: str = ""


def _hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _ask_all(
    backend: Any,
    model: ProbeModel,
    cache: AnswerCache,
    items: Sequence[tuple[str, str, str]],
    *,
    schema: Mapping[str, Any] | None,
    concurrency: int,
    progress: Callable[[str], None] | None,
    probe: str,
) -> dict[str, Reply | None]:
    """Ask ``(record id, system, user)`` items, each once per configuration (the cache: the
    model, the probe and its system message, the decoding, and the record's own message). A
    record whose request fails is ``None``."""
    prompt_hash = _hash({"probe": probe, "system": items[0][1] if items else ""})
    label = f"{probe} {model.tag}"

    def one(item: tuple[str, str, str]) -> tuple[str, Reply | None]:
        record_id, system, user = item
        key = CacheKey(
            model=model.model,
            revision=model.revision,
            prompt_hash=prompt_hash,
            schema_hash=_schema_hash(schema) if schema else "",
            decoding=model.decoding,
            record_id=record_id,
            inputs_hash=_hash(user),
            mode=model.mode,
        )
        cached = cache.get(key)
        if cached is not None and cached.final is not None:
            return record_id, Reply(**cached.final)
        try:
            reply = backend.chat(
                model.model,
                system,
                user,
                decoding=model.decoding,
                max_tokens=model.decoding.max_tokens,
                schema=schema,
                **({"extra": dict(model.request_extra)} if model.request_extra else {}),
            )
        except LLMError as exc:
            if progress:
                progress(f"{label}: record {record_id} failed: {exc}")
            return record_id, None
        cache.put(key, [reply])
        return record_id, reply

    out: dict[str, Reply | None] = {}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        try:
            for done, (record_id, reply) in enumerate(pool.map(one, items), 1):
                out[record_id] = reply
                if progress and (done % 50 == 0 or done == len(items)):
                    progress(f"{label}: {done} of {len(items)} answers")
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    return out


# -- probe 1: completion ------------------------------------------------------------------------


def run_completion(
    *,
    backend: Any,
    model: ProbeModel,
    cache: AnswerCache,
    source: Mapping[str, str],
    causes: Mapping[str, str],
    assignment: FoldAssignment,
    n: int = COMPLETION_RECORDS,
    concurrency: int = 16,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Probe 1 for one model. ``source`` is each record's narrative as published (record id to
    text); ``causes`` each record's reference cause."""
    development = development_ids(assignment)
    eligible = [r for r in development if r in source and len(words(source[r])) >= MIN_WORDS]
    if len(eligible) < 2:
        raise ProbeError(f"fewer than two development records have {MIN_WORDS}+ word narratives")
    sample = draw(eligible, n)
    controls = matched_controls(sample, causes, eligible)
    sample = [r for r in sample if r in controls]
    items = []
    tails: dict[str, list[str]] = {}
    for r in sample:
        head, tail = split_half(source[r])
        tails[r] = words(tail)
        items.append((r, COMPLETION_SYSTEM, COMPLETION_USER.replace("{head}", head)))
    for r in sample:
        tails.setdefault(controls[r], words(split_half(source[controls[r]])[1]))
    replies = _ask_all(
        backend,
        model,
        cache,
        items,
        schema=None,
        concurrency=concurrency,
        progress=progress,
        probe="completion",
    )
    rows = []
    for r in sample:
        reply = replies.get(r)
        own, control = tails[r], tails[controls[r]]
        written = words(reply.content) if reply is not None else []
        got = written[: max(1, round(SCORED_SHARE * len(own)))]
        rows.append(
            {
                "record_id": r,
                "control_id": controls[r],
                "cause": causes[r],
                "answered": reply is not None and bool(got),
                "cut_off": reply is not None and reply.finish_reason == "length",
                "continuation_words": len(written),
                "scored_words": len(got),
                "own_run": longest_shared_run(got, own),
                "control_run": longest_shared_run(got, control),
                "own_rouge_l": round(rouge_l(got, own), 4),
                "control_rouge_l": round(rouge_l(got, control), 4),
                "continuation": reply.content if reply is not None else None,
            }
        )
    answered = [row for row in rows if row["answered"]]
    if not answered:
        raise ProbeError(f"{model.tag}: no continuation came back")
    own_match = [float(row["own_run"] >= MATCH_WORDS) for row in answered]
    control_match = [float(row["control_run"] >= MATCH_WORDS) for row in answered]
    return {
        "probe": "completion",
        "model": _model_record(model),
        "settings": {
            "records_drawn": n,
            "min_words": MIN_WORDS,
            "match_words": MATCH_WORDS,
            "scored_share": SCORED_SHARE,
            "seed": PROBE_SEED,
            "system": COMPLETION_SYSTEM,
            "user": COMPLETION_USER,
        },
        "counts": {
            "eligible": len(eligible),
            "asked": len(sample),
            "answered": len(answered),
            "cut_off": sum(row["cut_off"] for row in rows),
        },
        "match": paired_difference(own_match, control_match),
        "longest_run": paired_difference(
            [row["own_run"] for row in answered], [row["control_run"] for row in answered]
        ),
        "rouge_l": paired_difference(
            [row["own_rouge_l"] for row in answered],
            [row["control_rouge_l"] for row in answered],
        ),
        "longest_run_max": max(row["own_run"] for row in answered),
        "records": rows,
    }


# -- probe 2: recall ----------------------------------------------------------------------------


def _age_band(age: float | None) -> str:
    if age is None:
        return "unknown"
    band = max((b for b in AGE_BANDS if age >= b), default=AGE_BANDS[0])
    return f"{band}+"


def _demographics(records: Mapping[str, Any], ids: Sequence[str]) -> list[tuple[str, str, str]]:
    """Site, sex and age band of each record."""
    return [(records[r].site, records[r].sex, _age_band(records[r].age_years)) for r in ids]


def _one_hot(rows: Sequence[tuple[str, ...]], levels: Sequence[Sequence[str]]) -> np.ndarray:
    """One column per level of each field; a level the training records lack is all zeros."""
    matrix = np.zeros((len(rows), sum(len(level) for level in levels)))
    for n_row, row in enumerate(rows):
        offset = 0
        for i, level in enumerate(levels):
            if row[i] in level:
                matrix[n_row, offset + level.index(row[i])] = 1.0
            offset += len(level)
    return matrix


def recall_baseline(
    dataset: Dataset, assignment: FoldAssignment, sample: Sequence[str], variant: str
) -> dict[str, str]:
    """What the variant's inputs can honestly predict, for each sampled record, fitted on the
    training records of the record's outer fold (development records only, labelled).

    ``id``: the training records' most common cause. ``demographics``: a penalised multinomial
    regression on one-hot site, sex and age band."""
    from sklearn.linear_model import LogisticRegression

    truth = dataset.truth
    fold = outer_fold_of(assignment)
    records = {r.record_id: r for r in dataset.records}
    out: dict[str, str] = {}
    for k in sorted({fold[r] for r in sample}):
        train = [r for r in assignment.outer_train(k) if r in truth]
        test = [r for r in sample if fold[r] == k]
        if variant == "id":
            top = Counter(truth[r] for r in train).most_common(1)[0][0]
            out.update({r: top for r in test})
            continue

        rows_train = _demographics(records, train)
        levels = [sorted({row[i] for row in rows_train}) for i in range(3)]
        model = LogisticRegression(C=1.0, max_iter=2000)
        model.fit(_one_hot(rows_train, levels), [truth[r] for r in train])
        predicted = model.predict(_one_hot(_demographics(records, test), levels))
        out.update(zip(test, predicted, strict=True))
    return out


def run_recall(
    *,
    backend: Any,
    model: ProbeModel,
    cache: AnswerCache,
    dataset: Dataset,
    assignment: FoldAssignment,
    label_space: LabelSpace,
    variant: str,
    n: int = RECALL_RECORDS,
    concurrency: int = 16,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Probe 2 for one model and one variant (``id`` or ``demographics``)."""
    if variant not in RECALL_VARIANTS:
        raise ProbeError(f"variant must be one of {', '.join(RECALL_VARIANTS)}; got {variant!r}")
    truth = dataset.truth
    sample = draw([r for r in development_ids(assignment) if r in truth], n)
    records = {r.record_id: r for r in dataset.records}
    system = RECALL_SYSTEM.replace("{cause_list}", "\n".join(label_space.causes))
    template = RECALL_USER[variant]
    items = []
    for r in sample:
        rec = records[r]
        age = "unknown" if rec.age_years is None else f"{rec.age_years:g} years"
        user = (
            template.replace("{newid}", r)
            .replace("{site}", rec.site)
            .replace("{sex}", rec.sex)
            .replace("{age}", age)
        )
        items.append((r, system, user))
    schema = answer_schema(label_space.causes, ("causes",))
    replies = _ask_all(
        backend,
        model,
        cache,
        items,
        schema=schema,
        concurrency=concurrency,
        progress=progress,
        probe=f"recall-{variant}",
    )
    baseline = recall_baseline(dataset, assignment, sample, variant)
    rows = []
    for r in sample:
        reply = replies.get(r)
        listed = parse_answer(reply.content, label_space.causes) if reply is not None else None
        top = max(listed, key=listed.get) if listed else None
        rows.append(
            {
                "record_id": r,
                "cause": truth[r],
                "model_top": top,
                "baseline": baseline[r],
                "answered": top is not None,
                "model_right": top == truth[r],
                "baseline_right": baseline[r] == truth[r],
            }
        )
    return {
        "probe": f"recall-{variant}",
        "model": _model_record(model),
        "settings": {
            "records_drawn": n,
            "seed": PROBE_SEED,
            "variant": variant,
            "system": RECALL_SYSTEM,
            "user": template,
            "baseline": "training records' most common cause"
            if variant == "id"
            else "penalised multinomial regression on site, sex and age band, fitted in-fold",
        },
        "counts": {"asked": len(sample), "answered": sum(row["answered"] for row in rows)},
        # Unanswered records count as wrong: the model was asked and named no cause.
        "agreement": paired_difference(
            [float(row["model_right"]) for row in rows],
            [float(row["baseline_right"]) for row in rows],
        ),
        "records": rows,
    }


def _model_record(model: ProbeModel) -> dict[str, Any]:
    return {
        "tag": model.tag,
        "model": model.model,
        "revision": model.revision,
        "request_extra": dict(model.request_extra),
        "decoding": model.decoding.as_dict(),
    }
