"""Interpretation of each prediction, from the final pipeline and its components (design §6).

Every function explains the cause the *pipeline* assigned (its top cause), so the parts read
together. Each is exact for the model it describes, and none claims to say why the death happened:

* **Combiner** (:func:`combiner_split`): a trained regression combiner scores each cause as a
  constant plus a weighted sum of its inputs' probabilities. So the log-odds of the top cause
  against the runner-up, ``log(p_top / p_second)``, splits exactly into one term per input plus
  the difference of the constants. Soft voting: each input's share of the averaged probability of
  the top cause. Other trained combiners: not split (``None``).
* **P3** (:func:`p3_questions`): XGBoost's own contribution output (D5), an exact split of the
  model's score for the top cause over its feature columns, summed over each question's indicator
  columns. It describes the model, not the death.
* **P4.1** (:func:`narrative_sentences`): sentence deletion (D6). Each sentence is removed in turn,
  the narrative embedded again by the same model, and the drop in P4.1's probability of the top
  cause measured.
* **Hosted model** (:func:`stated_reason`): the one-sentence rationale in its answer. What the
  model said, not evidence of how it decided.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

#: How many questions and sentences each record's interpretation names.
TOP_QUESTIONS = 5
TOP_SENTENCES = 2


def _rows_of(model: Any, causes: Sequence[str]) -> dict[str, int]:
    """For a fitted model, the estimator row (class code) of each cause it saw."""
    return {model.present[int(code)]: j for j, code in enumerate(model.estimator.classes_)}


def combiner_split(
    model: Any,
    soft_vote: bool,
    inputs: Sequence[np.ndarray],
    input_names: Sequence[str],
    causes: Sequence[str],
    top: int,
    second: int,
) -> dict[str, Any] | None:
    """One record's split. ``inputs`` are the record's input probability vectors, in order."""
    n_causes = len(causes)
    if soft_vote:
        total = sum(float(block[top]) for block in inputs)
        return {
            "measure": "share of the averaged probability of the top cause",
            "parts": {
                name: (float(block[top]) / total if total else 0.0)
                for name, block in zip(input_names, inputs, strict=True)
            },
        }
    estimator = getattr(model.estimator, "coef_", None)
    if estimator is None:
        return None
    rows = _rows_of(model, causes)
    if causes[top] not in rows or causes[second] not in rows:
        return None
    a, b = rows[causes[top]], rows[causes[second]]
    weights = model.estimator.coef_[a] - model.estimator.coef_[b]
    parts = {}
    for k, (name, block) in enumerate(zip(input_names, inputs, strict=True)):
        parts[name] = float(weights[k * n_causes : (k + 1) * n_causes] @ np.asarray(block))
    constant = float(model.estimator.intercept_[a] - model.estimator.intercept_[b])
    return {
        "measure": "log-odds of the top cause against the second, split by input",
        "against": causes[second],
        "parts": parts,
        "constant": constant,
        "total": sum(parts.values()) + constant,
    }


def p3_questions(
    estimator: Any,
    model: Any,
    features: np.ndarray,
    names: Sequence[str],
    causes: Sequence[str],
    targets: Sequence[int],
    question_text: dict[str, str],
) -> list[list[dict[str, Any]]]:
    """For each row of ``features`` (the kept columns), the questions that raised P3's score for
    the row's target cause most, with XGBoost's exact contributions summed per question."""
    import xgboost as xgb

    contributions = estimator.get_booster().predict(xgb.DMatrix(features), pred_contribs=True)
    rows = _rows_of(model, causes)
    groups: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        groups.setdefault(name.split("=", 1)[0], []).append(j)
    out = []
    for i, target in enumerate(targets):
        cause = causes[target]
        if cause not in rows:
            out.append([])
            continue
        values = contributions[i, rows[cause], :-1] if contributions.ndim == 3 else contributions[i]
        per_question = {q: float(values[idx].sum()) for q, idx in groups.items()}
        ranked = sorted(per_question.items(), key=lambda item: -item[1])[:TOP_QUESTIONS]
        out.append(
            [
                {"question": q, "text": _label(q, question_text), "contribution": round(v, 4)}
                for q, v in ranked
                if v > 0
            ]
        )
    return out


#: The encoded context groups, which are not questions.
CONTEXT_LABELS = {"sex": "Sex", "age": "Age band"}


def _label(group: str, question_text: dict[str, str]) -> str:
    return CONTEXT_LABELS.get(group) or question_text.get(group) or group


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_END.split(text.strip())]
    return [s for s in parts if s]


def narrative_sentences(
    texts: Sequence[str], probability_of_top: Any, base: Sequence[float]
) -> list[list[dict[str, Any]]]:
    """For each narrative, the sentences whose removal lowers P4.1's probability of the top cause
    most. ``probability_of_top(i, text)`` gives that probability for record ``i`` and a text."""
    out = []
    for i, text in enumerate(texts):
        parts = sentences(text) if text else []
        if len(parts) < 2:
            out.append([])
            continue
        drops = []
        for k, sentence in enumerate(parts):
            rest = " ".join(parts[:k] + parts[k + 1 :])
            drops.append((sentence, base[i] - float(probability_of_top(i, rest))))
        ranked = sorted(drops, key=lambda item: -item[1])[:TOP_SENTENCES]
        out.append([{"sentence": s, "drop": round(d, 4)} for s, d in ranked if d > 0])
    return out


def stated_reason(answer: dict[str, Any] | None) -> str:
    """The hosted model's own one-sentence rationale, when its answer has one."""
    if not answer:
        return ""
    try:
        content = json.loads(answer.get("content", ""))
    except (TypeError, ValueError):
        return ""
    reason = content.get("rationale") or ""
    return str(reason).strip()
