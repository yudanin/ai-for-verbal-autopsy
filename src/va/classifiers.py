"""The four-family selector P3 and P4.1 share: random search, selected inside each fold.

Each arm hands it a feature matrix: P3 its encoded answers, P4.1 its narrative embeddings. The
rules are those of docs/pipelines.md (P4.1) and HARNESS.md §6:

* **Families**, in tie-break order: penalised multinomial regression (ridge, ``lbfgs``), Random
  Forest, XGBoost and a small neural net (scikit-learn's ``MLPClassifier``). No class weighting.
* **Random search.** :data:`N_CANDIDATES` settings per family, drawn once from
  :data:`SEARCH_SEED` from the ranges in :data:`SEARCH_SPACES`. The same list is used in every
  fold, so it can be written into the pipeline card before any run.
* **Selection** uses the selection folds the runner passes. Each candidate is fitted on each
  fold's fit records and scored on its score records. The score is agreement with the reference
  cause, pooled over every score record, on the top cause with no cutoff. A tie goes to the
  candidate listed first: the earlier family, then the lower candidate number.
* **Each fit** has its own seed, derived from the search seed, the candidate and the fold, so a
  result does not depend on the order fits run in. The neural net scales its inputs inside the
  fit; the regression does not, because both arms' features are already on one scale and scaling
  them moves the penalty (see :func:`build_estimator`). A cause absent from a fit's records gets
  probability 0.
* **A candidate whose fit fails** on any fold is left out, and the failure is recorded. Warnings
  (for example, a fit that stopped before converging) are counted, not hidden.

scikit-learn and xgboost are optional dependencies (the ``classifiers`` extra), imported only when
a model is built.
"""

from __future__ import annotations

import hashlib
import math
import sys
import time
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

#: The families, in tie-break order: simpler first.
FAMILIES = ("logistic", "random_forest", "xgboost", "mlp")

#: Settings drawn per family.
N_CANDIDATES = 20

#: The seed the candidate lists are drawn from.
SEARCH_SEED = 0


class SelectionError(ValueError):
    """Selection cannot run, or no candidate survived it."""


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(10 ** rng.uniform(math.log10(low), math.log10(high)))


def _integer(rng: np.random.Generator, low: int, high: int) -> int:
    return int(rng.integers(low, high + 1))


def _choice(rng: np.random.Generator, options: Sequence[Any]) -> Any:
    return options[int(rng.integers(len(options)))]


#: How each family's searched settings are drawn. Everything else is fixed in
#: :func:`build_estimator`.
SEARCH_SPACES: dict[str, Callable[[np.random.Generator], dict[str, Any]]] = {
    "logistic": lambda rng: {"C": _log_uniform(rng, 1e-3, 1e2)},
    "random_forest": lambda rng: {
        "n_estimators": _integer(rng, 200, 1000),
        "max_features": _choice(rng, ("sqrt", "log2", 0.1, 0.3)),
        "min_samples_leaf": _integer(rng, 1, 10),
        "max_depth": _choice(rng, (None, 10, 20)),
    },
    "xgboost": lambda rng: {
        "n_estimators": _integer(rng, 100, 800),
        "learning_rate": _log_uniform(rng, 0.01, 0.3),
        "max_depth": _integer(rng, 2, 8),
        "min_child_weight": _log_uniform(rng, 0.5, 10.0),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "colsample_bytree": float(rng.uniform(0.3, 1.0)),
        "reg_lambda": _log_uniform(rng, 0.01, 10.0),
    },
    "mlp": lambda rng: {
        "hidden_layer_sizes": _choice(rng, ((64,), (128,), (256,), (128, 64))),
        "alpha": _log_uniform(rng, 1e-5, 1e-1),
        "learning_rate_init": _log_uniform(rng, 1e-4, 1e-2),
    },
}


@dataclass(frozen=True)
class Candidate:
    """One family with one set of searched settings."""

    family: str
    index: int
    params: tuple[tuple[str, Any], ...]

    @property
    def name(self) -> str:
        return f"{self.family}-{self.index:02d}"

    def settings(self) -> dict[str, Any]:
        return dict(self.params)

    def as_dict(self) -> dict[str, Any]:
        """A JSON-ready description, for the config hash, the selection log and the card."""
        settings = {k: list(v) if isinstance(v, tuple) else v for k, v in self.params}
        return {"name": self.name, "family": self.family, **settings}


def draw_candidates(
    n: int = N_CANDIDATES, seed: int = SEARCH_SEED, families: Sequence[str] = FAMILIES
) -> tuple[Candidate, ...]:
    """The candidate list: ``n`` settings per family, family by family, from one generator."""
    rng = np.random.default_rng(seed)
    candidates = []
    for family in families:
        for index in range(n):
            drawn = SEARCH_SPACES[family](rng)
            candidates.append(Candidate(family, index, tuple(sorted(drawn.items()))))
    return tuple(candidates)


def fit_seed(search_seed: int, candidate: Candidate, fold: str) -> int:
    """A fit's seed: fixed by the search seed, the candidate and the fold, not by run order."""
    digest = hashlib.sha256(f"{search_seed}|{candidate.name}|{fold}".encode()).digest()
    return int.from_bytes(digest[:4], "little") % (2**31 - 1)


def _refuse_xgboost_beside_torch(candidates: Sequence[Candidate]) -> None:
    """XGBoost crashes with a segmentation fault, not an exception, when torch is loaded in the
    same process, as on macOS with the pinned wheels. So an XGBoost candidate is refused loudly
    there, before the process can die mid-run. Embed narratives in their own process
    (``va embed narratives``) and fit in one where torch was never imported."""
    if "torch" in sys.modules and any(c.family == "xgboost" for c in candidates):
        raise SelectionError(
            "XGBoost cannot be fitted in a process where torch is loaded: the two crash together. "
            "Embed the narratives first (va embed narratives), then fit in a fresh process."
        )


def build_estimator(candidate: Candidate, seed: int) -> Any:
    """An unfitted estimator for ``candidate``, with the family's fixed settings."""
    settings = candidate.settings()
    if candidate.family == "logistic":
        from sklearn.linear_model import LogisticRegression

        # Ridge through lbfgs, on the features as they are. Measured on 3,614 PHMRC records and
        # 503 indicator columns (2026-09-27): elastic net through saga took 903 s per fit with the
        # inputs scaled and 123 s without, against 1.3 s here, and scaling *lowered* agreement
        # (0.396 scaled, 0.445 unscaled). Scaling a 0/1 indicator divides it by its standard
        # deviation, so a rare one is multiplied by about ten and the penalty stops reaching it —
        # the opposite of what a penalised fit is for. The neural net below keeps its scaler,
        # because gradient descent does better with scaled inputs (0.389 against 0.375).
        return LogisticRegression(solver="lbfgs", max_iter=5000, random_state=seed, **settings)
    if candidate.family == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(criterion="gini", n_jobs=1, random_state=seed, **settings)
    if candidate.family == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(tree_method="hist", n_jobs=1, random_state=seed, **settings)
    if candidate.family == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        mlp = MLPClassifier(max_iter=300, early_stopping=False, random_state=seed, **settings)
        return make_pipeline(StandardScaler(), mlp)
    raise SelectionError(f"unknown family {candidate.family!r}")


@dataclass
class FittedModel:
    """A fitted candidate that predicts over the whole label space."""

    candidate: Candidate
    causes: tuple[str, ...]
    #: The causes the fit's records held, in label-space order; the estimator's class codes.
    present: tuple[str, ...]
    #: ``None`` when the fit's records held a single cause, which is then always predicted.
    estimator: Any

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features)
        out = np.zeros((len(features), len(self.causes)))
        column = {cause: i for i, cause in enumerate(self.causes)}
        if self.estimator is None:
            out[:, column[self.present[0]]] = 1.0
            return out
        raw = np.asarray(self.estimator.predict_proba(features), dtype=np.float64)
        for j, code in enumerate(self.estimator.classes_):
            out[:, column[self.present[int(code)]]] = raw[:, j]
        totals = out.sum(axis=1, keepdims=True)
        if np.any(totals <= 0):
            raise SelectionError(f"{self.candidate.name} predicted no probability for a record")
        return out / totals


def fit_model(
    candidate: Candidate,
    features: np.ndarray,
    labels: Sequence[str],
    causes: Sequence[str],
    seed: int,
) -> FittedModel:
    """Fit ``candidate`` on labelled rows. Causes are coded by their order in the label space."""
    causes = tuple(causes)
    labels = list(labels)
    unknown = sorted(set(labels) - set(causes))
    if unknown:
        raise SelectionError(f"label(s) {unknown[:5]} are not in the label space")
    if not labels:
        raise SelectionError(f"{candidate.name} was given no records to fit on")
    _refuse_xgboost_beside_torch([candidate])
    seen = set(labels)
    present = tuple(c for c in causes if c in seen)
    if len(present) == 1:
        return FittedModel(candidate, causes, present, None)
    code = {cause: i for i, cause in enumerate(present)}
    estimator = build_estimator(candidate, seed)
    estimator.fit(np.asarray(features), np.array([code[label] for label in labels]))
    return FittedModel(candidate, causes, present, estimator)


@dataclass(frozen=True)
class Selection:
    """What selection chose, every candidate's score, and the winner's out-of-fold predictions."""

    chosen: Candidate
    #: Pooled agreement of every candidate that fitted on every fold, by name.
    scores: dict[str, float]
    #: The first error of every candidate that failed, by name.
    failures: dict[str, str]
    #: Warnings raised across each candidate's fits, by name.
    warning_counts: dict[str, int]
    record_ids: tuple[str, ...]
    #: The chosen candidate's probabilities for every record, in ``record_ids`` order, each from
    #: the fold that scored it.
    oof: np.ndarray
    #: The same for every candidate that fitted on every fold, by name, when the caller asked for
    #: them (``keep_probs``): an arm that chooses by more than agreement (P6.1, under the A6 rule)
    #: needs each candidate's probabilities, not only the winner's.
    probs: dict[str, np.ndarray] | None = None


def select(
    features: np.ndarray,
    labels: Sequence[str],
    record_ids: Sequence[str],
    folds: Sequence[tuple[Sequence[str], Sequence[str]]],
    causes: Sequence[str],
    *,
    candidates: Sequence[Candidate] | None = None,
    search_seed: int = SEARCH_SEED,
    n_jobs: int = 1,
    progress: Callable[[str], None] | None = None,
    name: str = "selection",
    keep_probs: bool = False,
) -> Selection:
    """Fit every candidate on every selection fold and choose the best by pooled agreement.

    ``features`` and ``labels`` are row-aligned with ``record_ids``. ``folds`` are
    ``(fit ids, score ids)`` pairs whose score ids cover every record exactly once. The order of
    ``candidates`` is the tie-break order; by default it is :func:`draw_candidates`'s list.

    ``progress``, when given, receives a line each time another tenth of the fits has finished,
    prefixed with ``name``: how many fits are done, the minutes so far and a rough estimate of
    the minutes left. With workers the count follows submission order, so it can lag a few fits
    behind what has really finished; it never runs ahead.
    """
    features = np.asarray(features)
    labels = list(labels)
    record_ids = tuple(str(r) for r in record_ids)
    causes = tuple(causes)
    if not (len(features) == len(labels) == len(record_ids)):
        raise SelectionError(
            f"{len(features)} feature rows, {len(labels)} labels and {len(record_ids)} record ids"
        )
    _check_folds(record_ids, folds)
    candidates = draw_candidates(seed=search_seed) if candidates is None else tuple(candidates)
    if not candidates:
        raise SelectionError("there are no candidates to select from")
    _refuse_xgboost_beside_torch(candidates)
    row = {r: i for i, r in enumerate(record_ids)}
    tasks = [
        (candidate, j, tuple(row[r] for r in fit_ids), tuple(row[r] for r in score_ids))
        for candidate in candidates
        for j, (fit_ids, score_ids) in enumerate(folds)
    ]
    run = [features, labels, causes, search_seed]
    tick = _Progress(progress, name, len(tasks))
    results = []
    if n_jobs == 1:
        for task in tasks:
            results.append(_fit_fold(task, *run))
            tick()
    else:
        from joblib import Parallel, delayed

        # A generator hands each result back as soon as it exists, in submission order, which is
        # what lets a 2,000-fit selection say where it is instead of going quiet for an hour.
        parallel = Parallel(n_jobs=n_jobs, return_as="generator")
        for result in parallel(delayed(_fit_fold)(task, *run) for task in tasks):
            results.append(result)
            tick()

    probs = {c.name: np.zeros((len(record_ids), len(causes))) for c in candidates}
    failures: dict[str, str] = {}
    warning_counts: Counter[str] = Counter()
    for (candidate, _, _, score_rows), (fold_probs, error, n_warnings) in zip(
        tasks, results, strict=True
    ):
        warning_counts[candidate.name] += n_warnings
        if error is not None:
            failures.setdefault(candidate.name, error)
            continue
        probs[candidate.name][list(score_rows)] = fold_probs

    truth = np.array(labels, dtype=object)
    names = np.array(causes, dtype=object)
    scores: dict[str, float] = {}
    chosen: Candidate | None = None
    for candidate in candidates:
        if candidate.name in failures:
            continue
        predicted = names[np.argmax(probs[candidate.name], axis=1)]
        scores[candidate.name] = float(np.mean(predicted == truth))
        if chosen is None or scores[candidate.name] > scores[chosen.name]:
            chosen = candidate
    if chosen is None:
        raise SelectionError(
            f"every candidate failed; first failures: {list(failures.items())[:3]}"
        )
    return Selection(
        chosen=chosen,
        scores=scores,
        failures=failures,
        warning_counts={name: n for name, n in warning_counts.items() if n},
        record_ids=record_ids,
        oof=probs[chosen.name],
        probs={n: p for n, p in probs.items() if n not in failures} if keep_probs else None,
    )


class _Progress:
    """Counts finished fits and speaks at every tenth of the total."""

    def __init__(self, progress: Callable[[str], None] | None, name: str, total: int) -> None:
        self.progress, self.name, self.total = progress, name, total
        self.done = 0
        self.next_mark = 10
        self.started = time.perf_counter()

    def __call__(self) -> None:
        self.done += 1
        if self.progress is None or self.total == 0:
            return
        percent = self.done * 100 // self.total
        if percent < self.next_mark:
            return
        elapsed = time.perf_counter() - self.started
        left = elapsed * (self.total - self.done) / self.done
        self.progress(
            f"{self.name}: {self.done} of {self.total} fits ({percent}%), "
            f"{elapsed / 60:.1f} min so far, about {left / 60:.0f} min left"
        )
        self.next_mark = (percent // 10 + 1) * 10


def _check_folds(
    record_ids: Sequence[str], folds: Sequence[tuple[Sequence[str], Sequence[str]]]
) -> None:
    if not folds:
        raise SelectionError("selection needs at least one fold")
    ids = set(record_ids)
    scored: Counter[str] = Counter()
    for fit_ids, score_ids in folds:
        if not (set(fit_ids) <= ids and set(score_ids) <= ids):
            raise SelectionError("a selection fold names records the selector was not given")
        if set(fit_ids) & set(score_ids):
            raise SelectionError("a selection fold scores a record it also fits on")
        scored.update(score_ids)
    if set(scored) != ids or any(n != 1 for n in scored.values()):
        raise SelectionError("the selection folds must score every record exactly once")


def _fit_fold(
    task: tuple[Candidate, int, tuple[int, ...], tuple[int, ...]],
    features: np.ndarray,
    labels: Sequence[str],
    causes: tuple[str, ...],
    search_seed: int,
) -> tuple[np.ndarray | None, str | None, int]:
    candidate, j, fit_rows, score_rows = task
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = fit_model(
                candidate,
                features[list(fit_rows)],
                [labels[i] for i in fit_rows],
                causes,
                fit_seed(search_seed, candidate, f"fold-{j}"),
            )
            fold_probs = model.predict_proba(features[list(score_rows)])
        except Exception as exc:  # noqa: BLE001 - a failed candidate is recorded and left out
            return None, f"{type(exc).__name__}: {exc}", len(caught)
    return fold_probs, None, len(caught)
