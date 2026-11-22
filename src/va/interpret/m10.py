"""M10: global surrogate for P3.2 Claude (plan §3, M10; question 2).

As decided in ``claude-p3-2-interpretability``: a ridge multinomial regression fitted to
Claude's stored P3.2 top causes from the coded answers (the indicator matrix P3 reads,
:func:`va.features.encode_answers`), cross-fitted over the five outer folds: fitted on four,
scored on the fifth. Fidelity, the share of held-out cases where the surrogate picks Claude's
cause, is reported first; coefficients (centred over causes) only where their sign agrees in all
five fits. A description of Claude's answers, never the reason for one, and not a clinical claim.
The regularisation is scikit-learn's default (C = 1), fixed, not tuned.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from va.features import encode_answers
from va.ingest import Dataset
from va.interpret import stats
from va.interpret.data import OUTER, Bundle

METHOD = "M10"
ROLE = "P3.2-claude"
C = 1.0
MAX_ITER = 2000
TOP = 8


def _fit(x: np.ndarray, labels: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(C=C, max_iter=MAX_ITER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x, labels)
    return model


def analyse(bundle: Bundle, dataset: Dataset, *, n_bootstrap: int = stats.N_BOOTSTRAP) -> dict:
    if bundle.set_name != OUTER or bundle.outer_fold is None:
        return {"result": {"status": "on the holdout: fit on the outer folds, score the holdout"}}
    features = encode_answers(dataset)
    row_of = {r: i for i, r in enumerate(dataset.record_ids)}
    x = features.values[[row_of[r] for r in bundle.record_ids]]
    labels = bundle.top(ROLE)
    predicted = np.empty(bundle.n, dtype=np.int64)
    coefs = []
    for f in sorted(set(bundle.outer_fold.tolist())):
        test = bundle.outer_fold == f
        model = _fit(x[~test], labels[~test])
        predicted[test] = model.predict(x[test])
        full = np.full((bundle.n_causes, x.shape[1]), np.nan)
        full[model.classes_] = model.coef_
        coefs.append(full - np.nanmean(full, axis=0, keepdims=True))
    agree = (predicted == labels).astype(np.float64)
    fidelity = stats.mean_intervals(agree, n_bootstrap=n_bootstrap)[0]
    stack = np.stack(coefs)  # fits x causes x features
    stable = np.all(np.isfinite(stack), axis=0) & (
        np.all(stack > 0, axis=0) | np.all(stack < 0, axis=0)
    )
    mean = np.where(stable, np.nanmean(stack, axis=0), 0.0)
    by_cause = []
    for c, cause in enumerate(bundle.label_space.causes):
        order = np.argsort(-np.abs(mean[c]))
        kept = [j for j in order[:TOP] if stable[c, j]]
        by_cause.append(
            {
                "cause": cause,
                "claude_assigned": int(np.sum(labels == c)),
                "stable_coefficients": int(stable[c].sum()),
                "largest": [
                    {"column": features.columns[j], "coefficient": float(mean[c, j])} for j in kept
                ],
            }
        )
    return {
        "result": {
            "pipeline": ROLE,
            "regularisation_C": C,
            "fidelity": fidelity,
            "claude_agreement": float(bundle.hits(ROLE).mean()),
            "surrogate_agreement_with_reference": float(np.mean(predicted == bundle.truth)),
            "by_cause": by_cause,
        }
    }


def holdout_fidelity(
    outer: Bundle, holdout: Bundle, dataset: Dataset, *, n_bootstrap: int = stats.N_BOOTSTRAP
) -> dict:
    """The surrogate fitted on every outer-fold case, scored on the holdout (plan §7.2)."""
    features = encode_answers(dataset)
    row_of = {r: i for i, r in enumerate(dataset.record_ids)}
    x_outer = features.values[[row_of[r] for r in outer.record_ids]]
    x_holdout = features.values[[row_of[r] for r in holdout.record_ids]]
    model = _fit(x_outer, outer.top(ROLE))
    predicted = model.predict(x_holdout)
    labels = holdout.top(ROLE)
    agree = (predicted == labels).astype(np.float64)
    return {
        "result": {
            "pipeline": ROLE,
            "regularisation_C": C,
            "fitted_on": f"{outer.n} outer-fold cases",
            "fidelity": stats.mean_intervals(agree, n_bootstrap=n_bootstrap)[0],
            "claude_agreement": float(holdout.hits(ROLE).mean()),
            "surrogate_agreement_with_reference": float(np.mean(predicted == holdout.truth)),
        }
    }


def summary(result: dict) -> list[str]:
    if "fidelity" not in result:
        return [result.get("status", "")]
    f = result["fidelity"]
    return [
        f"surrogate fidelity {100 * f['estimate']:.1f}% ({100 * f['low']:.1f} to "
        f"{100 * f['high']:.1f}) of held-out cases get Claude's cause; the surrogate agrees with "
        f"the reference on {100 * result['surrogate_agreement_with_reference']:.1f}% "
        f"(Claude {100 * result['claude_agreement']:.1f}%)"
    ]
