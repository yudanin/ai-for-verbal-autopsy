"""M5: combiner internals (plan §3, M5; question 3; optional).

The combiners were not saved, so P6.1.4's combiner is refitted for each outer fold exactly as the
run fitted it: the candidate the selection rule chose (from the stored selection log and the
search seed), fitted on the inputs' out-of-fold sets for that fold's training cases in the stored
order, with the run's refit seed. The refit is accepted only if it reproduces the stored outer-fold
probabilities; otherwise it would be a different model and is not read.

What is read: for a logistic combiner, the coefficient each cause's score puts on each input's
probability for that same cause, and the size of each input's coefficient block; for a tree
combiner (XGBoost), the gain each input's columns carry. Own-cause coefficients are kept where
their sign agrees in every logistic fold.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from va.classifiers import draw_candidates, fit_model, fit_seed
from va.contract import PredictionSet
from va.interpret.data import InterpretError, run_directory, run_file
from va.interpret.scope import FUSION_INPUTS, SCOPE
from va.labels import LabelSpace
from va.store import _read_set

METHOD = "M5"
FUSION = "P6.1.4"
INPUTS = FUSION_INPUTS[FUSION]
#: Largest difference from the stored probabilities a refit may show and still count as the same
#: model: floating-point noise only.
TOLERANCE = 1e-9


def _set(results, role, scheme, name, space) -> PredictionSet:
    return _read_set(run_directory(results, SCOPE[role], scheme) / name, space)


def _aligned(source: PredictionSet, ids) -> np.ndarray:
    row = {r: i for i, r in enumerate(source.record_ids)}
    return source.probs[[row[r] for r in ids]]


def refit_fold(
    results: str | Path, scheme: str, truth: dict[str, str], space: LabelSpace, k: int
) -> dict:
    selection = run_file(results, FUSION, scheme, "selection.json")
    if selection is None:
        raise InterpretError(f"{FUSION} has no stored selection log")
    fold_id = f"outer-{k}"
    fit = next(f for f in selection["fits"] if f["fold_id"] == fold_id)
    seed = selection["config"]["search_seed"]
    chosen = fit["chosen"]["name"]
    if fit["chosen"]["family"] == "soft_vote":
        return {"fold": fold_id, "chosen": chosen, "reproduced": True, "note": "nothing fitted"}
    candidate = next(c for c in draw_candidates(seed=seed) if c.name == chosen)
    if candidate.as_dict() != fit["chosen"]:
        raise InterpretError(f"{fold_id}: {chosen} drawn now differs from the stored settings")
    train_ids = _set(results, FUSION, scheme, f"oof-{k}.npz", space).record_ids
    stored = _set(results, FUSION, scheme, f"outer-{k}.npz", space)
    x_train = np.hstack(
        [_aligned(_set(results, r, scheme, f"oof-{k}.npz", space), train_ids) for r in INPUTS]
    )
    x_test = np.hstack(
        [
            _aligned(_set(results, r, scheme, f"outer-{k}.npz", space), stored.record_ids)
            for r in INPUTS
        ]
    )
    model = fit_model(
        candidate,
        x_train,
        [truth[r] for r in train_ids],
        space.causes,
        fit_seed(seed, candidate, f"refit/{fold_id}"),
    )
    gap = float(np.max(np.abs(model.predict_proba(x_test) - stored.probs)))
    out = {
        "fold": fold_id,
        "chosen": chosen,
        "family": candidate.family,
        "max_difference_from_stored": gap,
        "reproduced": gap <= TOLERANCE,
    }
    if out["reproduced"]:
        out["reading"] = read_model(model, space)
    return out


def read_model(model, space: LabelSpace) -> dict:
    k = len(space)
    estimator = model.estimator
    cause_of_class = [model.present[int(code)] for code in estimator.classes_]
    if model.candidate.family == "logistic":
        coef = np.asarray(estimator.coef_)
        own = {}
        for row, cause in enumerate(cause_of_class):
            c = space.causes.index(cause)
            own[cause] = {name: float(coef[row, j * k + c]) for j, name in enumerate(INPUTS)}
        norms = {
            name: float(np.linalg.norm(coef[:, j * k : (j + 1) * k]))
            for j, name in enumerate(INPUTS)
        }
        total = sum(norms.values())
        return {
            "own_cause_coefficient": own,
            "block_norm": norms,
            "block_norm_share": {n: v / total for n, v in norms.items()},
        }
    if model.candidate.family == "xgboost":
        gain = estimator.get_booster().get_score(importance_type="total_gain")
        by_input = dict.fromkeys(INPUTS, 0.0)
        for feature, value in gain.items():
            by_input[INPUTS[int(feature.removeprefix("f")) // k]] += value
        total = sum(by_input.values())
        return {"total_gain_share": {n: v / total for n, v in by_input.items()}}
    return {"note": f"no reading for the {model.candidate.family} family"}


def analyse(results: str | Path, scheme: str, truth: dict[str, str], space: LabelSpace) -> dict:
    folds = [refit_fold(results, scheme, truth, space, k) for k in range(5)]
    logistic = [f for f in folds if f.get("family") == "logistic" and f["reproduced"]]
    stable = {}
    for cause in space.causes:
        rows = [f["reading"]["own_cause_coefficient"].get(cause) for f in logistic]
        if not rows or any(r is None for r in rows):
            continue
        stable[cause] = {}
        for name in INPUTS:
            values = [r[name] for r in rows]
            stable[cause][name] = {
                "mean": float(np.mean(values)),
                "sign_agrees_in_all_logistic_folds": all(v > 0 for v in values)
                or all(v < 0 for v in values),
            }
    return {
        "result": {
            "fusion": FUSION,
            "inputs": list(INPUTS),
            "folds": folds,
            "logistic_folds": [f["fold"] for f in logistic],
            "own_cause_coefficient_across_logistic_folds": stable,
        }
    }


def summary(result: dict) -> list[str]:
    if "final_model" in result:
        f = result["final_model"]
        return [f"final model {f['chosen']}: reproduced={f['reproduced']}"]
    if "folds" not in result:
        return [result.get("status", "")]
    lines = []
    for f in result["folds"]:
        line = f"{f['fold']}: {f['chosen']} reproduced={f['reproduced']}"
        if "max_difference_from_stored" in f:
            line += f" (max difference {f['max_difference_from_stored']:.1e})"
        reading = f.get("reading", {})
        share = reading.get("block_norm_share") or reading.get("total_gain_share")
        if share:
            line += "; share by input: " + ", ".join(
                f"{n} {100 * v:.0f}%" for n, v in share.items()
            )
        lines.append(line)
    stable = result["own_cause_coefficient_across_logistic_folds"]
    for name in result["inputs"]:
        n = sum(1 for c in stable.values() if c[name]["sign_agrees_in_all_logistic_folds"])
        positive = sum(
            1
            for c in stable.values()
            if c[name]["sign_agrees_in_all_logistic_folds"] and c[name]["mean"] > 0
        )
        lines.append(f"  {name}: own-cause sign stable for {n} causes ({positive} positive)")
    return lines
