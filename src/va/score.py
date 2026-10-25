"""Scoring: every arm against the physician's cause, in both runs, and the H1 and H5 decisions.

The reference is the dataset's ``truth``: the physician cause of each labelled record
(:mod:`va.ingest`, HARNESS.md §8). Stored sets carry raw probabilities, and both runs are applied
here: the no-cutoff run, on which the hypotheses are decided, and the 0.4-cutoff run reported
beside it (HARNESS.md §4).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from va.cause_groups import Grouping, groupings_for, regroup, regroup_truth
from va.contract import PredictionSet, Provenance, Stage, validate
from va.cv import POOLED_FOLD_ID, ArmRun, RunError, oof_sets, pool_outer
from va.labels import LabelSpace
from va.metrics import ArmReport, evaluate
from va.metrics.agreement import individual_agreement
from va.metrics.csmf import chance_csmf_accuracy
from va.metrics.inference import H1Result, H5Result, h1_decision, h5_decision
from va.policy import ANSWER_ALWAYS, ThresholdPolicy

#: The two runs every arm is reported in. The first is the one the hypotheses are decided on.
RUNS = (ANSWER_ALWAYS, ThresholdPolicy())

#: ``model_id`` of the pooled comparator: each outer fold's best of A1–A3.
COMPARATOR_ID = "best-of-A1-A3"


@dataclass(frozen=True)
class LevelScores:
    """One arm in one run at a coarser grouping of the causes (va.cause_groups)."""

    key: str
    label: str
    n_groups: int
    outer: ArmReport
    holdout: ArmReport | None


@dataclass(frozen=True)
class ArmScores:
    """One arm in one run: the pooled outer-fold report, and the holdout report if any, and the
    same at each grouping level of the label space."""

    model_id: str
    policy: str
    outer: ArmReport
    holdout: ArmReport | None
    levels: tuple[LevelScores, ...] = ()

    def lines(self, *, levels: bool = False) -> list[str]:
        out = [f"outer    {self.outer.summary()}"]
        if self.holdout is not None:
            out.append(f"holdout  {self.holdout.summary()}")
        if levels:
            for level in self.levels:
                out.append(f"outer    [{level.label}] {level.outer.summary()}")
                if level.holdout is not None:
                    out.append(f"holdout  [{level.label}] {level.holdout.summary()}")
        return out


@dataclass(frozen=True)
class Decisions:
    """Each outer fold's comparator pick, and the H1 and H5 results for each A6 variant."""

    picks: tuple[str, ...]
    h1: dict[str, H1Result]
    h5: dict[str, H5Result]


def score_arm(
    run: ArmRun, truth: Mapping[str, str], label_space: LabelSpace
) -> tuple[ArmScores, ...]:
    """Score one arm's pooled outer-fold set, and its holdout set, in both runs."""
    pooled = pool_outer(run.outer, label_space)
    groupings = groupings_for(label_space)
    scores = []
    for policy in RUNS:
        holdout = None
        if run.holdout is not None:
            holdout = evaluate(policy.apply(run.holdout), truth, label_space)
        outer = evaluate(policy.apply(pooled), truth, label_space)
        levels = tuple(
            _level_scores(grouping, pooled, run.holdout, truth, label_space, policy)
            for grouping in groupings
        )
        scores.append(ArmScores(run.model_id, policy.name, outer, holdout, levels))
    return tuple(scores)


def _level_scores(
    grouping: Grouping,
    pooled: PredictionSet,
    holdout: PredictionSet | None,
    truth: Mapping[str, str],
    label_space: LabelSpace,
    policy: ThresholdPolicy,
) -> LevelScores:
    """One grouping level: the predictions summed into groups, the same policy applied to the
    grouped probabilities, and CCCSMF against the level's own chance (va.cause_groups)."""
    grouped_truth = regroup_truth(truth, grouping)
    chance = chance_csmf_accuracy(len(grouping.groups))

    def score(predictions: PredictionSet) -> ArmReport:
        grouped, space = regroup(predictions, label_space, grouping)
        return evaluate(policy.apply(grouped), grouped_truth, space, csmf_chance=chance)

    return LevelScores(
        key=grouping.key,
        label=grouping.label,
        n_groups=len(grouping.groups),
        outer=score(pooled),
        holdout=None if holdout is None else score(holdout),
    )


def pick_comparators(
    candidates: Mapping[str, ArmRun], truth: Mapping[str, str], label_space: LabelSpace
) -> tuple[str, ...]:
    """Each outer fold's best of A1–A3 (HARNESS.md §6).

    The pick is the candidate with the highest individual-level agreement on that outer fold's
    out-of-fold set, in the no-cutoff run: records the fold's model did not train on, and never
    the fold's test records. A tie goes to the candidate listed first.
    """
    if not candidates:
        raise RunError("there is no comparator candidate")
    runs = list(candidates.items())
    for _, run in runs:
        oof_sets(run)  # an arm without out-of-fold sets cannot be a comparator
    if (
        len({run.fold_scheme_hash for _, run in runs}) != 1
        or len({len(r.oof) for _, r in runs}) != 1
    ):
        raise RunError("comparator candidates must come from one fold file")
    picks = []
    for k in range(len(runs[0][1].oof)):
        if len({frozenset(run.oof[k].record_ids) for _, run in runs}) != 1:
            raise RunError(
                f"the candidates' out-of-fold sets for outer fold {k} cover different records"
            )
        best_name, best = runs[0][0], -1.0
        for name, run in runs:
            oof = ANSWER_ALWAYS.apply(validate(run.oof[k], label_space))
            reference = [truth[r] for r in oof.record_ids]
            score = individual_agreement(
                oof.top_cause(label_space), reference, oof.abstain
            ).agreement
            if score > best:
                best_name, best = name, score
        picks.append(best_name)
    return tuple(picks)


def pooled_comparator(
    candidates: Mapping[str, ArmRun], picks: Sequence[str], label_space: LabelSpace
) -> PredictionSet:
    """The pooled comparator: each outer fold's test records, predicted by that fold's pick.

    This is the pooled set HARNESS.md §1 allows to mix models. Its provenance names the picks in
    ``model_version`` and hashes each fold's model, version and config into ``config_hash``.
    """
    parts = []
    for k, name in enumerate(picks):
        part = candidates[name].outer[k]
        if part.provenance.stage is not Stage.OUTER:
            raise RunError(f"{name}'s set for outer fold {k} is not an outer-fold set")
        parts.append(validate(part, label_space))
    if len({p.provenance.fold_scheme_hash for p in parts}) != 1:
        raise RunError("the picked sets come from different fold schemes")
    if len({p.provenance.abstention_policy for p in parts}) != 1:
        raise RunError("the picked sets carry different abstention policies")
    ids = [r for part in parts for r in part.record_ids]
    repeated = sorted(r for r, n in Counter(ids).items() if n > 1)
    if repeated:
        raise RunError(f"record(s) {repeated[:5]} appear in more than one picked set")
    chosen = [
        [p.provenance.model_id, p.provenance.model_version, p.provenance.config_hash] for p in parts
    ]
    first = parts[0].provenance
    provenance = Provenance(
        model_id=COMPARATOR_ID,
        model_version="picks:" + ",".join(picks),
        label_space_id=label_space.id,
        label_space_hash=label_space.hash,
        stage=Stage.OUTER,
        config_hash=hashlib.sha256(json.dumps(chosen).encode("utf-8")).hexdigest()[:16],
        fold_scheme_hash=first.fold_scheme_hash,
        fold_id=POOLED_FOLD_ID,
        abstention_policy=first.abstention_policy,
    )
    pooled = PredictionSet(
        record_ids=tuple(ids),
        probs=np.vstack([part.probs for part in parts]),
        abstain=np.concatenate([part.abstain for part in parts]),
        provenance=provenance,
    )
    return validate(pooled, label_space)


def decide(
    family: Mapping[str, ArmRun],
    candidates: Mapping[str, ArmRun],
    truth: Mapping[str, str],
    label_space: LabelSpace,
) -> Decisions:
    """Pick each fold's comparator, pool every set, and run the H1 and H5 decisions.

    ``family`` maps each member of the H1 family (``"P6.1"``, ``"P6.2"``) to its run, and
    ``candidates`` maps A1–A3 to theirs, in the order ties are broken.
    """
    picks = pick_comparators(candidates, truth, label_space)
    comparator = ANSWER_ALWAYS.apply(pooled_comparator(candidates, picks, label_space))
    predictions = {
        name: ANSWER_ALWAYS.apply(pool_outer(run.outer, label_space))
        for name, run in family.items()
    }
    return Decisions(
        picks=picks,
        h1=h1_decision(predictions, comparator, truth, label_space),
        h5=h5_decision(predictions, comparator, truth, label_space),
    )
