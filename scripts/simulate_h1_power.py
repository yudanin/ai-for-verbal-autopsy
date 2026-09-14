"""Simulate how often each H1 verdict fires, through the functions that decide it.

HARNESS.md §6 and docs/pipelines.md §2 quote these numbers. The power helper in
``va.metrics.inference`` is a normal approximation; this checks it against the decision path
itself — ``paired_bootstrap``, ``bootstrap_p_above_margin``, ``holm`` and ``h1_outcome`` — as
the pre-registration runs them.

Each simulated study draws per-record outcomes for a comparator (agreement 0.45) and for the
two A6 variants. Each variant disagrees with the comparator on 35% of records and differs
from it by a stated true difference; the two variants are independent given the comparator.
The variant reported gets a 97.5% paired interval and a one-sided margin p-value from the same
replicates, and Holm runs over both variants' p-values at the pre-registered level.

Usage (about two minutes on 12 cores at the defaults):

    uv run python scripts/simulate_h1_power.py --studies 2000 --n-bootstrap 2000
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool

import numpy as np

from va.metrics.inference import (
    H1_MARGIN,
    Outcome,
    bootstrap_p_above_margin,
    h1_outcome,
    holm,
    minimum_effect_for_superiority,
    paired_bootstrap,
    superiority_power,
)

AGREEMENT = 0.45
DISCORDANCE = 0.35

#: Records H1 is decided on: the non-holdout records, pooled across the outer folds (HARNESS.md
#: §2). About 700 of 876 labels after the 20% holdout; 512 of 640.
N_DECIDING = 700
N_DECIDING_IF_640 = 512
EFFECT_80 = round(minimum_effect_for_superiority(N_DECIDING, DISCORDANCE), 3)
EFFECT_80_IF_640 = round(minimum_effect_for_superiority(N_DECIDING_IF_640, DISCORDANCE), 3)

#: (records, true difference for the variant reported, true difference for the other variant)
SCENARIOS = [
    (N_DECIDING, 0.00, 0.00),
    (N_DECIDING, 0.03, 0.00),
    (N_DECIDING, 0.03, 0.03),
    (N_DECIDING, 0.06, 0.00),
    (N_DECIDING, 0.06, 0.06),
    (N_DECIDING, 0.09, 0.00),
    (N_DECIDING, 0.09, 0.09),
    (N_DECIDING, EFFECT_80, 0.00),
    (N_DECIDING, EFFECT_80, EFFECT_80),
    (N_DECIDING_IF_640, EFFECT_80_IF_640, 0.00),
    (N_DECIDING_IF_640, EFFECT_80_IF_640, EFFECT_80_IF_640),
]


def _variant(comparator: np.ndarray, difference: float, rng: np.random.Generator) -> np.ndarray:
    """Per-record outcomes for a variant with the set discordance and true difference."""
    p10 = (DISCORDANCE + difference) / 2  # variant right, comparator wrong
    p01 = (DISCORDANCE - difference) / 2  # comparator right, variant wrong
    outcome = comparator.copy()
    right = comparator == 1
    outcome[right] = (rng.random(int(right.sum())) >= p01 / AGREEMENT).astype(float)
    outcome[~right] = (rng.random(int((~right).sum())) < p10 / (1 - AGREEMENT)).astype(float)
    return outcome


def _study(args: tuple[int, float, float, int, int]) -> tuple[bool, bool, bool]:
    n, difference, other_difference, study, n_bootstrap = args
    rng = np.random.default_rng(
        [n, round(difference * 10_000), round(other_difference * 10_000), study]
    )
    comparator = (rng.random(n) < AGREEMENT).astype(float)
    variant = _variant(comparator, difference, rng)
    other = _variant(comparator, other_difference, rng)

    interval = paired_bootstrap(variant, comparator, n_bootstrap=n_bootstrap, seed=study)
    p_variant = bootstrap_p_above_margin(variant, comparator, n_bootstrap=n_bootstrap, seed=study)
    p_other = bootstrap_p_above_margin(
        other, comparator, n_bootstrap=n_bootstrap, seed=study + 1_000_000
    )
    decision = {r.name: r.rejected for r in holm({"variant": p_variant, "other": p_other})}
    return (
        h1_outcome(interval, superior=decision["variant"]) is Outcome.SUPERIOR,
        h1_outcome(interval) is Outcome.SUPERIOR,
        interval.high < H1_MARGIN,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--studies", type=int, default=2000)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()

    print(
        f"studies={args.studies} n_bootstrap={args.n_bootstrap} agreement={AGREEMENT} "
        f"discordance={DISCORDANCE} cpus={os.cpu_count()}"
    )
    print(
        "| n | true difference | other variant | P(superior), Holm | "
        "P(97.5% lower bound > margin) | P(ruled out) | superiority_power() | max SE |"
    )
    print("|---|---|---|---|---|---|---|---|")
    with Pool() as pool:
        for n, difference, other in SCENARIOS:
            jobs = [
                (n, difference, other, study, args.n_bootstrap) for study in range(args.studies)
            ]
            rates = np.array(pool.map(_study, jobs), dtype=float).mean(axis=0)
            se = float(np.sqrt(rates * (1 - rates) / args.studies).max())
            helper = superiority_power(difference, n, DISCORDANCE)
            print(
                f"| {n} | {difference:.3f} | {other:.3f} | {rates[0]:.3f} | {rates[1]:.3f} | "
                f"{rates[2]:.3f} | {helper:.3f} | {se:.3f} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
