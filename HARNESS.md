# The harness

Shared policy every arm inherits. Pipeline cards point here instead of restating it —
five students, ten cards and fifteen weeks otherwise means ten drifting copies of the
abstention rule.

Status: M0. The output contract and the plugin interface exist; the sections marked
*(M1)*, *(M2)* … describe decisions already taken but not yet implemented.

## 1. The output contract

Every arm returns the same object: for each record, a probability vector over the label
space, an abstention flag, and provenance. Implemented in `va/contract.py`; enforced by
`validate()`, which is called on the way out of every pipeline.

Rules, and why each one is there:

| Rule | Why |
|---|---|
| One column per cause, in label-space order | Column *k* must mean the same cause in every arm's output |
| Finite, non-negative, sums to 1 (±1e-6) | Metrics and calibration assume a distribution |
| Record ids unique within a set | A duplicated record double-counts in CSMF |
| Label-space hash recorded and checked | A cause list edited under a stored result must not silently compare |
| Stage declared on every prediction | Dev-fold numbers must never be reportable as outer-fold numbers |
| `oof`/`outer` require a `fold_id` | A prediction that cannot say which fold held it out cannot be shown to be leak-free |
| `predict` forbids a `fold_id` | At deployment there are no folds |
| One model, one config, one label space per set | Provenance is meaningless if a set is a mixture |

## 2. Evaluation tiers

Three tiers, plus deployment. Nested CV: the inner loop selects, the outer loop measures.

1. **Development folds** (`Stage.DEV`) — tuning and model selection. Not reportable.
2. **Outer folds** (`Stage.OUTER`) — the honest dev-time estimate. 5 outer folds.
3. **Sequestered holdout** (`Stage.HOLDOUT`) — touched once, after the analysis plan locks.

`Stage.OOF` is the out-of-fold matrix: row *i* comes from a model that did not train on
record *i*, stitched across inner folds by `contract.stack_oof()`. It is the only input a
meta-learner (P6.1, P7) may train on, enforced by `pipelines.require_oof()`.

P1/P2 need no out-of-fold treatment: they do not train on our labels. That is what
`Capabilities.trains=False` declares, and it is a claim the harness reads, not a comment.

Standard phrasing for tables and cards: *selected on development folds (tuning/selection
data) via nested cross-validation.*

## 3. Folds *(M2)*

Generated once, cause-stratified, duplicate-aware; written to `data/folds/folds_v1.csv`
with a `.meta.yaml` and a hash. Every pipeline card cites the same hash, which is what
makes A6 − A3 a paired difference with a confidence interval rather than two unrelated
numbers.

Fold files hold record ids and fold numbers only — see DATA_POLICY.md.

## 4. Abstention and thresholds *(M1)*

One policy, applied to every arm identically, living in `va/policy/`. The 0.4 probability
cutoff used by the anchor study is a parameter of that policy, not a setting inside
InterVA or InSilicoVA. Engines emit `abstain=False` throughout; the policy layer sets it
via `PredictionSet.with_abstain()`.

Indeterminate output is a first-class endpoint, not a failure mode: undetermined cases are
NCD-enriched (Chu 2025, ch. 5), so dropping them biases evaluation toward easy causes.

## 5. Metrics *(M1)*

Defined once, used by every arm and every report:

- individual-level agreement with the physician-assigned cause (never "accuracy");
- CSMF accuracy;
- CCCSMF (chance-corrected), where random assignment sits at ~0;
- calibration: reliability curves and ECE, reported for all arms (H4).

Acceptance test for the metric layer: the null pipelines. Random assignment must give
CCCSMF ≈ 0 and CSMF accuracy ≈ 0.632 — the number that shows why CSMF accuracy alone
cannot be a headline metric.

## 6. Calibration *(M3)*

Per-arm, fitted on training folds only, reported for every arm. `calibratedVA`
(Fiksel & Datta) is the off-the-shelf option for H4.

## 7. Reference standard

Physician-assigned cause, eligible Rakai subset. It is roughly 45% chance-corrected
concordant with clinical gold standards (Lozano et al. 2011), so an arm that disagrees
with it is not thereby wrong. All language is *agreement*, never *accuracy*.

## 8. Reproducibility

Seeds, pinned versions and config hashes travel in provenance. Quantisation stacks are
platform-specific: bitsandbytes/NF4 is CUDA-only, MLX uses a different scheme, so a Mac
run and a cloud run are not the same experiment. Do not split folds across platforms.

## 9. Pipeline cards *(M6)*

`proposed → frozen → evaluated`. The harness reads the machine-readable header and
refuses confirmatory runs against a card that is still `proposed`. The diff between
`proposed` and `frozen` is the audit trail of what selection chose.
