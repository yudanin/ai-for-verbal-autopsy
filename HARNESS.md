# The harness

Shared policy every arm inherits. Pipeline cards point here instead of restating it —
five students, ten cards and fifteen weeks otherwise means ten drifting copies of the
abstention rule.

Status: M1. The output contract, the plugin interface, the metric layer and the abstention
policy exist; the sections marked *(M2)*, *(M3)* … describe decisions already taken but not
yet implemented.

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

## 3. Folds

Generated once, cause-stratified, duplicate-aware; written to `data/folds/folds_v1.csv`
with a `.meta.yaml` and a hash. Every pipeline card cites the same hash, which is what
makes A6 − A3 a paired difference with a confidence interval rather than two unrelated
numbers. Implemented in `va/folds.py`; `va folds show <path>` prints any fold file, and
reading one re-checks its hash.

Four properties, and why each is there:

| Property | Why |
|---|---|
| **Grouped** — duplicates and near-duplicates share a `group` and always land in the same fold | A near-duplicate split across the boundary lets a model train on a record's twin and score its sibling. It raises every arm's number and looks like success; no metric would reveal it |
| **Stratified** — causes spread across folds as evenly as the counts allow | With 35 causes and at most 876 labels, unstratified folds leave whole causes absent from some folds, and per-cause rates are undefined there |
| **Nested** — inner folds are written into the file, not regenerated at run time | An inner split that is not in the hashed artifact is not reproducible |
| **Hashed** — over the assignment *and* the configuration | A changed knob is a changed scheme. Reading a file whose content no longer matches its recorded hash is refused, because every result produced against the old hash has stopped being comparable |

**Rare causes.** A cause with fewer records than folds cannot reach every fold. That is
arithmetic, not a bug. `thin_strata()` reports which strata are missing from which folds,
and `coverage_report()` prints it, so it is stated rather than discovered later when a
per-cause rate turns out to be undefined.

**The stratum column is a code, not a cause name.** Folds are cause-stratified, so the
stratum *is* the cause — and a fold file carrying cause names is a table of record id to
cause of death, which is the labelled dataset itself. The CSV therefore holds an opaque
integer, and the code-to-cause map is written to the meta file only when the caller passes
`public_strata=True`. True for PHMRC; false for the RHSP extract, whose fold file is not
committed at all. See DATA_POLICY.md.

**Holdout size is 20% by default and is a pre-registration decision, not a default to
inherit.** At n = 876 it costs about 175 labels; if the 876/236 question resolves to 640,
it costs 128 and leaves 512 for everything else. Confirm the number before the first fold
file is cut, because re-cutting folds mid-study breaks the pairing this section exists to
protect.

## 4. Abstention and thresholds

One policy, applied to every arm identically, living in `va/policy.py`. The 0.4 probability
cutoff used by the anchor study is a parameter of that policy, not a setting inside
InterVA or InSilicoVA. Engines emit `abstain=False` throughout; the policy layer sets it
via `PredictionSet.with_abstain()`, and refuses a set whose flags are already set — two
rules in one table is the failure this prevents.

Indeterminate output is a first-class endpoint, not a failure mode: undetermined cases are
NCD-enriched (Chu 2025, ch. 5), so dropping them biases evaluation toward easy causes.

**Causes are mapped before the threshold is applied, not after.** P1 and P2 emit ~61 WHO
2016 causes that map down to our target list. Suppose two source causes each hold 0.30 and
both collapse into one of ours: before mapping the record abstains, after mapping it answers
at 0.60. The order changes results, so it is fixed here — an arm maps into the target label
space, emits the contract, and only then does the policy layer threshold it. The threshold
applies to the causes we actually report.

**Abstention counts as disagreement in the primary agreement number.** Excluding abstained
records would let an arm win by abstaining on everything hard. Coverage and the conditional
agreement among answered records are reported beside it, so nothing is hidden — but the
headline number is over all records.

## 5. Metrics

Defined once, used by every arm and every report:

- individual-level agreement with the physician-assigned cause (never "accuracy");
- CSMF accuracy;
- CCCSMF (chance-corrected), where an uninformative arm sits at ~0;
- per-cause sensitivity, always with its denominator;
- calibration: reliability curves and ECE, reported for all arms (H4).

Four choices are pinned here, because each one changes the numbers:

| Choice | Pinned as | Why |
|---|---|---|
| CSMF definition | probability-aggregated (mean of the vectors) | What openVA computes for InterVA-5 and InSilicoVA, so our numbers compare to the anchor study's 88%/83%. Defined identically for every arm, since all emit full vectors. Assignment-based counts are reported as a secondary view. |
| Abstention | counts as disagreement | See §4. |
| Per-cause rates | withheld below 10 reference records | A sensitivity of 0.33 on n=3 is noise printed as a number. The denominator is always shown. |
| Paired intervals | 10,000 bootstrap replicates, records resampled jointly, seed recorded | Both arms scored the same records under the same fold file, so the difference is paired. Resampling independently would widen the interval for nothing. |

### What "chance" means, and what it does not

The chance floor for CCCSMF is **0.632**. It is *not* the CSMF accuracy of an uninformative
prediction against any particular truth — that number depends entirely on the true cause
distribution:

| True CSMF (34 causes) | CSMF accuracy of a uniform prediction |
|---|---|
| All deaths one cause | ~0.03 |
| Perfectly uniform | 1.00 |

0.632 is an **expectation**: the mean CSMF accuracy of a uniform prediction against a true
CSMF drawn at random from the simplex, in the limit of many causes. Simulation puts it at
0.6374 for 34 causes and 0.6351 for 64, converging on 1 − 1/e from above. A *randomly drawn*
predicted CSMF sits near 0.50, not 0.632 — the two are often confused.

Acceptance test for the metric layer: the null pipelines, over many simulated true CSMFs.
Mean CCCSMF must sit at ~0 and mean individual agreement at ~1/C. An earlier version of this
document stated the test as a single-dataset assertion of 0.632; that would have failed on
real data or passed by luck.

## 6. Hypotheses and decision rules

Settled 2026-09-05. The reasoning is in
[docs/pipelines.md](docs/pipelines.md#decisions-taken--2026-09-05); this section is the
operative form the harness and the reports follow.

**H1 family.** Two comparisons, both primary: P6.1 versus the best of A1–A3, and P6.2 versus
the best of A1–A3. **Holm** correction across the family — smaller p-value at 0.025, larger
at 0.05 only if the first passes. Both differences reported as **97.5% confidence
intervals**.

**The comparator is pinned.** "Best of A1–A3" is the arm with the highest individual-level
agreement *on the development folds*, selected once, before any outer-fold or holdout run.
It is not re-picked if the holdout ranking differs.

**H1 margin: 3 percentage points** of individual-level agreement, from Chu 2025 (tuned
LightGBM 0.665 to best fusion 0.695).

**H1 is reported as a three-way outcome, not a binary one.** We are underpowered for a
3-point effect: at n = 876 and α = 0.025, power is roughly 20–30%, and the smallest
difference detectable at 80% power is about 5–6 points. Inflating the margin to what we can
detect would be a number chosen for our convenience, so the margin stays at 3 and the
decision rule absorbs the uncertainty:

| 97.5% CI for (A6 − best of A1–A3) | Conclusion |
|---|---|
| Lower bound above 3 points | **Superiority.** H1 supported. |
| Upper bound below 3 points | **Ruled out.** A relevant gain does not exist here. |
| Interval spans 3 points | **Inconclusive.** Report the estimate and interval; not a null. |

The power calculation and its discordance assumption belong in the pre-registration. The
discordance rate is the only unknown in it — measure it early on PHMRC.

**A6 selection rule.** One metric selects, the other constrains:

> The A6 variant is selected on development folds by individual-level agreement, among
> variants whose CSMF accuracy is no more than 5 percentage points below the comparator's.

**H5 CSMF constraint: 5 percentage points.** Set by what the field already tolerates, not by
what we hope to achieve — the anchor study reports 88% (InterVA-5) against 83% (InSilicoVA)
on our own populations, and openVA ships both. Selection uses point estimates on development
folds; H5 uses the interval on outer folds and holdout, requiring the lower bound of the CSMF
difference to sit above −5 points.

**CSMF intervals are bootstrapped, not taken across folds.** Five outer folds give five
numbers — too thin. Bootstrap records within the pooled out-of-fold predictions, resampling
the same records for both arms so the comparison stays paired. Report CCCSMF alongside:
CSMF accuracy floors near 0.632 for random assignment, so 5 points near the top of that scale
is a larger real difference than it looks.

## 7. Calibration *(M3)*

Per-arm, fitted on training folds only, reported for every arm. `calibratedVA`
(Fiksel & Datta) is the off-the-shelf option for H4.

## 8. Reference standard

Physician-assigned cause, eligible Rakai subset. It is roughly 45% chance-corrected
concordant with clinical gold standards (Lozano et al. 2011), so an arm that disagrees
with it is not thereby wrong. All language is *agreement*, never *accuracy*.

## 9. Reproducibility

Seeds, pinned versions and config hashes travel in provenance. Quantisation stacks are
platform-specific: bitsandbytes/NF4 is CUDA-only, MLX uses a different scheme, so a Mac
run and a cloud run are not the same experiment. Do not split folds across platforms.

## 10. Pipeline cards *(M6)*

`proposed → frozen → evaluated`. The harness reads the machine-readable header and
refuses confirmatory runs against a card that is still `proposed`. The diff between
`proposed` and `frozen` is the audit trail of what selection chose.
