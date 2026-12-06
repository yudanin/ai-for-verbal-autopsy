# The harness

Shared policy every arm inherits. Pipeline cards point here instead of restating it —
five students, ten cards and fifteen weeks otherwise means ten drifting copies of the
abstention rule.

Status: M2. The output contract, the plugin interface, the metric layer, the abstention
policy and fold construction exist; the sections marked *(M3)*, *(M4)* … describe decisions
already taken but not yet implemented.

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
| One model, one config, one label space per set | Provenance is meaningless if a set is a mixture. The one exception is the pooled outer-fold set H1 and H5 are decided on (§2) |

## 2. Evaluation tiers

Three tiers, plus deployment. Nested CV: the inner loop selects, the outer loop measures.

1. **Development folds** (`Stage.DEV`) — the inner folds of each outer fold: tuning, model
   selection, and the choice of the comparator and of each A6 variant's configuration (§6).
   Not reportable.
2. **Outer folds** (`Stage.OUTER`) — the honest estimate, and the records the confirmatory
   tests use. 5 outer folds, each with 5 inner folds. (P4.2 compares its configurations on one
   inner split per outer fold, then fits the chosen one on all five with a fixed epoch count, for
   its out-of-fold predictions; docs/pipelines.md §5.) H1 and H5 (§6) are decided once, on the
   outer-fold predictions pooled across all 5 folds: every non-holdout record, about 700 at
   n = 876 and 512 at n = 640. The M3 runner pools each arm's per-fold sets into one set per
   arm, because `h1_decision()` and `h5_decision()` compare one arm with another; `stack_oof()`
   below is for `Stage.OOF` only. That pooled set is the one exception to §1's one-model rule —
   each outer fold tunes its own configurations and picks its own comparator — so M3 records
   each fold's model, config hash and pick beside it, and reports name them.
3. **Sequestered holdout** (`Stage.HOLDOUT`) — touched once, after the analysis plan locks.
   It is predicted once, by one final pick and fit. The selection procedure runs once more, on
   all non-holdout records with their outer folds as the selection folds: the comparator pick,
   each A6 variant's configuration and P4.2's search (docs/pipelines.md §5). Every trained arm
   is then fit once more, in its chosen configuration, on all non-holdout records. This is the
   usual final model of nested cross-validation, and the one that would be deployed. It is
   reported as a confirmation — the estimate and its 97.5% interval, read on the no-cutoff run
   like the decision, with the 0.4-cutoff run beside it — and carries no second test.

   **Since 2026-10-08 it is called the confirmation set** (`holdout-confirmation-set` in
   docs/decisions.md). On PHMRC it was not touched once: the team saw its scores while choosing
   the prompted arms' models, prompt versions and thinking modes. A check found that every such
   choice is the same when made on the pooled outer folds alone, apart from three ties. From that
   date, choices between configurations are made on the pooled outer folds, and the confirmation
   set is read once, for the chosen configuration only. Code and stored runs keep `holdout`.

`Stage.OOF` is the out-of-fold matrix: row *i* comes from a model that did not train on
record *i*, stitched across inner folds by `contract.stack_oof()`. It is the only input a
meta-learner (P6.1, P7) may train on, enforced by `pipelines.require_oof()`.

**One arm makes none.** P6.3 declares `Capabilities.makes_oof=False` (docs/decisions.md
`p6-3-no-oof`): nothing is trained on its outputs, and every figure it reports reads its
outer-fold and holdout sets. The runner then builds no out-of-fold set for it, the store records
`n_oof: 0`, and `cv.oof_sets()` refuses it wherever out-of-fold sets are read — as a comparator
candidate or as a meta-learner's input — so it cannot be stacked by accident. An untrained arm
cannot make that declaration; its out-of-fold set costs nothing.

**Whether P1/P2 train depends on the data.** On WHO-instrument data they do not: InterVA-5's
built-in knowledge base needs no labels, so they need no out-of-fold treatment, and
`Capabilities.trains=False` declares it. On PHMRC data there is no such mode — openVA's PHMRC path
requires training records and fits `interVA_train` — so the arms there are
`Capabilities.trains=True`, are fitted per fold like any other trained arm, and do get out-of-fold
sets (`va/pipelines/openva_phmrc.py`, docs/decisions.md `phmrc-conventional-arms-train`). Either
way the declaration is a claim the harness reads, not a comment: a `trains=False` arm handed labels
raises, and a `trains=True` arm is refitted inside every fold the runner asks for.

Standard phrasing for tables and cards: *selected on development folds (tuning/selection
data) via nested cross-validation.*

**The runner enforces these boundaries** (`va/cv.py`). A fit receives only the records, and the
labels, of its own training partition. Each outer-fold set must cover exactly `outer_test(k)`,
each out-of-fold set (when the arm makes one) exactly `outer_train(k)`, and the holdout set
exactly the holdout, which only the final model predicts. Every set carries the fold file's hash as `fold_scheme_hash`, and
the fold file must cover exactly the data file's labelled records under the same label space.
Engines return raw probabilities; `va/score.py` applies both runs. One boundary stays a
convention: nothing stops a second run from predicting the holdout again. Downstream, two more
checks apply. `stack_oof()` refuses out-of-fold parts that do not share one
`fold_scheme_hash`. In §6,
`h1_decision()` and `h5_decision()` refuse sets that are not outer-fold sets of the no-cutoff run,
that hold an abstained record, that cover different records, or that do not share one non-blank
`fold_scheme_hash`.

## 3. Folds

Generated once, cause-stratified, group-aware; written as `folds_v1.csv` with a `.meta.yaml`
and a hash — under `data/folds/` for a public label space, and beside the data, outside the
working tree, for a private extract (see the stratum column below). Every pipeline card cites
the same hash, which is what makes A6 − A3 a paired difference with a confidence interval
rather than two unrelated numbers. Implemented in `va/folds.py`; `va folds show <path>` prints
any fold file, and reading one re-checks its hash. The `N` in `folds_vN` numbers the scheme; the
`version` in the meta file is the file format (`FOLD_FILE_VERSION`), a separate number.

"Generated once" is enforced, not merely stated: `write_folds()` refuses to overwrite an
existing scheme unless asked explicitly. Replacing a file already cited by a card, or already
used to produce stored results, is what makes a paired comparison quietly stop being one —
write `folds_v2` instead and let the two hashes record that something changed.

Four properties, and why each is there:

| Property | Why |
|---|---|
| **Grouped** — duplicates and near-duplicates share a `group` and always land in the same fold | A near-duplicate split across the boundary lets a model train on a record's twin and score its sibling. It raises every arm's number and looks like success; no metric would reveal it |
| **Stratified** — causes spread across folds as evenly as the counts allow | With the 34-cause study list (`study34`) and at most 876 labels, unstratified folds leave whole causes absent from some folds, and per-cause rates are undefined there. (`phmrc_adult_gs34` is a different 34-cause list, for the PHMRC data.) |
| **Nested** — 5 inner folds per outer fold, written into the file, not regenerated at run time | An inner split that is not in the hashed artifact is not reproducible |
| **Hashed** — over the assignment *and* the configuration | A changed knob is a changed scheme. Reading a file whose assignment or configuration no longer matches its recorded hash is refused, because every result produced against the old hash has stopped being comparable. A change to how the hash is computed takes a new fold-file version, so an older file is refused by its version instead |

**Grouping is supplied, not detected.** `build_folds` takes `groups` from the caller and
defaults to one group per record, so today the scheme is group-*aware*, not duplicate-aware.
Near-duplicate detection does not exist anywhere yet; it is an ingest task, unowned.

**Rare causes.** A cause with fewer records than folds cannot reach every fold. That is
arithmetic, not a bug. `thin_strata()` reports which strata are missing from which folds,
and `coverage_report()` prints it, so it is stated rather than discovered later when a
per-cause rate turns out to be undefined. `strata_missing_from_holdout()` does the same for
the holdout, where a cause with one or two records gets no record at all; the coverage report
and the meta file both show it.

**The stratum column is a code, not a cause name — and the code is not a protection.** Folds
are cause-stratified, so the stratum *is* the cause. The CSV holds an integer code, and the
code-to-cause map is written to the meta file only when the caller passes
`public_strata=True`, which `FoldConfig` allows only for a public label space. The code is the
cause's position among the causes that occur in the data, sorted by name, so anyone who knows
or can guess that list can reverse it: a fold file for private data is a table of record id to
cause of death either way. So a private fold file is never committed. The data guard allows a
committed fold file only when its meta file names a public label space
(`FoldConfig(label_space=…)`; today only `phmrc_adult_gs34`) and the pair is in the exact form
`write_folds` writes. DATA_POLICY.md lists the guard's full rule, what it cannot check, and the
stratum-name rules `validate_folds` applies.

**Holdout size: 20%, pre-registered.** At n = 876 it costs about 175 labels; if the 876/236
question resolves to 640, it costs 128 and leaves 512 for everything else — including the H1
and H5 decisions, which use only the non-holdout records (§2). A smaller holdout buys little: at
n = 876, no holdout at all lowers the superiority threshold only from 9.9 to 9.2 points, and no
affordable size makes the holdout confirmation precise enough to test the 3-point margin. Its
job is an untouched check of the final model. The size is fixed before the first fold file is
cut, because re-cutting folds mid-study breaks the pairing this section exists to protect.

## 4. Abstention and thresholds

One policy, applied to every arm identically, living in `va/policy.py`. The 0.4 probability
cutoff used by the anchor study is a parameter of that policy, not a setting inside
InterVA or InSilicoVA. Engines emit `abstain=False` throughout; the policy layer sets it
via `PredictionSet.with_abstain()`, and refuses a set whose flags are already set — two
rules in one table is the failure this prevents.

Indeterminate output is a first-class endpoint, not a failure mode: undetermined cases are
NCD-enriched (Chu 2025, ch. 5), so dropping them biases evaluation toward easy causes.

**Which rule applies where.** Abstention counts as **disagreement** in the all-records
agreement number: excluding abstained records would let an arm win by abstaining on
everything hard. Coverage and the conditional agreement among answered records are reported
beside it, so nothing is hidden — but the main number is over all records. Per-cause
sensitivity and CCC are **conditional on answering**, with coverage printed beside them —
this follows the field's convention, where "Undetermined" is its own outcome rather than a
wrong answer, and it stops a per-cause rate being dragged to zero by a policy decision rather
than by the model. `discordance()` uses the same rule; for the power calculation it is
measured on the no-cutoff run (§6), where no record abstains. Calibration ignores abstention
entirely: it measures the raw probability the policy acts on. Since the hypotheses are
decided on the no-cutoff run, these rules change only the reported 0.4-cutoff numbers.

**Every arm is also reported with the cutoff switched off**, using `ANSWER_ALWAYS`, as in the
anchor study's S4 table. Both sets of numbers are reported, not one instead of the other. The
hypotheses are decided on the no-cutoff run (§6); the 0.4-cutoff run is the comparison with the
anchor study. `ArmReport.abstention_policy` records which run produced which, so the two can
never be confused.

**Causes are mapped before the threshold is applied, not after.** P1 and P2 emit ~61 of
InterVA-5's 64 WHO 2016 cause categories (`getIndivProb` returns columns 4:64), which map
down to our target list. Suppose two source causes each hold 0.30 and both collapse into one
of ours: before mapping the record abstains, after mapping it answers at 0.60. The order
changes results, so it is fixed here — an arm maps into the target label space, emits the
contract, and only then does the policy layer threshold it. The threshold applies to the
causes we actually report.

## 5. Metrics

Defined once, used by every arm and every report:

- individual-level agreement with the physician-assigned cause (never "accuracy");
- CSMF accuracy;
- CCCSMF (chance-corrected), where an uninformative arm averages ~0 over random true CSMFs
  (see below);
- per-cause sensitivity, always with its denominator;
- calibration: reliability curves and ECE, reported for all arms (H4).

Five choices are pinned here, because each one changes the numbers:

| Choice | Pinned as | Why |
|---|---|---|
| CSMF definition | probability-aggregated (mean of the vectors) | Defined identically for every arm, since all emit full vectors, which is what a cross-arm comparison needs. It is *close to* but not identical to what openVA reports: InSilicoVA's `getCSMF()` returns the posterior of a population-level CSMF parameter, not the mean of per-record posteriors, and InterVA-5's `CSMF5()` carries an Undetermined category ours does not. So comparisons to the anchor study's 88%/83% carry that caveat until the M3 runner lets us check both paths on the same records. |
| CSMF accuracy: which true composition | reported twice. On the test records' **natural** composition, descriptive only; and averaged over **500 Dirichlet-resampled compositions**, seed 0 (`N_COMPOSITIONS`, `COMPOSITION_SEED`), which is the figure that carries evidence and the one H5 is decided on (`H5_COMPOSITION`). CCCSMF is reported for both | Folds are stratified, so every test fold's true CSMF is the training cause frequencies — and a model fitted by likelihood is calibrated to those same frequencies, so its mean vector matches them whether or not it reads a record. Measured on PHMRC on 2026-09-27: a prediction that ignores every record and emits the training frequencies scores 1.000 on the natural composition, above P3's 0.989. Murray et al. (2011) met this by scoring CSMF accuracy on test sets resampled to random cause compositions, averaged over 500 draws; ours reweights the records to each composition instead of resampling them, which is the same procedure without its sampling noise (`metrics.csmf_accuracy_resampled()`, decision `h5-resampled-composition`). |
| Abstention | disagreement in the all-records agreement number; conditional-on-answering for per-cause rates and CCC | See §4. One report, two rules, each number saying which. The counts agree — per-cause hits and `n_agreed` both count answered records only — but the denominators differ: per-cause rates divide by answered records, agreement by all records. |
| Per-cause rates | withheld below 10 *answered* records | A sensitivity of 0.33 on n=3 is noise printed as a number. Both denominators — reference records and answered records — are always shown, so the size of the abstention exclusion is visible. |
| Paired intervals | 10,000 bootstrap replicates, records resampled jointly, seed 0 (`BOOTSTRAP_SEED`), fixed in `h1_decision()` and `h5_decision()` and recorded in each interval | Both arms scored the same records under the same fold file, so the difference is paired. Resampling independently would widen the interval for nothing. |

### What "chance" means, and what it does not

The chance constant for CCCSMF is **0.632**. It is *not* the CSMF accuracy of an uninformative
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
the best of A1–A3. **Holm–Bonferroni** (step-down Bonferroni) across the family, at a
family-wise error rate of **0.05, two-sided**. The p-values against the margin are one-sided,
so Holm runs at 0.025: order the two p-values, reject the smaller if it is below 0.0125, and
the larger if it is below 0.025 — only if the first was rejected. Equality is not a rejection,
as for every boundary in this section. The decision is this p-value rule. In interval terms
the two bars are close to those of a two-sided 97.5% and a 95% interval, but not identical.
Holm dominates single-step Bonferroni — it rejects everything Bonferroni rejects and sometimes
one more, at no cost — so there is no case for the single-step version.

**Description and decision are kept apart.** Both differences are *always* reported with
97.5% intervals, at a fixed level, so no reported interval's width depends on the other
test's outcome. The superiority decision runs Holm–Bonferroni on p-values against the margin,
from `bootstrap_p_above_margin()` — the share of paired bootstrap replicates at or below the
margin. The p-value and the interval are read off the same replicates, so for the arm with the
smaller p-value they almost always agree: Holm rejects when the 97.5% lower bound is above
3 points. They can disagree only when the count of replicates at or below the margin sits
exactly on a bar, which is rare, and then the p-value rule decides. The other arm is tested at
0.025 once the first has won, so it can be declared superior while its 97.5% interval still
includes 3 points. That is Holm's second step working as designed, not an error.
`h1_decision()` runs this whole path, on the pooled outer-fold prediction sets of the no-cutoff
run, with the pre-registered constants.
`mcnemar_p()` tests a different hypothesis (difference equal to zero) and must not be fed to
`holm()`.

**The comparator selection is pinned, not one comparator.** "Best of A1–A3" is chosen inside
each outer fold: the arm with the highest individual-level agreement on that fold's inner
folds, chosen before that fold's test records are scored. The pooled comparator for H1 and H5
is each record's prediction from the arm its own outer fold picked. The picks may differ
between folds, and reports name each fold's pick. Choosing on all development folds at once
would choose on the records that decide H1, which biases the comparator upward and makes
"ruled out" fire more often than the rates below. Arms that do not train (P1, P2) are no
exception: their inner-fold agreement is agreement on the outer fold's training records, never
on its test records. For the holdout, the rule runs once more, on all non-holdout records with
their outer folds as the selection folds, before the holdout is scored (§2). It is not re-run if
the holdout ranking differs.

**The no-cutoff run decides.** Every arm is reported twice (§4). H1, the comparator pick, the
A6 selection and the measured discordance rate all use the `ANSWER_ALWAYS` run: top-1
agreement, which is what the 3-point margin was measured on (Chu 2025 applies no cutoff).
Under the 0.4 cutoff a correct top cause below 0.4 counts as a disagreement, so agreement there
also rewards sharp probabilities: two arms with the same top cause on every record can differ
by many points. How well an arm's probabilities are calibrated is H4's question, not H1's. The
0.4-cutoff run and each arm's coverage are reported beside the verdict and are not tested. The
holdout confirmation is read on the no-cutoff run too. H5 is the same in both runs, because CSMF
accuracy ignores abstention. `h1_decision()` and `h5_decision()` refuse sets from any other run.

**H1 margin: 3 percentage points** of individual-level agreement, from Chu 2025 (tuned
LightGBM 0.665 to best fusion 0.695). `h1_decision()` and `h5_decision()` take the pooled
outer-fold prediction sets and the reference, and fix everything that could move a verdict: the
margins, the level, the family, the Holm alpha, 10,000 replicates, seed 0, the record order
(sorted by record id) and, for H5, probability-aggregated CSMF. None of these is an argument, so
no verdict can be changed at reporting time; near a bar, another seed, replicate count or record
order could move either verdict.

**H1 is reported as a three-way outcome, not a binary one.** It is decided on the non-holdout
records (§2): about 700 at n = 876, and 512 if the labelled n is 640. Two different power
questions live here and they must not be confused. Both are computed at Holm's first-step bar,
one-sided 0.0125, with 35% discordance:

| Question | Function | 80%-power effect, n ≈ 700 (876 labels) | n = 512 (640 labels) |
|---|---|---|---|
| Is the difference distinguishable from **zero**? | `minimum_detectable_effect()` | 6.9 points | 8.1 points |
| Does the **superiority verdict** fire? | `minimum_effect_for_superiority()` | **9.9 points** | **11.1 points** |

The rule tests the second. Superiority needs the difference to clear the *margin*, not zero,
so the bar sits one margin higher. Against Chu's 3-point prior, at n ≈ 700:

| True difference | P(superiority verdict), other variant has no effect | Both variants have this effect |
|---|---|---|
| 3 points | **0.01** | 0.02 |
| 6 points | 0.18 | 0.20 |
| 9 points | 0.67 | 0.75 |

The first column is `superiority_power()`. The second needs Holm's second step, so it comes
from simulating studies through the decision path itself, `h1_decision()`'s score-level core
(`scripts/simulate_h1_power.py`: 2,000 studies per row, 2,000 bootstrap replicates each rather
than the pre-registered 10,000, comparator agreement 0.45). The same simulation reproduces the
first column within sampling error (0.012, 0.180, 0.666).

So "inconclusive" is the expected outcome, and under a true effect of zero the "ruled out"
verdict fires only 19% of the time. Inflating the margin to what we can detect would be a
number chosen for our convenience, so the margin stays at 3 and the decision rule absorbs the
uncertainty:

| Verdict | Rule |
|---|---|
| **Superiority** | Holm–Bonferroni rejects H₀: difference ≤ 3 points for that arm — one-sided p below 0.0125 for the smaller p-value, below 0.025 for the other once the first is rejected |
| **Ruled out** | 97.5% upper bound below 3 points |
| **Inconclusive** | Otherwise. Report the estimate and interval; this is not a null |

The power calculation and its discordance assumption belong in the pre-registration. The
discordance rate is the only unknown in it — measure it early on PHMRC.

**A6 selection rule.** One metric selects, the other constrains:

> Each A6 variant's configuration is selected on development folds by individual-level
> agreement, among its configurations whose CSMF accuracy is no more than 5 percentage points
> below the comparator's.

Selection runs separately inside P6.1 — its pairing of base models and its fusion method —
and inside P6.2, so both variants stay in the H1 family. Like the comparator, it runs inside
each outer fold, on that fold's inner folds. In a fold where no configuration of a variant
meets the constraint, that variant uses its configuration with the highest CSMF accuracy, and
the report names the fold. For the holdout model it runs once more, on all non-holdout records
with their outer folds as the selection folds (§2).

**H5 CSMF constraint: 5 percentage points.** Set by what the field already tolerates, not by
what we hope to achieve — the anchor study reports 88% (InterVA-5) against 83% (InSilicoVA)
on our own populations, and openVA ships both. Selection uses point estimates on the inner
folds of each outer fold and admits a configuration exactly 5 points below. H5 uses the interval on
the same records as H1 — the pooled outer-fold predictions (§2): the lower bound of the
two-sided **97.5%** interval on the CSMF difference (`H5_LEVEL`, a one-sided 0.0125 test) must
sit strictly above −5 points; a bound exactly on −5 fails. The CSMF accuracy in that difference
is the **resampled-composition** figure (§5, `H5_COMPOSITION`), never the natural one: on
stratified folds the natural figure cannot separate a model that reads records from one that
repeats the base rate, so a difference measured on it could not fail. The holdout reports the CSMF
difference and its interval as a confirmation, without a second test. Each primary A6
variant is tested on its own, with no multiplicity correction: H5 is a constraint every
variant must meet, not a claim made across them.

**CSMF intervals are bootstrapped, not taken across folds.** Five outer folds give five
numbers — too thin. Bootstrap records within the pooled outer-fold predictions, resampling
the same records for both arms so the comparison stays paired; each resample is scored on the
same fixed 500 compositions, so the bootstrap carries the record sampling and the compositions
carry the population variation. `h5_decision()` does this
through `metrics.paired_csmf_difference()`; never write it by hand: the reference CSMF is
estimated from the same records as the predictions, so it must be recomputed on every
resample. Holding it fixed at the full sample treats the true cause distribution as known
and misstates the interval — which is the natural way to write it wrong. Report CCCSMF alongside:
an uninformative arm's CSMF accuracy averages about 0.632 over random true CSMFs (§5), so 5
points near the top of the scale is a larger real difference than it looks.

**H2–H4, the secondary family** (decision `h2-h4-tests`, 2026-11-04). Tested on P6.1.4, the H1
model, on the same pooled outer-fold sets of the no-cutoff run:

| | Difference | Records |
|---|---|---|
| H2 | top-1 agreement of P6.1.4 minus the H1 comparator | reference cause in Chu Level 3 "Non-communicable causes" |
| H3 | the same | reference cause in "Injuries" |
| H4 | ECE of P6.1.0-trained (the P6.1 combiner over P3 alone, trained families only) minus ECE of P6.1.4 | all |

Margin **0**. Holm across the three at one-sided 0.025, on the share of paired replicates at or
below 0; 97.5% intervals always reported; 10,000 replicates, seed 0, records sorted by id. Verdicts:
**supported** (Holm rejects "difference ≤ 0"), **contradicted** (upper bound below 0),
**inconclusive** otherwise. Whether each lower bound clears 3 points is reported, not tested.
`secondary_decision()` (`va.metrics.inference`) fixes all of it; the guards it reports beside the
verdicts are in `docs/decisions.md`.

## 6b. What a fit leaned on

Every outer fold reports, beside its predictions, what the fit leaned on: grouped permutation
importance over the fold's own test records, and McFadden's pseudo-R² against a null model that
predicts the training cause frequencies. Both are aggregates and both are stored in the run's
`importance.json`, never in the prediction sets.

**The arm is never handed a label for this**, and not by convention: the runner blinds the
records it passes to an arm. Every subset handed to `fit`'s counterpart for scoring — `predict`
and `feature_view` — carries `physician_cause=None`, so `data.truth` is empty whatever the arm
tries to read. Labels reach an arm only as the explicit list of causes given to `fit`. The arm
offers the runner a feature view — its matrix, the groups that must be permuted together, and a
way back to probabilities — and the runner, which holds the reference causes, does the permuting
and the scoring. An arm whose features have no meaningful names, such as an embedding, offers no
view and reports the pseudo-R² only.

Permutation moves a whole group, so an encoding that splits one question across several columns
cannot be shuffled into a state that could not occur. It can still move a question's answers onto
records that would have skipped it, which is standard and is stated with the numbers
(docs/pipelines.md).

Both the fit's probabilities and the null's are smoothed towards uniform by 1e-3 before the
pseudo-R² is taken, so the figure measures fit rather than how many hard zeros an arm emits; the
smoothing and what it carried are recorded in `importance.json`.

## 7. Calibration *(M3)*

Per-arm, fitted on training folds only, reported for every arm. `calibratedVA`
(Fiksel & Datta) is the off-the-shelf option for H4.

## 8. Reference standard

Physician-assigned cause, eligible subset of the partner's data. It is roughly 45% chance-corrected
concordant with clinical gold standards (Lozano et al. 2011), so an arm that disagrees
with it is not thereby wrong. All language is *agreement*, never *accuracy*.

**What counts as a label** (decided 2026-09-14). A record is labelled when a physician reviewed
the death and recorded one of the 34 causes of the study label space, `study34`: Table 3
of the anchor study, without its "Undetermined" row. Deaths the physician recorded as
`Undetermined`, and deaths no physician reviewed, are not labels. Pipelines never train on them
and are never scored against them, and folds are cut over the labelled records only. The
reference is read from the data file's physician-cause column by `va/ingest.py`, the one loader
every pipeline reads through, which refuses any other value in that column.

## 9. Reproducibility

Seeds, pinned versions and config hashes travel in provenance. Quantisation stacks are
platform-specific: bitsandbytes/NF4 is CUDA-only, MLX uses a different scheme, so a Mac
run and a cloud run are not the same experiment. Do not split folds across platforms.

## 10. Pipeline cards *(M6)*

`proposed → frozen → evaluated`. The harness reads the machine-readable header and
refuses confirmatory runs against a card that is still `proposed`. The diff between
`proposed` and `frozen` is the audit trail of what selection chose.
