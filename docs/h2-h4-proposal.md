# H2–H4: proposed tests

**Status: proposal, 2026-11-04. Not approved, not run.** When Michael approves it, the chosen
options go into `docs/decisions.md` (as `h2-h4-tests`) and `HARNESS.md` §6 before any H2–H4
figure is computed. This file can then be deleted.

## 1. The hypotheses (M3 scope, VA Delivery Outline Rev. 5)

- **H2.** Narrative features improve classification of non-communicable disease causes, which
  InSilicoVA under-assigns relative to physician review (Nabukalu et al. 2026).
- **H3.** Narrative features improve classification of injury and other external causes.
- **H4.** Narrative features improve probability calibration.

Unlike H1 and H5, none of the three has a margin, a metric or a decision rule. This proposal
fixes them.

## 2. What is already known, and must be stated with the results

- The run viewer already shows **ECE for every run** and agreement at the grouped levels
  (`cause-groupings`). So H4's raw figures, and the overall grouped figures, have been visible
  since 2026-10-25. The H2 and H3 figures proposed below (agreement on the records of one group)
  have not been computed.
- The tests are fixed here **before** any H2–H4 comparison is run. The report says that H4's
  inputs were visible before the test was fixed (agreed by Michael, 2026-11-04).

## 3. What stays the same as H1

| Item | Value |
|---|---|
| Records | Pooled outer-fold predictions, 4,519 development records. The holdout is not read. |
| Run | The no-cutoff run (`ANSWER_ALWAYS`) |
| Comparator | The H1 comparator: each fold's pick from P1, P2, P3 and P3.2 ×4, chosen on inner folds (P3 in all 5 folds) |
| Bootstrap | Paired, over records, 10,000 replicates, seed 0, records sorted by id |
| Intervals | 97.5%, always reported, whatever the verdict |
| Label space | The 34 causes. A record's group is the group of its reference cause. |

## 4. Proposed tests

### H2: non-communicable causes

- **Group:** the 18 causes in Chu 2025 Level 3 "Non-communicable causes" (`CHU_LEVEL_3` in
  `va/cause_groups.py`): 8 cancers, AMI, Stroke, Other Cardiovascular, COPD, Asthma, Diabetes,
  Cirrhosis, Renal Failure, Epilepsy, Other NCD. 2,499 development records (55.3%).
- **Metric:** top-1 agreement at the 34 causes, on the records whose reference cause is in the
  group. This is the group's sensitivity: how often an NCD death gets its exact cause.
- **Difference:** P6.1.4 minus the comparator, paired over those records.

### H3: injuries and external causes

- **Group:** the 9 causes in "Injuries" (= WHO 2022 VAs-12): Road Traffic, Falls, Drowning,
  Fires, Poisonings, Bite of Venomous Animal, Suicide, Homicide, Other Injuries. 694 development
  records (15.4%).
- **Metric and difference:** as for H2.

### H4: calibration

- **Metric:** ECE as the harness already computes it (`metrics/calibration.py`): top-label
  confidence against hit, 10 equal-width bins, count-weighted gap. All 4,519 records.
- **Difference:** ECE of the comparator minus ECE of P6.1.4, so a positive value means the
  narrative model is better calibrated. ECE is recomputed on every bootstrap resample
  (`paired_bootstrap_statistic`).

### Guards (reported, not tested)

Agreement on a group's records rewards a model that assigns that group more often. So each of
H2 and H3 reports beside its verdict:

- the group's precision (of the records assigned a cause in the group, the share whose exact
  cause is right) and its F1;
- the assignment ratio: the share of records assigned to the group divided by the share whose
  reference is in the group. This is the measure behind Nabukalu et al.'s "under-assigns".

H4 reports MCE and the multi-class Brier score beside ECE.

## 5. Decision rule

- **Margin: 0.** The hypotheses say "improve" with no size. Taking H1's 3 points now would add a
  number the scope never stated. The 3-point line is shown on the plots for reference only.
- **Family:** H2, H3 and H4 as one secondary family. **Holm at one-sided 0.025**, the same as
  the H1 family. Each p-value is the share of replicates at or below 0
  (`bootstrap_p_above_margin` with margin 0; for H4 the same rule on the ECE replicates).
- **Three outcomes per hypothesis:**

| Verdict | Rule |
|---|---|
| Supported | Holm rejects "difference ≤ 0" |
| Contradicted | 97.5% upper bound below 0 (the narrative model is worse) |
| Inconclusive | Otherwise; the estimate and interval are reported |

**Rough power** (H1's assumption of 35% discordant records; Holm's first step, one-sided
0.0083; 80% power): H2, 2,499 records, about **4 points**; H3, 694 records, about **7 points**.
H3 can detect only a large effect. H4 has no closed-form power; the interval will show it.

## 6. A confound in H4, and the proposed control

P6.1.4's combiner is fitted by likelihood on out-of-fold predictions. That alone recalibrates
probabilities, with or without a narrative input. So P6.1.4 against P3 cannot tell "the narrative
improves calibration" from "stacking recalibrates P3".

**Proposed control, P6.1.0:** the P6.1 combiner search with **P3 as its only input**. It is a new
run on the CPU (about 20–30 minutes; it may need a small change so P6.1 accepts one input). Then:

- H4's tested difference is ECE(P6.1.0) minus ECE(P6.1.4): the same combiner, with and without
  the narrative inputs.
- P6.1.4 against the comparator is reported beside it, descriptively.
- For H2 and H3, P6.1.0 is reported descriptively as well, because restacking can also move which
  causes are assigned.

**Agreed by Michael, 2026-11-04.** How to explain it:

> *Short form.* "The fusion model's last step is a small model trained to give good probabilities.
> That step alone can improve calibration, narrative or not. So we pass P3 alone through the same
> step and compare against that. What is left is the narrative's effect."
>
> *Longer form.* The combiner is fitted by log loss on out-of-fold predictions. Fitting a model on
> another model's outputs by log loss is how post-hoc recalibration works (Platt scaling, and its
> multi-class form); a model's probabilities can be miscalibrated even when its ranking is good
> (Niculescu-Mizil and Caruana 2005, "Predicting good probabilities with supervised learning",
> ICML). P6.1.0 and P6.1.4 share the combiner search, the folds and the selection rule; they
> differ only in whether the narrative pipelines are inputs.

## 7. Reported beside the family, not tested

- **Within-family pairs**, the narrative added to the same kind of model:
  P6.3 vs P3.3 (fine-tuned Gemma 4), P6.2.1 vs P3.2 (prompted Gemma 4, prompt v1).
- **Claude:** P6.1.3 and P6.2.2 on Claude against the comparator, labelled as hosted.

These are descriptive. Option B in §8 makes the Claude variants a separate, labelled test, as
`h1-claude-secondary-test` did for H1.

## 8. Decisions needed from Michael

| # | Question | Recommended | Alternative |
|---|---|---|---|
| 1 | Tested model | P6.1.4 (the H1 model) | Also P6.2.1, the other H1 family member (doubles the family) |
| 2 | Margin | 0 | 3 points, as H1 |
| 3 | Multiplicity | Holm across H2–H4 at one-sided 0.025 | Each tested on its own at 0.025 |
| 4 | H2/H3 metric | Group sensitivity at the 34 causes, with precision, F1 and assignment ratio as guards | Group-level F1 as the tested metric |
| 5 | H4 contrast | P6.1.4 vs the new P6.1.0 control | P6.1.4 vs the comparator (confounded with recalibration) |
| 6 | Claude | Descriptive (A) | A separate labelled test with Holm over the Claude variants (B) |
| 7 | Holdout | Not read now; read once in Week 14 with H1, as confirmation only | – |

## 9. Work once approved

1. Decision `h2-h4-tests` in `docs/decisions.md`; HARNESS.md §6 gets the operative rules.
2. If option 5 is chosen: P6.1 accepts a single input; run P6.1.0 (CPU, ask first).
3. `h2_decision`, `h3_decision`, `h4_decision` in `va/metrics/inference.py`, with every constant
   fixed (no argument can move a verdict), and tests.
4. `va hypotheses` adds a "Secondary: H2–H4" test to `hypothesis_tests.json`; the viewer's
   Hypothesis tests section shows it.
5. Run once; record the result as decision `h2-h4-result`.
