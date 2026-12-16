# Decisions

A decision is a choice that the code, the docs or a result depends on, and that a reader could
reasonably have expected to go the other way. This file is the register: what was decided, when,
why, and what it replaced.

**Cite decisions by slug, not by number.** Numbers have been used by three different series and
two of them collide:

| Cited as | In | Means |
|---|---|---|
| "decision 1" | `docs/pipelines.md` | Both A6 variants stay in the H1 family |
| "decision 1" | the 2026-09-16 P1/P2 handoff | Build a WHO 2012 → WHO 2016 converter |
| "decision 3" | `docs/pipelines.md` | The pairing is part of the configuration A6 selection chooses |
| "decision 3" | the 2026-09-16 P1/P2 handoff | Pass `seed=` to `codeVA()`, because `set.seed()` does not reach the Java sampler |

So "decision 3" alone does not identify anything. Each entry below carries a slug, and the numbers
it has been cited as are recorded beside it. When you touch a citation in the code or the docs,
change it to the slug.

**Not every decision is here yet.** PR #1 closed 27 decisions, five before the review and the rest
during it, and their reasons were written into `HARNESS.md` §6, `docs/pipelines.md` and the README
table rather than into a register. Those are still the operative text. Entries are folded in here as
they are touched; nothing is restated from memory.

---

## Open

| Slug | Question | Where it stands |
|---|---|---|
| `insilicova-population` | InSilicoVA over both sites together, per site, or with `subpop` | Follow the anchor study. Cited as D2 (2026-09-16) |
| `insilicova-sampler` | `Nsim`, burn-in, thinning, seed, convergence threshold — **on WHO-instrument data** | Anchor study values. The code uses openVA's defaults and records them. Cited as D3 (2026-09-16). **On PHMRC data 10,000 draws is not enough**: measured 2026-09-27 on the holdout fit (4,519 training records), Heidelberger-Welch failed for Malaria while the other 18 causes above the threshold passed. Malaria is 1.11% of every fold's training records, so its chain sits at the 0.02 threshold and wanders. The check runs per fold, so all 31 fits must pass; a chain has to be chosen with headroom, and a longer chain is a new configuration |
| `partner-processing-environment` | Whether a hosted LLM backend is in the design space | The data owner's ruling, due end of Phase 1. Not ours to close |
| `partner-untouched-test` | How the data partner gets a test set no choice has seen | **Future work, outside this project's scope** (`holdout-confirmation-set`, 2026-10-08). The partner's fields differ materially from PHMRC's, so PHMRC-trained models cannot be applied to it; every arm is rebuilt and retrained on the partner's labels. The plan: (1) fix the method before any of its labels is seen: the arms, the selection rule, the search grids and epoch limit, the metrics and hypotheses, and the 20% holdout and its seed; (2) build the format-specific parts without labels: the field mapping, the verbalisation texts and the prompts' input paragraphs, on the format twin and on the partner's records with the cause column removed; (3) split off the partner's holdout when the data is loaded, its labels kept apart from the working data until the method is locked; (4) make every choice on the partner's outer folds, then score its holdout once, for the chosen configurations only |
| `finetune-timing-gates` | The timing-gate thresholds for P4.2 and P6.3 | Proposed 2026-10-04: drop to 2 configurations if one P4.2 fit exceeds 1 H100-hour, or one P6.3 fit is projected above 6. Smoke tests 2026-10-05, one H100: P4.2 about 2,000 training tokens/s, 0.14 H100-hours for a 3-epoch fit; P6.3 about 4,900 tokens/s, 1.0 H100-hour; both within, before about 12 minutes of loading per job |

---

## Taken

### `viewer-open-summaries` – the viewer's summaries are open to anyone with the link; the per-record tables stay behind the code

**2026-12-16.** Michael's decision. The run viewer is built with `va site build --open`: the
summaries go on the site unencrypted as `data.json`, and the page opens without a code. The
per-record tables (`records/<config hash>.enc`, `viewer-phmrc-records`) stay encrypted with the
access code, and the page asks for the code only when one is loaded. The confirmation set
(holdout) stays shown. The page keeps its `noindex, nofollow` tag, so search engines are asked not
to list it.

*Why.* The summaries are aggregates: scores, hypothesis tests, selection logs, question
importance and confusion matrices, with no record id, narrative or per-record prediction
(DATA_POLICY.md). They can be read by anyone. The per-record tables hold PHMRC narratives and
fields, and GHDx's terms allow use of PHMRC but not redistribution (`viewer-phmrc-records`), so
they stay behind the code.

*Replaces.* The rule that the whole site is encrypted with one code (docs/run-viewer.md before
this date). `va site build` without `--open` still builds a locked site.

### `interpretability-result` – fusion's agreement gain is information from the narrative and replicates on the holdout; its CSMF gain beyond recalibration does not

**2026-11-21.** The interpretability analysis (docs/interpretability-plan.md, M1–M13) on the pooled
outer folds (4,519 cases) and, after `interpretability-plan-frozen`, once on the holdout (1,131
cases). Descriptive throughout; no hypothesis is tested and nothing is chosen on it. Summaries:
docs/interpretability-fold-summary.md and docs/interpretability-holdout-summary.md; outputs in
`runs/2026-09-27/interp/` (outer folds: commits dab125a, eec518f, 09e1c61, c2ab752; holdout:
0dfdd81); section draft: docs/interpretability-section.md.

Main findings (outer folds, 95% intervals):

- **P6.1.4's gain over P3 is information from the narrative, not recalibration.** Of +6.5 points of
  agreement, the narrative inputs bring +6.8 (+5.6 to +8.1) and recalibrating P3 alone (P6.1.0-trained)
  −0.3. The gain grows with narrative length (+1.8 to +16.0 points from the shortest to the longest
  fifth) and is largest where P3 is least sure (+15.4).
- **Rationales point to what the answers depend on.** Deleting the narrative sentences P6.2.1's
  rationale cites changes its top cause in 61% of cases, against 11% for other sentences and 13%
  for asking again; for P3.2 Claude, deleting the cited answers changes it in 70%, against 21% and
  6%. In the cases P6.1.4 rescued, P6.2.1's answer rests on the cited narrative sentences (71%
  changed; true-cause probability −0.49), not on the questionnaire.
- **Prompted fusion falls below P3 because the language model reads the questionnaire worse**:
  Gemma 4 on the questionnaire alone is 18.8 points below P3; the narrative adds 16.3 back.
- **P3 leans most on diagnoses reported before the final illness** (AIDS, diabetes, cancer, heart
  disease); the rescued narratives are rich in words such as "doctor", "told", "kidney",
  "dialysis". That much of the gain may come from families reporting what clinicians told them is
  an informal reading, not a coded result.

**Holdout:** 22 of 26 replication criteria (plan §7.3) are consistent. P6.1.4 − P3 is +4.3 points
of agreement (+1.9 to +6.7; H1's 97.5% interval +1.6 to +7.2), carried by the narrative (+4.0). The
holdout confirms H1's direction, not its 3-point margin; H1 stands on the outer folds
(`confirmation-set-reported-only`). Not consistent: P6.1.4's CSMF gain is smaller (+3.47 against
+4.84) and comes mostly from recalibration on the holdout (+3.09; narrative +0.39, −1.05 to +1.74);
P6.2.1 falls further below P3 (−5.9 against −2.5) and its referral curve below its fold band; the
near-zero recalibration part of the agreement gain changes sign. The narrative's contribution to
agreement replicates; its contribution to CSMF accuracy beyond recalibration does not.

Cost: about $10.70 of Claude calls (M9b) and about 30 minutes of A100 time (M9a, both stages).

### `interpretability-plan-frozen` – the interpretability plan, code and outer-fold results are frozen; the holdout may be read once

**2026-11-21.** Michael's decision. The interpretability plan (docs/interpretability-plan.md), the
analysis code (`src/va/interpret`, `va deletion`, `va hypotheses --confirmation`) and the outer-fold
results with their summary (docs/interpretability-fold-summary.md; outputs in
`runs/2026-09-27/interp/outer`) are frozen at commit `32540ba`. From now on the holdout may be read,
once, for the plan's holdout stage (§7.2) and the confirmation figures of H1 and H5, with the same
code and settings. Any later change to a method, threshold, sample rule or replication criterion
goes into the plan's deviation log (§11). The confirmation set still decides nothing
(`confirmation-set-reported-only`).

### `interpretability-no-shap` – SHAP is not used; the fusion gain is explained from stored predictions, and an LLM's use of its input only by interventions

**2026-11-16.** Michael's decision, to be justified in the final report. PHMRC only for now.

Why SHAP, and post-hoc attribution of a black box in general, is not used:

1. It describes a fitted model's input–output behaviour on one data set, not how the model works.
   For an LLM read as a black box it finds what behaves similarly in our case, with no evidence
   that this is the model's mechanism or that the same correlates would recur on another fit or
   data set. Rudin (2019) makes this argument for high-stakes uses.
2. With correlated inputs the split of credit is a convention, not a property of the model (Kumar
   et al. 2020); the perturbed inputs it scores are off the data's distribution, more so for text
   with words masked out (Hooker et al. 2021); and an attribution can be gamed (Slack et al. 2020).
3. It needs the fitted models; the harness stored predictions, not the P3, P4.1 or combiner
   models. Chu (2025) used SHAP only for its information-sufficiency models, not for cause
   assignment; LA-VA (Chen et al. 2025) used no feature attribution.

Used instead:

- **Why fusion beats P3**, from stored outer-fold predictions, treating each input (LLM arms
  included) as one unit: the exact per-cause decomposition of the change in agreement and in CSMF
  accuracy; net flips (deaths gained minus deaths lost, by cause and by which input agreed); the
  split between recalibration and new information against P6.1.0-trained; the gain by narrative
  length, site and confidence.
- **What P3 leaned on**: its grouped permutation importance (`va/explain.py`), reported with its
  stability across the five outer folds, as a description of that model on PHMRC only.
- **Global surrogates**, if reported at all, as fidelity-labelled descriptions, never as the
  reason for a prediction.
- **How an LLM uses its input**: only by interventions on realistic inputs, against
  random-deletion and repeat controls (`claude-p3-2-interpretability`).

### `p6-1-7-e2b-cpu` – P6.1.7, learned fusion of P3, P4.1 and Gemma 4 E2B fine-tuned on a CPU

**2026-11-14.** Run at Michael's request as a second CPU-only option for an on-premises deployment
(`p6-1-6-cpu-option`): P6.1.6 with a small LLM added that is fine-tuned without a GPU. The new
input, **P4.2-e2b-cpu** (config `0efd85a7bd0f5fb7`), is P4.2's recipe on Gemma 4 E2B
(`google/gemma-4-E2B-it` at `4adf157`) instead of Gemma 4 26B-A4B: LoRA on the attention and MLP
layers (alpha = rank), a classification layer over the cause list, 2 epochs, batch 16. It was
trained on the CPU of an Apple M2 Max (12 cores, 8 threads used, 32 GB), with the Linear layers in
32-bit and the embeddings in bf16, because PyTorch's 16-bit matrix products on this CPU are
hundreds of times slower than its 32-bit ones. There was no search: each fit reused the rank and
learning rate that P4.2 chose for the same fold (rank 16 in outer folds 0, 3 and 4, rank 8 in 1 and
2, learning rate 1e-4; rank 16 and 5e-5 for the confirmation-set model). Every fit's adapters and
classification layer were saved and reloaded; the largest probability difference after reloading
was 4.1e-06 (`keep-trained-weights`).

**Exploratory, outside H1–H5, never a comparator.** The five-fold run was started only after a
check on outer fold 0's test records passed a rule fixed beforehand (go on only if adding E2B to
P3 + P4.1 gains at least 2 points of agreement there; it gained 2.6). So fold 0's test records
helped decide that the run exists, and like P6.1.6 its inputs were chosen after outer-fold results
were known. Both P6.1.7 and P4.2-e2b-cpu are labelled exploratory wherever they appear (cards, card
index, viewer rows and tooltips).

Result on the pooled outer folds (4,519 deaths; config `3345fc0aa488c146`): agreement **0.525**
(P6.1.6 0.516, P6.1.4 0.552), **+0.9 points** over P6.1.6, 95% interval −0.0 to +1.8 (paired
bootstrap over records, 10,000 resamples, seed 0). By fold: +2.7, +0.2, +1.0, 0.0 and +0.7; fold 0,
the fold the go-ahead rested on, was the best. Resampled CSMF accuracy 0.676 (P6.1.6 0.652), Top-5
0.845 (0.840), ECE 0.051 (0.118). Combiners chosen: XGBoost in outer folds 0 and 3, random forest
in 1, L2 multinomial logistic regression in 2 and 4, XGBoost for the confirmation-set model; every
fit met the A6 CSMF constraint. Agreement lost when an input is shuffled: P3 25–35 points, E2B
2.5–6.3, P4.1 1.8–5.7. E2B alone: agreement 0.405, resampled CSMF accuracy 0.650, Top-5 0.710,
ECE 0.090, the same agreement as P4.2 on Gemma 4 26B-A4B with a GPU (0.404, Top-5 0.710).

Compute, all on the CPU: 31 fits, 75.0 hours of training (outer fits 169–177 minutes, inner fits
134–148, the confirmation-set model 213), peak memory 15.6 GB, no swap growth. The combiner search
took 6.4 hours with one job; with 8 jobs it gives identical results (checked on outer fold 0:
same combiner, same scores, probabilities equal) in about 10 minutes per fold. No GPU and no API
cost. The confirmation set was not read.

### `p6-1-6-cpu-option` – P6.1.6, learned fusion of P3 and P4.1, as the CPU-only option for on-premises use

**2026-11-09.** Run at Michael's request, to give an on-premises deployment a measured option that needs no GPU:
the tool must run on premises with no data sent to external APIs, and P6.1.4 needs a GPU of
about 80 GB for Gemma 4. P6.1.6 is the P6.1 combiner search over P3 (XGBoost on the questionnaire)
and P4.1 (e5-large-v2 embeddings on the CPU, L2 multinomial logistic regression). P3 and P4.1 were
not retrained: their stored predictions from September, both trained on the CPU, were reused. Its
inputs were chosen after the outer-fold results were known, so it is exploratory: outside H1–H5,
never the comparator. On 2026-11-10 Michael confirmed that it stays outside H1–H5, and asked that
this be stated wherever P6.1.6 appears (card, card index, viewer row and tooltips, pipelines
workbook).

Result on the pooled outer folds (config `8d93c4f90d9bf7a6`; soft voting in outer folds 1, 3 and 4,
L2 multinomial logistic regression in 0 and 2): agreement **0.516** (P3 0.487, P6.1.4 0.552), resampled CSMF accuracy 0.652
(P3 0.650, P6.1.4 0.699), Top-5 0.840, ECE 0.118. Shuffling P3's input costs 24–34 points of
agreement, P4.1's 11–18. The combiner search took 40 minutes on an Apple M2 Max (12 cores, 32 GB);
nothing in it used a GPU. The holdout was not read.

### `claude-p3-2-interpretability` – Claude's coded-only answers are explained by a surrogate model and a test of its rationales, not by its rationales

**2026-11-05.** Michael's decision. The hosted model gives answers but no weights and no token
probabilities, and its own rationale is not evidence of how it decided (Turpin et al. 2023). P3.2 on
Claude Opus 5.5 is explained in two ways; nothing has been run yet.

| | Method | What is reported | Claude calls, cost |
|---|---|---|---|
| 1 | **Global surrogate** (model extraction; Craven and Shavlik 1996): a ridge multinomial regression fitted to Claude's stored P3.2 outer-fold predictions (4,519 deaths), its top cause as the label, the coded answers Claude was shown as inputs. Cross-fitted over the five outer folds: fitted on four, scored on the fifth | **Fidelity**: the share of held-out deaths where the surrogate picks Claude's cause. Coefficients per answer × cause, centred over causes, kept where the sign agrees in all five folds, beside P3's regression and InterVA's table where those exist. If fidelity is low, that is the finding: Claude's answers are not a linear function of the answers it saw | None; local CPU, $0 |
| 2 | **Rationale faithfulness test** (Lanham et al. 2023; Atanasova et al. 2023): on a sample of deaths from the outer folds, delete the answers Claude's stored one-sentence rationale names and ask again, with the run's model, prompt, effort and decoding. Two controls on the same deaths: the same number of other answers deleted at random, and the unchanged prompt asked again (Claude kept the same top cause on 86–90% of identical calls) | The share of deaths whose top cause changes under each of the three conditions. The rationale is faithful to the extent the first share exceeds both controls | About 3 per death; about 600 for 200 deaths, about $6 at the measured $0.01 a call (P3.2 on Claude: 10,164 batched requests, $100.51) |

How a rationale is matched to answers, and the sample, are fixed before any call is made and
recorded here. The calls need Michael's go-ahead. Public PHMRC data only (`hosted-llm-phmrc`).
Neither result is a hypothesis test, and neither changes any pipeline or score.

### `h2-h4-result` – H2 supported; H3 and H4 inconclusive

**2026-11-04.** Run once, as `h2-h4-tests` and its amendment fix it (`va hypotheses`, saved in
`<results>/hypothesis_tests.json`; log `~/work/logs/va-hypotheses-h2-h4-*.log`). Tested model
P6.1.4; comparator P3 in all five folds; H4 control P6.1.0-trained (config `c1ab2cbcb70102ec`;
ridge in outer folds 0 and 2, random forest in 1 and 3, MLP in 4). H1, H5 and the Claude test were
recomputed in the same run and are identical to `h1-h5-result` and `h1-claude-result`. Nothing was
re-run for the test, and the holdout was not read.

| | Records | Difference (97.5% interval), points | Holm-adjusted p | Verdict | Lower bound above 3 |
|---|---:|---|---:|---|---|
| H2 non-communicable causes | 2,499 | agreement +8.9 (+6.8 to +11.0) | 0.0003 | **Supported** | Yes |
| H3 injuries | 694 | agreement +3.0 (−0.1 to +6.2) | 0.036 | Inconclusive | No |
| H4 calibration | 4,519 | ECE +1.3 (−0.5 to +2.8) | 0.055 | Inconclusive | No |

**Guards.** H2: NCD precision rose with sensitivity (0.425 to 0.484; sensitivity 0.434 to 0.523),
and the assignment ratio moved from 1.02 to 1.08, so the gain is not bought by assigning NCDs more
often. H3: injury precision 0.674 to 0.764 and F1 0.67 to 0.73, at an assignment ratio of 0.91
(comparator 0.99). H4: ECE comparator 0.093, control 0.045, P6.1.4 0.032; Brier 0.674, 0.675,
0.597.

**What the control showed.** Against P3 itself, P6.1.4's ECE gain is +6.1 (+4.0 to +7.6), but the
control alone gains +4.8 (+3.1 to +6.0): most of the calibration gain is stacking's, as the
amendment expected, and the narrative's share (+1.3) is not shown to be above 0.

**Descriptive pairs** (intervals only): P6.3 vs P3.3, H2 +10.2, H3 +6.1, H4 −1.5 (−3.3 to +0.2);
P6.2.1 Gemma 4 v1 vs P3.2 Gemma 4, H2 +16.0, H3 +16.0, H4 +4.6; hosted P6.1.3 vs the comparator,
H2 +12.9, H3 +5.2, H4 +6.7; hosted P6.2.2, H2 +10.8, H3 −1.4 (−5.6 to +2.6), H4 +3.8. The control
against the comparator: H2 +0.4, H3 −2.6 (−4.8 to −0.6).

Report with the disclosure `h2-h4-tests` requires: every run's ECE was visible in the viewer before
the test was fixed. H3 and H4 are inconclusive, not null: H3 had about 7 points of power at 694
records.

### `h2-h4-tests` – H2, H3 and H4 are one secondary family: margin 0, Holm at one-sided 0.025, H4 against a stacking control

**2026-11-04.** Michael's decision, on the proposal of the same day. Fixed before any H2–H4
comparison was computed. One exception, to be stated with the results: the run viewer has shown
every run's ECE, and agreement at the grouped levels, since 2026-10-25 (`cause-groupings`), so
H4's raw inputs were visible before this test was fixed. The per-group agreement H2 and H3 test
had not been computed.

| Item | Decision |
|---|---|
| Tested model | P6.1.4, the H1 model |
| Records | The pooled outer folds of the no-cutoff run, 4,519 development records; the holdout is not read (it is read once in Week 14, with H1, as confirmation only) |
| H2 | Top-1 agreement at the 34 causes on the records whose reference cause is in Chu 2025 Level 3 "Non-communicable causes" (18 causes, 2,499 records): P6.1.4 minus the H1 comparator |
| H3 | The same on "Injuries" (9 causes, = WHO 2022 VAs-12; 694 records) |
| H4 | ECE (`metrics/calibration.py`: top-label, 10 bins) on all records: ECE of the control **P6.1.0** minus ECE of P6.1.4, so positive means better calibrated with the narrative |
| P6.1.0 | The P6.1 combiner search with P3 as its only input. P6.1.4's combiner is fitted by log loss, which recalibrates probabilities with or without a narrative input (post-hoc recalibration; Niculescu-Mizil and Caruana 2005), so P6.1.4 against P3 cannot tell the narrative's effect from stacking's. P6.1.0 and P6.1.4 share the search, folds and selection rule and differ only in the narrative inputs |
| Margin | **0.** The scope says "improve" with no size. At these sizes a margin of 0 still needs a real difference: the smallest that can pass is about 2.5–3 points for H2 and 4.5–5.5 for H3 (35% discordance assumed). A 3-point margin would need a true effect of about 7 points for H2 and 10 for H3 at 80% power |
| Reported, not tested | Whether each 97.5% lower bound is above 3 points (H1's margin), so readers see "better" and "better by an H1-sized amount" |
| Family | H2, H3, H4. Holm at one-sided 0.025 on the share of paired replicates at or below 0 |
| Verdicts | Supported (Holm rejects "difference ≤ 0"); contradicted (97.5% upper bound below 0); inconclusive otherwise, reported with its interval, not as a null |
| Bootstrap | Paired over records (within the group's records for H2 and H3), 10,000 replicates, seed 0, records sorted by id; ECE recomputed on every resample |
| Guards, reported | H2 and H3: the group's precision and F1, and its assignment ratio (share assigned to the group over share whose reference is in it; Nabukalu et al. 2026's "under-assigns"). H4: MCE and the multi-class Brier score. P6.1.4 against the comparator for H4, and P6.1.0 for H2 and H3 |
| Descriptive pairs | P6.3 vs P3.3 and P6.2.1 (Gemma 4, prompt v1) vs P3.2 (Gemma 4): the narrative added to the same kind of model. P6.1.3 and P6.2.2 on Claude against the comparator, labelled hosted. Intervals only, no verdict |

The proposal and its reasoning were in `docs/h2-h4-proposal.md`; the operative rules are in
`HARNESS.md` §6.

**Amendment, 2026-11-04, before any H2–H4 figure was computed** (Michael's decision). P6.1.0 as
first run (config `deae5760a9ba4e96`) chose soft voting in outer folds 0–3 and an MLP in fold 4.
With one input, soft voting is that input unchanged, so in four folds the control was P3 itself
and recalibrated nothing, while P6.1.4 used a fitted combiner (ridge in four folds, XGBoost in
one). H4 against it would still mix the narrative's effect with stacking's. The control is
therefore **P6.1.0-trained**: the same search over P3 alone, restricted to the four trained
families (`--combiners logistic random_forest xgboost mlp`), chosen by the A6 rule. Dropping soft
voting removes no real combiner when there is one input. The first P6.1.0 run stays in the store
and is not used. Re-running P6.1.4 was considered and rejected: it is deterministic, so it would
reproduce the same predictions, and changing its combiner rule would change the tested model
away from the H1 model. Only P6.1.0's selection-fold agreement and CSMF accuracy had been seen.

### `h1-claude-result` – all five Claude variants beat P3 by more than 3 points; H5 holds for all

**2026-10-26.** Run on Michael's go-ahead: the separate, labelled test of
`h1-claude-secondary-test`, added after the open-model results were known and not part of
H1. Same procedure, margin, replicates, seed and Holm alpha as `h1-h5-result`, through
`h1_claude_decision` and `h5_claude_decision` (`va.metrics.inference`), with Holm over the five
Claude variants (`CLAUDE_FAMILY`). Same comparator pool; P3 picked in all five outer folds. No
pipeline was re-run, and the holdout was not used.

| Variant | Agreement vs P3 (97.5% interval) | H1 procedure | CSMF accuracy vs P3 (97.5% interval) | H5 |
|---|---|---|---|---|
| P6.1.1 | +7.3 (+5.8 to +8.9) | Superiority | +4.6 (+3.9 to +5.2) | Holds |
| P6.1.2 | +9.7 (+8.1 to +11.2) | Superiority | +7.0 (+6.3 to +7.6) | Holds |
| P6.1.3 | +10.2 (+8.6 to +11.7) | Superiority | +6.6 (+6.0 to +7.2) | Holds |
| P6.2.1 | +5.9 (+4.2 to +7.6) | Superiority | +7.9 (+6.9 to +8.7) | Holds |
| P6.2.2 | +6.4 (+4.8 to +8.1) | Superiority | +8.0 (+7.0 to +8.8) | Holds |

Figures to one decimal from the saved results (`hypothesis_tests.json`); four were first written one tenth off by double rounding and corrected the same day. Every Holm-adjusted p-value is 0.0005 (the 1/10,000 floor, times five). Report beside H1 as an
added test, with the training-data caveat (`memorization-probes`). Log:
`~/work/logs/h1-claude-decision-20261026-1124.log`.

### `h1-h5-result` – H1 is supported for learned fusion (P6.1.4) and ruled out for prompted fusion (P6.2.1); H5 holds for both

**2026-10-26.** Run on Michael's go-ahead, on the stored pooled outer-fold predictions (4,519
records, answer-always), with the settings fixed in `va.metrics.inference` (margin 3 points,
Holm across the two family members, 10,000 paired bootstrap replicates, seed 0; H5 on CSMF
accuracy over 500 random cause mixes, margin −5 points). No pipeline was re-run.

* Family: P6.1 = P6.1.4 (open models); P6.2 = P6.2.1 on Gemma 4, prompt v1 (config
  `5d65c01d`, `h1-p6-2-run`).
* Comparator pool, Michael's choice, in tie-break order: P1, P2, P3 and the four P3.2 variants
  (Gemma 4, MedGemma 27B, Ministral 3 14B, Claude Opus 5.5). P3.3 was asked for but cannot be a
  comparator: it makes no out-of-fold set (`p6-3-no-oof`), and the comparator is picked on
  out-of-fold sets. Michael chose to run without it rather than fine-tune per inner fold.
  P3.3's outer agreement (0.449) is below P3's.
* Comparator picked: P3 in all five outer folds.

| | Difference vs P3 | 97.5% interval | Verdict |
|---|---|---|---|
| H1 P6.1 (P6.1.4) | +6.5 points agreement | +5.0 to +8.0 | **Superiority** (p = 0.0001, Holm-adjusted 0.0002) |
| H1 P6.2 (P6.2.1) | −2.5 points agreement | −4.3 to −0.7 | **Ruled out** (upper bound below 3) |
| H5 P6.1 | +4.8 points CSMF accuracy | +4.2 to +5.4 | Non-inferior |
| H5 P6.2 | +2.7 points CSMF accuracy | +1.6 to +3.7 | Non-inferior |

The holdout was not used. Log: `~/work/logs/h1-h5-decision-20261026-1114-opt1.log`. The Claude
pipelines' separate test (`h1-claude-secondary-test`) has not been run.

### `metrics-extended` — Top-5, PCCC(1), precision/recall/F1 and Cohen's kappa are reported beside agreement

**2026-10-25.** Michael's decision. So our figures can be read against Chu (2025), Chen et al.
(2025, LA-VA) and Wen et al. (2026, CA-VA), every run is also scored on Top-5 agreement, PCCC(1)
(Murray et al. 2011), per-cause precision, recall and F1 (weighted, macro and micro) and Cohen's
kappa, all from the stored predictions, with no re-run. Definitions: `va.metrics.classification`.
Two rules are ours: a cause at probability 0 is never a Top-5 hit, and tied causes count at their
expected value, so a failed answer (a uniform vector) scores 5 in 34; an abstention under the 0.4
cutoff is no cause. These are reported only. H1 and H5, the A6 rule and every choice stay on
agreement and resampled CSMF accuracy. Shown in `va score` (summary line), the summary and the
viewer (Top-5, kappa and weighted F1 columns; all of them in each run's "By cause grouping" table).
P3 on the outer folds, answer-always: Top-5 0.817, PCCC(1) 0.471, kappa 0.459, weighted F1 0.463.

### `cause-groupings` — each run is also scored at the WHO 2022 categories and Chu's Level 3

**2026-10-25.** Michael's decision; he approved both mappings and left out GBD Level 4. Each
record's probabilities are summed into groups and the grouped predictions scored like the 34
causes, as in Chu (2025, Table 3.6), except that our models were trained on the 34 causes and are
not retrained per level (Chu's were); reports say so. Levels for `phmrc_adult_gs34`
(`va.cause_groups`):

* **WHO 2022 VA cause categories**, 11 groups: VAs-01 to VAs-09 and VAs-12 of the WHO 2022 VA
  instrument (Annex Table A1.1), plus "Other non-communicable diseases", which spans several WHO
  chapters. Pneumonia goes to VAs-01, Acute Myocardial Infarction to VAs-04.
* **Chu 2025 Level 3**, 5 groups: Chu's broad groups less "indeterminate", which PHMRC's
  reference causes never are.

CCCSMF at a grouped level subtracts that level's own chance level, simulated the way Flaxman et
al. (2015) define 0.632 (0.647 for 11 groups, 0.660 for 5); the 34 causes keep 0.632. H1, H5 and
the viewer's target area stay on the 34 causes; a grouped figure is never a test result. Shown in
`va score --levels`, the summary (`levels` per result) and the viewer (a "Cause grouping" switch
above the chart and a "By cause grouping" table per run). Outer agreement, answer-always: P3 0.487
→ 0.623 (WHO) → 0.768 (Chu Level 3); P6.1.3 0.588 → 0.704 → 0.813.

### `p7-reopened` — P7 runs on PHMRC as two pairs: P1 or P2 with P5 on Claude

**2026-10-24.** Michael's decision, reopening `p7-on-hold` to check its expectation (P7 at or
below P6.1) with a number. Two options, each a conventional algorithm paired with the best
narrative model on the pooled outer folds, P5 on Claude Opus 5.5 (0.471):

| Option | Inputs |
|---|---|
| P7.1 | P1 (InterVA) + P5 on Claude |
| P7.2 | P2 (InSilicoVA) + P5 on Claude |

Each takes its inputs' out-of-fold probability vectors and chooses its combiner inside each outer
fold by the A6 rule, among P3's four families with 20 settings each (penalised multinomial
regression, random forest, XGBoost, small neural network). No soft voting, as the pipeline lists
only the trained combiners. On PHMRC, openVA's PHMRC mode trains P1 and P2 on each fold's training
records, and their stored out-of-fold sets are used like any trained input's. The code is P6.1's
(`ConventionalNarrativeFusion`, `va run p7`), with P1 or P2 required. P7 is secondary (A7) and
Claude-based, so it is reported beside H1 like the Claude P6.1 options, not as part of it; the
confirmation set is scored and decides nothing (`confirmation-set-reported-only`).

**Result, 2026-10-24** (`4e06adf`; CPU only, about 48 minutes each; pooled outer folds, no
cutoff):

| Pipeline | Agreement | Resampled CSMF accuracy | ECE |
|---|---|---|---|
| P6.1.1: P3 + P5 on Claude | 0.560 | 0.696 | 0.057 |
| **P7.2: P2 + P5 on Claude** (`2f89ad2ca8905139`) | **0.525** | **0.673** | 0.051 |
| **P7.1: P1 + P5 on Claude** (`8347f8d78cdc6fb3`) | **0.516** | **0.662** | 0.055 |
| P3 | 0.487 | 0.650 | 0.093 |
| P5 on Claude | 0.471 | 0.683 | 0.088 |
| P2 | 0.322 | 0.681 | 0.427 |
| P1 | 0.276 | 0.559 | 0.334 |

The combiners chosen were XGBoost and random forest in most folds (penalised regression once);
every fit met the CSMF constraint. P1 and P2 do add to Claude: 4.5 and 5.4 points over P5 on
Claude alone, and shuffling P1 or P2 costs 10–18 points of agreement on the test folds. But
P3 adds more: both P7 options stay 3.5 to 4.4 points below P6.1.1, which pairs the same Claude
run with P3. This confirms `p7-on-hold`'s expectation (P7 at or below P6.1) with a number.
Confirmation set (reported, decides nothing): P7.1 0.525, P7.2 0.524.

**The open-model pair, 2026-10-25.** Michael added two open-model options and their like-for-like
reference, so P7 is not answered by Claude alone: **P7.3** = P1 + P5 on Gemma 4 and **P7.4** = P2 +
P5 on Gemma 4, with P5 on Gemma 4 the best open narrative model on the pooled outer folds (prompt
v1, thinking off, `6565c45eb709bcd7`, 0.419); and **P6.1.5** = P3 + the same Gemma 4 run, a P6.1
option (with soft voting, as P6.1) outside H1. CPU only; the three ran side by side in about 67
minutes (about 13 CPU-hours in all).

| Pooled outer folds, no cutoff | Agreement | Resampled CSMF accuracy | ECE |
|---|---|---|---|
| P6.1.5: P3 + P5 on Gemma 4 (`1d03970de887c5ab`) | 0.539 | 0.695 | 0.040 |
| **P7.3: P1 + P5 on Gemma 4** (`371b57124cb6997d`) | **0.492** | **0.652** | 0.034 |
| **P7.4: P2 + P5 on Gemma 4** (`1fad78ebd81512fc`) | **0.489** | **0.656** | 0.048 |
| P3 | 0.487 | 0.650 | 0.093 |
| P5 on Gemma 4, v1 | 0.419 | 0.658 | 0.167 |

The same pattern as with Claude, more strongly. P1 and P2 add more to the weaker narrative model
(+7.3 and +7.0 points over P5 on Gemma 4 alone, against +4.5 and +5.4 for Claude), and the
combiner leans on them about as much as on Gemma 4 (shuffling P1 or P2 costs 13–23 points). But
P3 adds more still: P7.3 and P7.4 stay 4.7 and 5.0 points below P6.1.5, and only level with P3
itself. Combiners: XGBoost in most P7 fits; penalised regression in every outer P6.1.5 fit.
Confirmation set (reported, decides nothing): P6.1.5 0.541, P7.3 0.512, P7.4 0.514.

### `memorization-probes` — no evidence that the models memorized the PHMRC data

**2026-10-21.** Michael asked whether the pretrained models' scores could come from having read
the public PHMRC data (the OSF narrative file holds each narrative beside its cause). The
write-up, with the results table: `Docs/memorizations_test.md` in the capstone folder; code `va probe`
(`05b2e01`, scoring fix `efa3b2f`), after Bordt et al. (2024, COLM, arXiv:2404.06209). Each of the
four models was probed on its own, because memorization depends on each model's training data and
size (Carlini et al. 2023, ICLR): Gemma 4 26B-A4B, MedGemma 27B, Ministral 3 14B, Claude Opus 5.5.

| Model | Completion: 10+ shared words, own vs control | Recall from ID vs base rate 9.8% | Recall with site, sex, age vs baseline 17.1% |
|---|---|---|---|
| Gemma 4 | 0 vs 0 of 200 | 4.9% | 10.5% |
| MedGemma 27B | 0 vs 0 of 200 | 9.8% | 12.5% |
| Ministral 3 14B | 0 vs 0 of 200 | 8.2% | 9.8% |
| Claude Opus 5.5 | 0 vs 0 of 200 | 8.2% | 15.3% |

No model's 95% interval was above zero; most differences were negative. Reported per model in the
limitations as "no evidence of memorization at these tests", not proof of absence; no pipeline
result, choice or H1 verdict changes. Cost: about $8 of Claude and under an hour of the A100 pod.

### `h1-p6-2-run` — H1's P6.2 is P6.2.1 on Gemma 4, prompt v1

**2026-10-21.** Michael's decision. H1 compares P6.1 and P6.2 with P3. P6.1 was pinned
(`p6-1-options`: P6.1.4), but "P6.2 on the open models" was 12 runs: P6.2.1 and P6.2.2, on
Ministral 3 14B, MedGemma 27B and Gemma 4 26B-A4B, with prompts v1 and v2. H1's P6.2 is the best of
the 12 on the pooled outer folds: **P6.2.1 on Gemma 4, prompt v1** (agreement 0.462, resampled CSMF
accuracy 0.677), the same rule as every other choice (`holdout-confirmation-set`). It is also the
P6.2 input of P6.1.4. Chosen after the outer-fold scores were known, so its score carries a small
selection effect, to report. It is below P3 (0.487), so the expected verdict is that P6.2 does not
beat P3. Recorded in `Pipelines/Pipelines_1.7.xlsx` (2026-10-21).

### `confirmation-set-reported-only` — the confirmation set is scored and reported, and decides nothing

**2026-10-15.** Michael's decision, after considering dropping the confirmation set altogether.
Every run still scores it, and reports may show it, but no choice or decision uses it: not a
configuration, not an H1 or H5 verdict. This replaces "read once, for the chosen configuration"
in `holdout-confirmation-set`. The viewer hides it (`SHOW_CONFIRMATION_SET = false` in
`src/va/site_page.html`: no Records picker, no confirmation-set rows in a run's results, no
confirmation-set records in the records table); setting the switch to `true` shows it again.

**2026-11-21, after `interpretability-plan-frozen`:** the switch is `true` again, so the viewer
shows the confirmation set (the Records picker, each run's confirmation-set rows, the records
tables' holdout rows), and the hypothesis section shows H1's and H5's figures on it (`va hypotheses
--confirmation`). It still decides nothing.

### `p6-1-viewer-rows` — the viewer shows each P6.1 option by its best combiner on agreement and on CSMF accuracy

**2026-10-11.** Michael's decision, after a per-combiner breakdown of the four options on the
pooled outer folds (each family's best setting from each fold's own selection, refitted; the
rows chosen per fold reproduced the stored runs exactly):

| Option | Best on agreement | Best on resampled CSMF accuracy |
|---|---|---|
| P6.1.1 | XGBoost (0.563) | small neural network (0.726) |
| P6.1.2 | penalised multinomial regression (0.584) | small neural network (0.732) |
| P6.1.3 | penalised multinomial regression (0.588) | small neural network (0.728) |
| P6.1.4 | XGBoost (0.552) | small neural network (0.720) |

Each of these is stored as its own run, restricted to one combiner family
(`va run p6.1 --combiners <family>`, named `P6.1.x-<family>`); within the family the setting is
still chosen inside each fold. The viewer shows these eight rows and leaves the four A6-rule
runs out of its table (`HIDDEN_FROM_TABLE`). The family was picked after seeing the outer folds,
so these rows are **descriptive**. **H1 tests P6.1.4 as run under the A6 rule**, which stays in
the store; the Claude test likewise uses P6.1.1 to P6.1.3 as run under the A6 rule.

### `h1-claude-secondary-test` — H1 stays on the open models; Claude gets the same test, labelled as added later

**2026-10-10.** Michael's decision, after the Claude runs beat XGBoost (P6.2.2 on Claude 0.551
against P3's 0.487 on the outer folds). **H1 as pre-registered** is decided on the open-weight
models only. **The Claude variants** (P6.2.1 and P6.2.2 on Claude, and P6.1.1 to P6.1.3) are
tested with the same procedure, margin and Holm correction, reported beside H1 and stated as a
test added after the open-model results were known — not as part of the pre-registered family.
Why: Claude was added after those results and chosen on the outer folds, cannot be rerun
exactly (temperature 1, no seed, a closed model) and may not be allowed on the partner's data; a
separate, labelled test keeps the confirmatory claim clean and still tests the strongest
result.

### `p6-1-options` — P6.1 is four prediction-level options, each choosing its combiner inside the folds

**2026-10-10.** Michael's decision, from an outer-fold check of every pair and triple of stored
arms (simple average of their probabilities; confirmation set not read):

| Option | Inputs | Simple average | Ceiling | Role |
|---|---|---|---|---|
| P6.1.1 | P3 + P5 on Claude | 0.556 | 0.646 | Claude test (`h1-claude-secondary-test`) |
| P6.1.2 | P3 + P6.2.2 on Claude | 0.575 | 0.644 | Claude test |
| P6.1.3 | P3 + P4.1 + P6.2.2 on Claude | 0.580 | 0.698 | Claude test |
| P6.1.4 | P3 + P4.2 + P6.2.1 on Gemma 4 (v1) | 0.534 | 0.681 | P6.1 of the pre-registered H1 |

Each option takes its inputs' out-of-fold probability vectors and chooses its combiner inside
each outer fold, on that fold's out-of-fold predictions, by the A6 rule, among soft voting (the
average, nothing trained), penalized multinomial regression, random forest, XGBoost and a small
neural network. The inputs were chosen after looking at the outer folds, a selection effect to
report. Options 2 to 4 contain a P6.2 arm, so they are not independent of P6.2. P3.3 is not an
input: it has no out-of-fold set, and it adds almost nothing to P3 (right on 14% of P3's misses;
their average 0.486 against P3's 0.487), so its 25 extra fits (about $140) are not worth it.
Recorded in `Pipelines/Pipelines_1.7.xlsx`.

**Result, 2026-10-10** (built `f3dd737`; CPU only, about 25–43 minutes each; pooled outer
folds, no cutoff; confirmation set stored, not read):

| Option | Agreement | Resampled CSMF accuracy | ECE | Simple average of the inputs |
|---|---|---|---|---|
| P6.1.1 | 0.560 | 0.696 | 0.057 | 0.556 |
| P6.1.2 | 0.584 | 0.720 | 0.012 | 0.575 |
| P6.1.3 | 0.588 | 0.717 | 0.026 | 0.580 |
| P6.1.4 (H1, open models) | 0.552 | 0.699 | 0.032 | 0.534 |

The combiner chosen was penalised multinomial regression in most fits (XGBoost or soft voting
in a few); every fit met the CSMF constraint. P6.1.4 is 6.5 points above P3 (0.487) on the
outer folds, ahead of every single pipeline including P6.2.2 on Claude (0.551). No test has been
run; H1 and the Claude test come next.

### `p5-claude-opus` — P5 on Claude Opus 5.5 at high effort, prompt v2, batched; secondary

**2026-10-09.** Michael's decisions for the first hosted run (`hosted-llm-phmrc`):

1. **Model and effort:** Claude Opus 5.5 (`claude-opus-5-5`) at high effort (`--effort high`).
   No pilot against Fable 5.1 or medium effort: with one setting chosen there is nothing to
   select, so the confirmation set stays untouched until this run's single read
   (`holdout-confirmation-set`).
2. **Prompt:** `p5_v2` (frozen, `prompt-v2-frozen`).
3. **Batching:** `--batch` (Message Batches API, half price).
4. **Smoke test first,** at no more than $2. The full run is approved separately, on the price
   per record the smoke test measures.
5. **Budget:** 16,000 tokens per answer, thinking included, asked once; raised before the run,
   never during it, if the smoke test shows answers cut off.
6. **Repeatability:** a `va llm repeat` check after the full run, on 100 records with 3 passes,
   batched (about $12 at the middle estimate), because the model samples at temperature 1 with
   no seed.
7. **Before any spending:** the smoke test draws only from the outer folds, never the
   confirmation set; a batched run records each batch's id, so a restart collects its answers
   instead of paying for them twice.
8. **Role:** a secondary variant of P5 beside the three open models, outside the H1 family.
9. **Scope:** P5 only for now; P6.2.1, P6.2.2 and P3.2 on Claude are decided after P5's result
   and cost.

**Result, 2026-10-09.** Smoke test on 5 development records: 5 answers, none failed, $0.12. Full
run (config `6b7ebea953454aa2`), batched: 16:21 to 16:52, 5,645 requests in 7 batches, none
failed or cut off; about 345 output tokens an answer (thinking included; at most 866 in the first
batch, against a budget of 16,000). The prompt cache held: 18.6M input tokens read from it, 1.1M
written, 0.9M uncached. Estimated cost $27.57 at batch prices. Scores, no cutoff:

| | Agreement | Resampled CSMF accuracy | ECE |
|---|---|---|---|
| Pooled outer folds | 0.471 | 0.683 | 0.088 |
| Confirmation set (read once) | 0.462 | 0.667 | 0.099 |

Beside it on the outer folds: the best open-model P5 (Gemma 4, prompt v1) 0.419; the best
P6.2.1 (Gemma 4, v1, narrative and questionnaire) 0.462; P4.2 (Gemma 4 fine-tuned on the
narrative) 0.404; P3 (XGBoost on the questionnaire) 0.487, with resampled CSMF accuracy 0.650 and
ECE 0.093. No test is run on these differences (P5 is outside H1). The model samples at
temperature 1 with no seed; the repeatability check (item 6) measures how much of this is
chance.

**Repeatability, 2026-10-09.** 100 development records (outer fold 0's training records), the
run's answers and 3 new passes, batched (22:30 to 22:49, about $1.50 at the measured price):
the top cause was the same in 86% to 90% of records between any two passes (88% on average), and
7.2% to 7.8% of the probability moved. Open-model P5 on Ministral 3 14B, at temperature 0: 68.5%
and 31%. If about 12% of answers change between runs, one run's agreement on 4,519 records moves
by well under a point, so the 5-point lead over the open models is not chance; the 1.6-point gap
to P3 is a different question and is not tested.

**P6.2.1, P6.2.2 and P3.2 on Claude, 2026-10-09/10.** Michael's go-ahead after a smoke test of
each (5 records, $0.49 together). Same model, effort and batching; prompts `p6_2_v2` for P6.2.1
and P6.2.2, `p3_2_v1` for P3.2. No answer failed in any arm, and every fit met the A6 CSMF
constraint (no fallback). The account ran out of credit during P6.2.2 (00:52; the failed batch
was not billed); Michael added credit and the job resumed at 08:33 from the cached answers.

| Arm | Rule kept | Agreement, outer | Agreement, confirmation set | Resampled CSMF, outer | ECE, outer | Cost |
|---|---|---|---|---|---|---|
| P6.2.1 | V3 in all 6 fits | 0.546 | 0.538 | 0.729 | 0.059 | $102.54 |
| P6.2.2 | R3 in all 6 fits | 0.551 | 0.544 | 0.730 | 0.055 | about $115 (of which $41.28 measured after the restart) |
| P3.2 | V3 in all 6 fits | 0.414 | 0.414 | 0.657 | 0.114 | $100.51 |

The confirmation set was read once per arm, after its run. Claude on the narrative alone (P5)
0.471, on the questionnaire alone (P3.2) 0.414, on both (P6.2.1, P6.2.2) 0.546 to 0.551, against
P3 (XGBoost) 0.487. **Open:** whether the Claude P6.2 variants are secondary, as P5 on Claude is,
or members of the H1 family; Michael decides before H1 is run.

### `hosted-llm-phmrc` — Claude may run on the public PHMRC data now; private data still waits

**2026-10-08.** Michael's decision, while reviewing PR #11 (the hosted backend). The hosted
backend (`AnthropicBackend`, Claude Opus 5.5 and Fable 5.1) may send PHMRC records to Anthropic's
API now: PHMRC is public data, and the data owner's open ruling (`partner-processing-environment`) is about
the partner's narratives. For any label space that is not public, the backend stays off until the
data owner rules. The gate should follow the label space (the list `records.py` keeps for the viewer's
per-record tables), not a single environment switch.

**The backend as built (PR #11 with its review fixes, 2026-10-08).** Public label spaces need no
switch; `VA_ALLOW_HOSTED_LLM=yes` opens the rest and waits on the data owner. The hosted models always think
(adaptive thinking cannot be turned off on Opus 5.5 or Fable 5.1), so each has its own budget,
asked once (16,000 and 32,000 tokens), and its effort level pinned explicitly, by default the
API's own (medium on Opus 5.5, high on Fable 5.1); thinking and effort enter the configuration
hash and the answer cache's key. Any prompted run stops once more than a quarter of at least 50
answers fail, and the smoke test fails above 5%. The system prompt is marked for the prompt
cache; `--batch` uses the Message Batches API at half price. Rate limits are waited out
(`retry-after`). Run records carry the tokens and an estimated price. Nothing has run yet: no
Anthropic key is configured.

### `holdout-confirmation-set` — the PHMRC holdout is a confirmation set; choices are made on the pooled outer folds

**2026-10-08.** Michael's decision, in reply to the argument that showing holdout scores in the
viewer breaks the holdout's independence and the H1 verdict. The full response, with its
citations, is `Docs/Holdout_response_2026-10-08.md` on the project Drive.

What happened. The team chose the model behind each prompted arm, the prompt version (v1 or v2)
and the thinking mode with outer-fold and holdout scores in view. The holdout was therefore not
"touched once" as `HARNESS.md` §2 planned. H1 and H5 are unaffected in their inputs: they are
decided on the pooled outer folds, and the holdout is a confirmation with no second test
(`HARNESS.md` §2, §6).

The check (2026-10-08), on the 24 prompted variants of P3.2, P5, P6.2.1 and P6.2.2, top-1
agreement, no cutoff; 4,519 outer-fold records and 1,131 holdout records:

- **Same choices.** Each of the 19 choices was made on the pooled outer folds alone and compared
  with the holdout's pick. 16 of 19 pick the same variant; the rank correlation over the 24 variants
  is 0.923. The three that differ are ties: margins of 0.010 or less on the outer folds and 0.004
  or less on the holdout, with the order swapped. They are P6.2.1 prompt v2 (MedGemma or Gemma 4),
  P6.2.1 on Gemma 4 (prompt v1 or v2), and P6.2.2 on Gemma 4 v2 (thinking on or off). Every choice
  with an outer-fold margin above 0.012 holds on the holdout.
- **Winner's curse.** For the best variant of each arm, chosen on the outer folds, the holdout
  score is lower by 0.003 more on average than the arm's other variants. For P6.2.1 and P6.2.2 it
  is 0.016 and 0.012 more: within the noise of one holdout score (standard error about 0.015),
  but in the expected direction, and reported beside H1.
- **Shared drop.** Holdout scores are about 0.013 lower than outer-fold scores for chosen and
  unchosen variants alike; that part is not a selection effect.
- **Prompt v2.** Its gains held where they were large (P6.2.1 on MedGemma: +0.076 outer, +0.064
  holdout). Its guidance was written from development-record errors only (`prompt-v2-frozen`), so
  its outer-fold gain may still be optimistic.

The operative rules:

1. **Past choices are outer-fold choices.** Reports and the viewer say that the choices of model,
   prompt version and thinking mode rest on the pooled outer folds, and name the three ties as
   ties.
2. **The PHMRC holdout is called the confirmation set** in reports and the viewer. Reports say it
   was seen during development, give the check above as the evidence that this changed no choice,
   and give the shared drop of about 0.013. Code and stored runs keep the name `holdout`.
3. **From 2026-10-08, every choice between configurations is made on the pooled outer folds,**
   and the confirmation set is read once, for the chosen configuration only. The selection inside
   each outer fold (`HARNESS.md` §2, §6) is unchanged. First case: P3.3's 10-epoch run was chosen
   over the 5-epoch run (`finetune-epoch-limit-10`). Next: P6.3 and any prompt v3.
4. **No fresh PHMRC holdout.** It would mean re-splitting the data and re-running every arm,
   including the fine-tuned ones (the two P3.3 runs took about 44 and 50 H100-hours, about $155 and $175). The check
   shows it would change no choice, and would remove a selection effect of 0.003 on average and
   0.016 at most for any arm.

A test set that no choice has seen belongs to the data partner; see `partner-untouched-test` under Open.

### `finetune-epoch-limit-10` — the fine-tuned arms' search may train up to 10 epochs

**2026-10-07.** Michael's decision, after the 20-epoch test. The search's epoch limit (`TrainSettings.max_epochs`),
a default of 5 that §5 never fixed, binds for the long questionnaire texts: in the P3.3 run three
of six chosen candidates stopped at the limit. The test trained outer fold 0's four P3.3
candidates for 20 epochs on the real search split (2,892 training, 723 validation records), with
stopping off: the best validation loss came at epochs 9, 5, 6 and 3 (rank 8 at 5e-5, rank 8 at
1e-4, rank 16 at 5e-5, rank 16 at 1e-4), and every curve overfitted steadily after epoch 10
(loss 5 to 8.5 by epoch 20). The best agreement, about 0.455, matched the 5-epoch search's 0.456,
but the slow candidate (rank 8 at 5e-5, which the P3.3 holdout model chose) scored 0.393 at epoch
5 against 0.433 at its best epoch. The limit is now 10; the stopping rule is unchanged (one epoch
after the best validation loss). P3.3 is re-run under it, so that P6.3 − P3.3 compares arms trained
under one rule; the 5-epoch P3.3 run stays stored beside it. P4.2 is unaffected: every fit stopped
at epoch 2. The test cost about 5.8 hours on the 4-H100 pod.

**Result, 2026-10-08.** The 10-epoch P3.3 run (config `bb527ba3a2f43c4b`) chose 7, 5, 5, 3 and 6
epochs for outer folds 0–4 and 6 for the holdout model, so no fit reached the limit. On the pooled
outer folds (no cutoff) it scored agreement 0.449 against the 5-epoch run's 0.443, and resampled
CSMF accuracy 0.677 against 0.667, with ECE 0.070 against 0.069. It was chosen on these figures
under `holdout-confirmation-set`, and its confirmation set (holdout) was then read once: agreement
0.469, resampled CSMF accuracy 0.665, ECE 0.049. The 0.006 gain is the size of the GPU run-to-run
variation measured in `finetune-stop-on-loss`, so the two runs are close to a tie; the rule picks
the higher agreement. The run took 50.2 H100-hours over its 30 jobs, about $175 at $3.49.

### `p3-2-prompt-frozen` — P3.2's prompt is frozen before any full run

**2026-10-06.** `prompts/p3_2_v1.txt`, hash `9be693cb4e0505c9` with the `phmrc_adult_gs34` causes,
frozen after the five-record mechanical smoke test on Gemma 4 (pinned revision, vLLM 0.30.0):
under V1 and V3, 10 of 10 answers in the server-enforced format, none failed or retried; about
2,020 prompt tokens a record under V1 and 3,500 under V3. No score was read. The prompt is prompt
v2 for P6.2 without the narrative (`p3-2-p3-3-arms`); a change from here is a v2 of this prompt.
Decoding is P6.2's (temperature 0, seed 0), thinking off.

### `p3-2-p3-3-arms` — P3.2 and P3.3: the questionnaire alone, prompted and fine-tuned; secondary, never the comparator

**2026-10-06.** Michael added two pipelines that complete the design's input × method grid (the
questionnaire alone, through an LLM):

- **P3.2, questionnaire with a prompted LLM.** P6.2.1 without the narrative: demographics and the
  coded questionnaire under rules V1 and V3, the rule chosen inside each fit as in P6.2.1, on
  Ministral 3 14B, MedGemma 27B and Gemma 4 26B-A4B, **no reasoning** (thinking off). Its prompt is
  prompt v2 with the narrative removed, a new file frozen before any full run.
- **P3.3, questionnaire with a LoRA-tuned LLM.** P6.3 without the narrative: Gemma 4, 16-bit LoRA,
  the classification layer, rule **V3**, **30 fits, no out-of-fold set** (`p6-3-no-oof`'s
  reasoning), the same search and stopping rule as P4.2 and P6.3.

**Both are secondary and are never the comparator.** H1 compares the A6 arms with the best of
A1–A3, and that set is pre-registered as P1, P2 and P3 (P3.1). Admitting arms added after the
plan would change the test, so P3.2 and P3.3 are excluded from the comparator pick and from the
A6 selection constraint, and a test enforces it. What they answer: P3.2 against P6.2.1 and P3.3
against P6.3 measure what the narrative adds, prompted and fine-tuned; P3.3 against P3 sets a
fine-tuned LLM against XGBoost on the same questionnaire. Cards: `docs/cards/P3.2.md`,
`docs/cards/P3.3.md`.

**Arm: A3, secondary** (Michael, 2026-10-06). Arms are defined by input — A3 the questionnaire, A4
the narrative, A6 both — as for P4.2 (fine-tuned narrative, A4 secondary) and P6.2 (prompted, both
inputs, A6 rather than A5).

**Built 2026-10-06.** P3.2 is `StructuredPrompted` (`va/pipelines/p6_2_fusion.py`), P6.2.1's
class with no narrative field: it refuses a prompt that has one, and its user message never
mentions a narrative. Its prompt, `prompts/p3_2_v1.txt`, is prompt v2 for P6.2 with the narrative
removed (a test holds the rest word for word), not frozen. P3.3 is `LoraStructured`
(`va/pipelines/p4_2_lora.py`). The prompt loader now accepts a user section with `{narrative}` or
`{questionnaire}`; P5 checks for the narrative field itself.

### `finetune-stop-on-loss` — the search's epoch count is chosen on validation loss, not agreement

**2026-10-05.** Michael asked whether the fine-tuned arms should stop on agreement; kept on loss.
With 723 validation records agreement moves about 2 points by chance, so an epoch picked on it is
partly random; loss uses each record's whole probability vector, and it is what CSMF accuracy and
calibration (ECE) depend on. In the first eight P4.2 search curves agreement peaked at the same
epoch as loss in seven, and in the eighth by 0.006. Agreement still chooses between the four
candidates, as §5 pre-registered.

**2026-10-05, the 15-epoch test: patience 1 stays.** Outer fold 0's four P4.2 candidates were
trained for 15 epochs on the same split, every epoch checked (2.3 H100-hours). In all four, epoch
2 had both the lowest validation loss (2.22–2.44) and the highest agreement (0.36–0.42); there was
no second minimum. The loss climbed to 10–12 by epoch 15 and agreement settled at 0.31–0.38, plain
overfitting. **Training is not bit-reproducible on the GPU:** the same candidate and seed gave
epoch-2 agreement 0.390 in the P4.2 run and 0.422 here (loss 2.29 against 2.22), so differences
of a few points between candidates on 723 records are partly run-to-run noise.

### `finetune-lr-grid` — the fine-tuned arms search learning rates 5e-5 and 1e-4, with gradients clipped at 0.1

**2026-10-05.** Michael's decision, after the smoke tests. The search grid of
`docs/pipelines.md` §5 keeps its shape (LoRA rank 8 or 16 × two learning rates, four candidates)
but its rates fall from 1e-4 and 2e-4 to **5e-5 and 1e-4**, and gradient clipping tightens from
1.0 to **0.1**. Evidence: in the P4.2 smoke fit (rank 8, rate 1e-4, inner fold 0 of outer fold
0) the validation loss went 3.20, 2.52, 2.52, then jumped to 3.09 in epoch 4, as Axolotl's
Gemma 4 notes predict (intermittent gradient spikes 100–1,000 times their neighbours; they
advise 5e-5 with clipping at 0.1). The change was made before any P4.2 or P6.3 run, on one
development fit, and changes no reported figure.

### `finetune-head-lr` — the classification layer learns at ten times the adapters' rate

**2026-10-05.** Michael's decision, after the smoke tests. The classification layer
(`finetune-classification-head`) starts from random weights, while the adapters start as a
no-op on a trained model; at the adapters' rate the layer learned slowly (smoke fit: epoch 1
agreement 0.09 on the validation records, near the cause frequencies). It now takes ten times
the adapters' rate, through the same warm-up. The worker's trainer version is 2, so no result
cached under version 1 is read for a version-2 fit.

### `finetune-weights-local` — the training pod loads the weights from its container disk

**2026-10-05.** Measured on the 1-GPU smoke pod: before the first training step a job spent 2.5
minutes importing Unsloth and 9.1 minutes loading the 52 GB model from the volume disk at
`/workspace` (about 95 MB/s), against 36 seconds of training in a 5-step job. Four jobs loading
at once on a 4-GPU pod would share that disk. So the pod keeps the Hugging Face cache on its
container disk (`HF_HOME=/root/hf`, container disk 120 GB, Michael 2026-10-05), which is the
host's local disk; a volume disk is optional and holds only jobs and results. Each job still
loads the model in its own process: keeping one loaded model per GPU across fits would remove
the overhead but risks carrying training from one fit into the next, so it was not taken.

### `p6-3-no-oof` — P6.3 makes no out-of-fold set: 30 fits, not 55

**2026-10-05.** Michael's decision. An out-of-fold set exists so a meta-learner (P6.1, P7) can train
on base predictions without leakage. Nothing is trained on P6.3's outputs: P6.1's pairings fuse
separately trained learned models, and P7 is on hold. No reported figure reads it either: H1, H5,
the outer-fold scores and the holdout read outer-fold and holdout sets, P6.3 selects its
configuration and epochs on inner fold 0 inside each fit, and the pooled outer folds give one honest
prediction per non-holdout record for record-level comparisons. Skipping saves the 25 out-of-fold
fits, about 45% of P6.3's cost on V3. The cost: no development-stage scores for P6.3, and a contract
change — an arm may declare that it makes no out-of-fold set; the runner then builds none, the store
and the site accept its absence, and `require_oof()` refuses any attempt to stack it. Reversible: the
25 fits can be added later, and the 30 already in the fit cache are not repeated.

### `finetune-gemma4-lora16` — P4.2 and P6.3 fine-tune Gemma 4 with 16-bit LoRA

**2026-10-04.** Michael's decision. Both fine-tuned arms start from the checkpoint pinned for the
prompted arms, `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`,
and train 16-bit LoRA adapters through Unsloth. This replaces "the pinned local model" (Ministral 3
14B) and the 4-bit NF4 QLoRA that `docs/pipelines.md` §5 fixed. Reasons: Gemma 4 was best or tied
for best in every prompted arm and uses about 4B active parameters per token, so a fit costs a
fraction of a dense 27B model's; Unsloth's guide for this mixture-of-experts model recommends
16-bit LoRA over 4-bit QLoRA, because routing and 4-bit quantization interact poorly. The 16-bit
weights take about 52 GB, so each fit needs an 80 GB GPU. Thinking mode plays no part: the arms
are trained to answer the cause directly, because PHMRC has labels but no written reasoning to
train on. The search (rank 8 or 16 × learning rate 1e-4 or 2e-4, one inner selection split,
early stopping, epochs reused) is unchanged. The cost figures in §5 assumed about 560 records
per fit and are replaced after the timing test.

**2026-10-05: Unsloth confirmed over Axolotl** (Michael). Both support Gemma 4 26B-A4B with
mixture-of-experts kernels. Unsloth recommends 16-bit LoRA for this model, while Axolotl documents
only a 4-bit expert configuration; Axolotl's strength, one fit split across GPUs, is not used
here (one fit per GPU); and the worker builds each fit in code, which suits Unsloth's Python API.
The worker puts adapters on the language layers' attention and MLP modules; whether they reach
the expert layers is what the smoke test reports.

### `finetune-classification-head` — the fine-tuned arms read their 34 probabilities from a classification layer

**2026-10-04.** Michael's decision. P4.2 and P6.3 put a classification layer over the cause list
on top of the tuned model and train it with the adapters. One forward pass gives all 34
probabilities, with no text to parse and no failed answers. The alternative, scoring each
cause name as generated text, was not taken. The timing test confirms the layer works for
Gemma 4 before the full runs.

**2026-10-05: the layer is the worker's own.** transformers has no Gemma 4 classification class
(Gemma 2 and 3 have one; issue 45373 was closed and pull request 45294 is still open), so the
worker puts a linear layer on the decoder's last-token hidden state and trains it with the
adapters; its bias starts at the training records' log cause frequencies. If Unsloth's speed-ups
do not survive the extra layer, the fallback keeps this decision's properties: the model's own
output layer restricted to 34 single label tokens.

### `p6-3-arm` — P6.3, fine-tuned data-level fusion, on the full questionnaire

**2026-10-04.** Michael added P6.3: the trained counterpart of P6.2. Gemma 4, tuned as above, reads
demographics, the questionnaire and the narrative in P6.2.1's order. Input rule **V3**, every
coded question with its answer (about 2,000 Gemma 4 tokens of questionnaire per record), fixed in
advance, so the arm adds no rule search. P6.3 is **secondary**: it is outside the H1 family, so
the Holm correction for P6.1 and P6.2 is unchanged. It was added before any P6.3 result existed,
because every LLM gained when the questions joined the narrative (P5 against P6.2.1, prompt v2:
Ministral 0.388 → 0.422, MedGemma 0.408 → 0.453, Gemma 4 0.414 → 0.452). Comparisons it serves:
against P4.2 (what the questions add under fine-tuning), against P6.1 (one tuned model against a
stack), against P6.2 (what training adds over prompting). Its search is P4.2's, without the out-of-fold
fits (`p6-3-no-oof`).

**Result, 2026-10-21** (config `b1b34880eeda95e0`; card `docs/cards/P6.3.md`). Run on Michael's go
on the 4-H100 pod `va-H100-migration`, after a smoke test (no text cut at 3,584 tokens, 64.3 GB
peak, about 4,800 training tokens a second warmed up). 30 jobs, 28.5 H100-hours, 460 minutes, about
$107 of pod time, against an estimate of about $205: 22 of the 24 search fits were best at epoch 2,
so every fit trained 3 epochs or fewer but one. Michael set a $275 notice, not a stop; it was not
reached. Every fit chose 2 epochs; the outer folds all chose rank 16 at 1e-4.

| Pooled outer folds, no cutoff | Agreement | Resampled CSMF accuracy | ECE |
|---|---|---|---|
| **P6.3** | **0.525** | **0.711** | 0.085 |
| P6.1.4 (H1's P6.1) | 0.552 | 0.699 | 0.032 |
| P3 (comparator) | 0.487 | 0.650 | 0.093 |
| P6.2.1 on Gemma 4, v1 (H1's P6.2) | 0.462 | 0.677 | 0.166 |
| P3.3 | 0.449 | 0.677 | 0.070 |
| P4.2 | 0.404 | 0.663 | 0.111 |

The narrative adds 7.6 points under fine-tuning (against P3.3), the questionnaire 12.1 (against
P4.2), and training beats prompting the same model on the same inputs by 6.3 (against P6.2.1).
P6.3 is the only single open-model pipeline above P3 (+3.8 agreement, +6.1 CSMF accuracy); the
stack P6.1.4 stays 2.7 points ahead on agreement. Descriptive: P6.3 is outside H1 and no test is
run. Confirmation set (reported, decides nothing; `confirmation-set-reported-only`): agreement
0.555, resampled CSMF accuracy 0.707.

### `training-pod` — fine-tuning runs on a separate pod with four H100s, started and stopped by Michael

**2026-10-04.** Fine-tuning runs on its own pod, four H100 80 GB GPUs, one fit per GPU, in
whichever data centre has them. Michael starts and stops it; the harness and its assistant never
start, stop, resume or change a pod (`pod-control`). The serving pod is separate. A pod outside
EUR-IS-1 cannot mount the network volume, so it downloads the weights once, with the token. Every
fit is checkpointed, so a stopped pod loses at most the fit in progress. Training sends labelled
records to a rented GPU: fine for public PHMRC; for private data it waits on `partner-processing-environment`.

**2026-10-05:** the disks are a 120 GB container disk holding the weights
(`finetune-weights-local`) and, optionally, a volume disk at `/workspace` for jobs and results.
The template is `unsloth/unsloth:core` at the pinned digest with the bootstrap start command and
port 8001; a pod deployed from a vLLM template cannot run the worker (its entry point is
`vllm serve`).

### `p7-on-hold` — P7 is on hold; nothing is built or run for it on PHMRC

**2026-10-04.** Michael put P7 (A7, the secondary arm that combines P1 and P2 with the narrative
model) on hold. On PHMRC, P1 and P2 trail P3 by 17 to 21 points of agreement. On development
records only, P2 is right on 3.7% of the records that both P3 and P6.2.1 on Gemma 4 miss, and P1
on 3.1%; P4.1 is right on 6.0% of them. So P1 and P2 add little that a meta-learner could use, and
P7 on PHMRC is expected at or below P6.1. The decision was taken before any P7 result existed.
A7 is secondary and carries no part of H1, so the hypothesis family is unchanged. P7 may be
reopened on the partner's data, where P1 and P2 run without labels and the trained arms have far fewer
labelled records to learn from.

### `p5-model-pinned` — P5 runs Ministral 3 14B Instruct in BF16 on a rented A100

**2026-09-30.** The model: `mistralai/Ministral-3-14B-Instruct-2512-BF16` (Apache 2.0), Mistral's
Hugging Face-format copy of Ministral 3 14B Instruct, revision
`3cea74c1ebaf5ce5f5a2553de470e2ceab825142`, served by vLLM 0.29.0 (`vllm/vllm-openai:v0.29.0`) in
BF16 on one A100 80 GB at RunPod, with a network volume for the weights. Chosen after Google Cloud
refused GPU quota on a paid account with no recent spend (automatic denials, no recourse on Basic
support), and over Cloud Run / Vertex detours and the Mac (a 4-bit model is a different model, and
5–9 hours a pass). BF16 on an A100 is also what P4.2's LoRA will use, so the tuned and the untuned
model are the same weights at the same precision. `:latest` of the vLLM image was refused on the
first start (its transformers 5.17 broke Pixtral-based models, vllm-project/vllm#58755) — the tag
is pinned for that reason too. The server's address and key live in the environment
(`~/.config/va/llm.env`), outside every repository and outside Drive. Public PHMRC data only: the
data owner's ruling on hosted processing (`partner-processing-environment`) is untouched.

### `p5-prompt-v1` — the prompt, the answer, the budgets and the fallbacks

**2026-09-30.** `prompts/p5_v1.txt`, hashed into every run with the cause list and the redaction
tokens filled in (`4a7988e567a490fc` with the `phmrc_adult_gs34` causes). Its structure follows Chen et al. (2025, LAVA, arXiv:2509.09602, on PHMRC with the
same 34 adult causes): step-by-step reasoning through the timeline, underlying cause against
complications and immediate mechanism, comorbidities and injuries; up to five causes; a
one-sentence rationale. Two deliberate differences: **narrative only** (LAVA's prompt also carries
demographics and the symptom responses — that is P6.2's territory; Wen et al. 2025 is the
narrative-only setting), and **numeric probabilities** rather than high/medium/low, because the
harness needs a vector. Michael's choices on what the card left open:

- **The server enforces the answer.** vLLM's structured output with the causes as an enum: no
  mapping rule, no unmappable answer. The vector is the listed probabilities normalised, zero
  elsewhere.
- **Reasoning budget scales with the narrative**: "about as many words as the narrative itself,
  at least 60". Measured on the joined file (5,798 records): narratives run 4 to 462 words, median
  62, mean 82, 90th percentile 182; 120 words flat was too little for the long tail.
- **Decoding** temperature 0, seed 0, `max_tokens` 1,000 (covers the 99th-percentile narrative with
  room). **A cut-off answer is retried once at 2,000**, then the record gets a uniform vector and is
  counted. **No narrative**: uniform, counted.
- **Repeatability check**: the first 200 sorted development records of outer fold 0 that have a
  narrative, three repeat passes, each with its own cache key; reported as top-cause agreement and
  probability mass moved between passes.
- **Prompt development on development records only** (`va score --stage oof`); the prompt is
  frozen and its hash recorded here before the outer folds and the holdout are read.

### `a6-csmf-constraint-figure` — the A6 selection constraint reads CSMF accuracy on resampled compositions

**2026-09-30.** Closed by Michael. The 5-point CSMF constraint in the A6 selection rule
(`a6-selection-rule`) is read on the resampled-composition figure (`csmf_accuracy_resampled`,
the H5 figure), never on the natural one.

*Why.* On the records' natural cause mix, every configuration calibrated to the training
frequencies scores near 1.000 — P3 0.989, P4.1 0.993, and a model that ignores every record and
emits the training frequencies scores 1.000 — because the folds are stratified and each fold's
true mix is the training mix. A constraint read there excludes nothing, not even the base-rate
model. On the resampled compositions the base-rate model falls to chance and a model that reads
records follows the mix, so "within 5 points of the comparator" means what it says. It is also
the figure H5 is decided on, so selection and the final test read one quantity. Recorded before
P6.1 or P6.2 exists.

### `p5-three-models` — every prompted arm runs on three pinned models, each its own pipeline

**2026-10-01.** Michael's decision after the Gemma survey: P5, P6.2.1 and P6.2.2 each run on three
open-weight models, as sub-pipelines with the model in the id (`P5-ministral3-14b`,
`P5-medgemma-27b`, `P5-gemma4-26b-a4b`, and the same tags on P6.2.1 and P6.2.2). The registry is
`MODELS` in `va/llm.py`; each entry pins the Hugging Face id and revision, the vLLM image that
serves it, and the request fields it needs:

| Tag | Model | Why | Licence / access | Image |
|---|---|---|---|---|
| `ministral3-14b` | `mistralai/Ministral-3-14B-Instruct-2512-BF16` @ `3cea74c1` | the pinned baseline every prompted arm was first run on | Apache 2.0 | `vllm/vllm-openai:v0.29.0` |
| `medgemma-27b` | `google/medgemma-27b-text-it` @ `5b667cf2` | the **knowledge** arm: Gemma 3 27B tuned on medical text (MedQA 89.8 against the base's 74.9; AfriMed-QA 84.0 against 72.0); an older reasoner, no thinking mode | Health AI Developer Foundations terms (redistribution only with the restrictions attached; "clinical use" includes research studies); gated on Hugging Face, so the pod needs `HF_TOKEN`; **public PHMRC data only** | `v0.29.0` (a Gemma 3 model) |
| `gemma4-26b-a4b` | `google/gemma-4-26B-A4B-it` @ `4d7ae498` | the **reasoning** arm: Gemma 4 mixture of experts, 25B total, 3.8B active (GPQA Diamond 82.3 against Ministral's 71.2; MMLU-Pro 82.6); decodes like a 4B model | Apache 2.0 | `v0.30.0` (Gemma 4 needs it; it broke Ministral's Pixtral path, hence two images) |

Pinned alike for all three: the prompt, the schema, the decoding (P5 v1's), the budgets and the
fallbacks. **Gemma 4's thinking mode is off** (`chat_template_kwargs.enable_thinking=false` on
every request, recorded in the configuration), so the three models get the same prompt and the
same budget; a thinking-mode run would be a separate configuration. Each (arm, model) pair is its
own pre-registered configuration, developed on `--stage oof` only, with its own hash, run record
and selection log; the model is not chosen on test folds.

*The rename.* The three Ministral runs of 30 September–1 October were re-created under the new
ids from the answer cache (`--cache-only`: no server, no new answers; the scores are identical —
0.354, 0.385, 0.373 on development folds) and the untagged folders archived beside the store, so
the records and hashes are genuine rather than patched. P5's repeatability record was carried
over: it belongs to the same answers.

*Why three and not one.* MedGemma answers whether medical knowledge is our bottleneck; Gemma 4
answers whether reasoning is. If MedGemma wins, its licence goes to CHAIC with a number in hand.

### `pod-control` — pods are the operator's; the harness never stops or starts one unasked

**2026-10-01.** `scripts/runpod_pod.py` drives RunPod through its API (create, point at a model,
wait for the server, status; stop and terminate only with `--yes`). On 1 October an idle pod was
stopped through the API without Michael's word and could not be resumed: a stopped pod stays
tied to its host, whose GPU had gone. Rule: no stop, resume, edit or terminate of a pod without
an explicit instruction for that pod; the sweep leaves pods running at the end unless told
otherwise, and says so. The RunPod and Hugging Face keys live in `~/.config/va/llm.env` with the
server key, never in the repository, and are never printed.

### `p6-2-verbalisation-v1` — P6.2 comes in two arms; P6.2.1 verbalises the harness's coded symptoms under two pinned rules

**2026-10-01.** Michael's decisions for the data-level fusion arm (plan of 2026-09-30):

- **Two arms.** `P6.2.1` reads the 166 openVA-binarised symptoms the harness holds — exactly
  P3's structured information — and `P6.2.2` (to be built after) reads the raw PHMRC
  questionnaire, with durations, categories and counts as the family gave them. P6.2.1 isolates
  what the narrative and the model add to P3's inputs; P6.2.2 measures the richer inputs.
- **Two verbalisation rules**, `va/verbalize.py`, hashed over the rule, the statement table and
  the question texts used: **V1** (positives only: the questions answered *yes*, grouped by
  questionnaire section; *no* and *don't know* left out) and **V3** (the full questionnaire:
  every question with its answer, in order, under section headings). V2 (positives plus
  unknowns) was considered and not taken. On the joined file V1 runs to a median of ~180 words
  and V3 to ~1,320.
- **The 58 derived symptoms** — openVA's threshold and grouping rules (`toBinary_file9`,
  `toBinary_file10`, `toBinary_unhandeled`), whose codebook text is the raw question — get their
  own statements (`DERIVED`), one for *yes* and one for *no*: "the fever lasted more than 8.8
  days", "the rash was on the trunk". The cutoffs are days (IHME's derived duration columns are in
  days: an hour appears as 0.0417). Sex and age columns are dropped from the questionnaire because
  the demographics line states them exactly. A column outside the five sections goes under
  "Other questions", so nothing is dropped unnoticed.
- **Demographics in the prompt: age, sex and site** — LAVA's choice (Chen et al. 2025). This
  differs from P3, which excludes site; the difference is recorded, not hidden.
- **The 14 prior-diagnosis (HCE) questions stay**, as P3 had them.
- **Order: demographics, questionnaire, narrative** (LAVA's order).
- **Selection between V1 and V3 by the A6 rule**, inside each fit, on its selection folds:
  highest agreement among rules whose resampled CSMF accuracy is within 5 points of the
  comparator's on the same development records (`a6-selection-rule`,
  `a6-csmf-constraint-figure`). The out-of-fold set predicts each selection fold by the rule
  chosen on the other selection folds. Because the choice reads labels, the arm declares
  `trains=True`: a configuration chosen on labels is a fit, whatever is or is not trained.
- **A record with no narrative is still asked** — it has a questionnaire — with the narrative
  line saying none was recorded. P5's uniform fallback for no narrative does not apply.

Not yet frozen: the rules and the prompt are developed on `--stage oof`; the freeze records the
config hash here, as for P5.

### `p6-2-2-raw-questionnaire` — P6.2.2 reads the raw PHMRC answers through a side table, under rules R1 and R3

**2026-10-01.** The second arm of P6.2 (`p6-2-verbalisation-v1`) reads the questionnaire as the
family answered it. A new export in the data pack, `harness_export/export_phmrc_raw_for_p6_2_2.py`,
writes a side table keyed by `sid` with the 162 raw columns of sections a1–a5, values verbatim
(110 yes/no, 29 numbers — IHME's derived durations, in days — 19 categories, 4 short "other,
specify" texts), with a codebook naming each column's question, type and unit, and a manifest
with input and output hashes. The guards of the first export hold: never `word_*`, `gs_*`, `g*`,
`a6_*` or `a7_*`; the script refuses any other column. The harness data file is unchanged — the
arm takes the side table through `--raw-answers` and `--raw-codebook` and checks it covers every
labelled record — so the fold file, the loader and every other arm are untouched.

Two pinned rules (`RawVerbaliser`, hashed over the rule and the codebook, not the answers):
**R1** states the answers that carry information — every *yes*, every number above zero with
its unit, every category chosen, every short text; *no*, zero, "don't know", "refused" and
blanks are left out — and **R3** states every question with its answer as given. Durations are
written as the family would say them (90 days as "90 days (about 3 months)", 0.0417 days as
"about 1 hour"). The "other, specify" texts are included: they are the family's words, like the
narrative, and are what P6.2.2 exists to read; the first export dropped them only because openVA
codes any text as *yes*. On the joined file R1 runs to a median of ~280 words and R3 to ~1,470;
the worst prompt is ~2,300 words, inside the window. Same prompt, decoding, selection rule and
fallbacks as P6.2.1; the sample prompt on the viewer is filled from the same fabricated death.

### `p6-2-prompt-v1` — the P6.2 prompt is P5's with the questionnaire added

**2026-10-01.** `prompts/p6_2_v1.txt` (hash `ad360b7dad55d47a` with the `phmrc_adult_gs34`
causes): P5 v1's physician framing, cause list, redaction rule, reasoning budget, answer format
and server-enforced schema, plus one paragraph: the model is given age, sex, site, the family's
answers to a fixed questionnaire and the narrative; it is to use all of them, treat an unlisted
question under a positives-only questionnaire as answered no or not known, and say in its
reasoning where the questionnaire and the narrative disagree. The user template is
`{demographics}`, `{questionnaire}`, `NARRATIVE:`, `{narrative}`. **Decoding is P5 v1's**
(temperature 0, seed 0, 1,000 tokens, one retry at 2,000, then uniform), so the P5-versus-P6.2.1
comparison changes one thing only; an anti-loop setting, if ever taken, is a joint v2 of both
arms. The worst-case prompt on the joined file (V3 plus the longest narrative) is about 2,100
words, inside the 8,192-token window with the output budget, so the pre-declared truncation
rule is: none; the build refuses a prompt that would not fit.

### `p5-v1-frozen` — prompt v1 is the pre-registered P5 baseline; its outer results may be read

**2026-09-30.** After the first full run (`results/P5/ce5e3bf14126cedc/009a14fe819a94a7`, prompt
hash `4a7988e567a490fc`, 87 minutes), Michael froze prompt v1 as P5's baseline: config hash
`ce5e3bf14126cedc`, recorded here and in the prompt file's header. From this point the outer
folds and the holdout of this configuration may be read and shown, and the prompt file is not
edited. Any change — a decoding setting against the looping seen in this run, a shorter reasoning
budget, another wording — is a new version with its own hash, run and row in the viewer, and is
developed on `--stage oof` before its own freeze. What the first run found is in pipelines.md
(P5): 93.0% answered, 5.5% cut off (almost all the model repeating itself), 1.5% abstentions.

### `prompt-v2-frozen` — prompt v2 is frozen before any run; v1 stays the baseline and both are reported

**2026-10-02.** Michael froze prompt v2 for the three prompted arms before a single full-run
answer was seen (path A of the two discussed: the alternative was to run v2 unfrozen, revise
into a v3 on the development figures, and freeze that). `prompts/p5_v2.txt` (hash
`94101552eb929e46`) and `prompts/p6_2_v2.txt` (hash `c726f8b60f0f927f`), both with the
`phmrc_adult_gs34` causes. The two files carry one text and differ only where the inputs force
it (the INPUTS paragraph, the example's input lines, the user message); a test holds them
together. The text follows LA-VA's plan (Chen et al. 2025, Appendix A): coder role, the task in
four steps, the causes on one line, an analysis framework, an adult guidance block of eleven
pairwise differentials, a cause hierarchy, one invented example. The reasoning is not written
out: the `[answer]` section fixes the server-enforced JSON to `rationale` and `causes`, so the
schema hash differs from v1's. Decoding is v1's (temperature 0, seed 0, 1,000 tokens, retry at
2,000). Every statement in the guidance block has a published source (`prompts/v2_README.md`:
Murray 2011's gold-standard definitions and cause list, ICD-10 Volumes 1 and 2, WHO fact
sheets and specialty definitions, NICE NG12); none comes from our own confusion counts, which
Michael ruled out as a leak that would travel badly to other data. No physician reviewed the
block; Michael decided to proceed without that review.

The only check before the freeze was mechanical: a five-record smoke test on MedGemma for each
arm, confirming the two-field answers parse and nothing loops; no score was read. From this
point the outer folds and the holdout of the v2 configurations may be read and shown. **v1
stays the pre-registered baseline and v2 is reported beside it** (Michael may revise this
reporting choice). Any change to the v2 text is a v3 with its own hash, run and row. The nine
v2 runs (P5, P6.2.1, P6.2.2 on Ministral 3 14B, MedGemma 27B and Gemma 4 26B-A4B) started at
22:46 on 2026-10-02, MedGemma first.

### `viewer-phmrc-records` — the viewer shows the prompted arm's answers per record, for public data only

**2026-09-30.** Michael's decision, taken with the two limits in view: the standing rule that
record-level data never enters git or the viewer (DATA_POLICY.md), and GHDx's terms, which allow
use of PHMRC but not redistribution. The run viewer may carry, in a second encrypted file
(`records.enc`, `va/records.py`), one row per labelled record the prompted arm scored: record
id, narrative, sex, age and site, fold, the physician's cause, the model's top cause and listed
causes with probabilities, the match, how the answer went and whether it was retried, and the
model's rationale and reasoning. Two conditions in code: the label space must be in
`PUBLIC_LABEL_SPACES` (the build refuses otherwise), and the build must ask for it (`va site
build --records`). The file lives on `gh-pages` behind the access code, never on `main`. The
other arms' causes per record were considered and left out ("no need").

*Why.* The team needs to read what the model said about a death next to what the physician
said, and the reasoning that led there; aggregates cannot show where a prompt goes wrong.
PHMRC is public data, and the code keeps the table off the open web. The exception is written so
it cannot widen by accident: a label space outside the allow-list is refused at build time, and
partner data will never be in that list.

### `h5-resampled-composition` — CSMF accuracy that carries evidence is scored on resampled cause compositions

**2026-09-27.** CSMF accuracy keeps Murray's formula, `1 − Σ|pred − truth| / (2 (1 − min truth))`,
but is reported twice, and only one of the two is evidence:

- **Resampled composition** (`csmf_accuracy_resampled`, the H5 figure, `H5_COMPOSITION`). The test
  records are reweighted by true cause to 500 compositions drawn from a flat Dirichlet over the
  causes present (`N_COMPOSITIONS`, `COMPOSITION_SEED = 0`, so every arm meets the same 500), the
  formula is applied against each composition, and the mean is reported. Murray et al. (2011)
  resampled records to random compositions for the same reason; reweighting is that procedure's
  expectation, without its sampling noise. Inside the H5 bootstrap each resample of records is
  scored on the same 500 compositions for both arms.
- **Natural composition** (`csmf_accuracy`): the records' own cause frequencies. Reported beside
  the first, in the viewer, the score table and the summary line, labelled as descriptive. It is
  never cited as evidence and no decision reads it.

*Why.* P3 on PHMRC scored CSMF accuracy 0.989 (CCCSMF +0.971) on the pooled outer folds, which
looked too good. It was: a prediction that ignores every record and emits the training cause
frequencies scores **1.000** on the same folds. The folds are stratified, so every test fold's
true composition is the training composition, and a model fitted by likelihood is calibrated to
that composition — its mean predicted vector converges on it whether or not a single record is
read. So on the natural composition the probability-aggregated CSMF accuracy of any calibrated
model saturates, and an H5 difference measured on it could not fail. Under resampling the
base-rate prediction falls to chance, because its predicted CSMF does not move with the
composition, while a model that reads records follows it.

*What changed.* `paired_csmf_difference` takes `composition` (default `RESAMPLED`); `h5_decision`
passes `H5_COMPOSITION`; `ArmReport` gains `csmf_accuracy_resampled` and `cccsmf_resampled`;
the viewer's "CSMF accuracy" and "CCCSMF" columns now show the resampled figure, with
"(natural)" columns beside them. Recorded before any H5 verdict exists: no A6 arm has been built.

*Not chosen.* Replacing Murray's formula (it is the field's measure; the fault was the
composition, not the formula). Making the assignment-based CSMF the primary figure (it drifts
less with calibration but still tracks the base rate; it remains available as `method`).
Reporting the natural figure alone with a caveat (a caveat does not stop a number being cited).

### `phmrc-conventional-arms-train` — P1 and P2 on PHMRC run openVA's PHMRC mode, trained per fold

**2026-09-27.** On PHMRC data, P1 and P2 use `codeVA(data.type = "PHMRC", data.train = …,
causes.train = …, phmrc.type = "adult")`, fitted on each outer fold's training records and
predicting that fold's test records. They therefore **train**: `Capabilities.trains = True`.

*Why.* The point of P1 and P2 is a conventional baseline — the standard tooling, faithfully
applied. On PHMRC data the standard tooling trains: openVA's supported path for PHMRC input
requires `data.train`, and for `model = "InterVA"` it calls `interVA_train` rather than the
built-in knowledge base. The untrained knowledge-base path exists for WHO-instrument data, which
PHMRC is not, and every PHMRC-native method (Tariff, InSilicoVA, NBC) trains on the gold standard
for the same reason.

*What was tried first, and why it was rejected.* pyCrossVA ships a PHMRC short-form to InterVA-5
mapping, which would have kept the arms untrained. Our converter reproduces it exactly — all
1,987,744 cells of the 5,647-record conversion match pyCrossVA's own output — but the mapping is
defective on PHMRC's published data: duration rules fire on `0`, which is how "no symptom" is
written, so "born before the eighth month" is yes for 98.7% of adult deaths and "stiff neck under
a week" for 97.3%; `i199a` reads the not-applicable code 9 as an answer, yes for 72.1%; and
`i098o` duplicates `i077o`, so every injury is called accidental. P1 through that path scores
13.5% top-1 agreement and 0.328 CSMF accuracy, putting Road Traffic on 31% of records at median
probability 0.999. Blanking `i098o` moves it to 15.7% and leaves the rest degenerate. Repairing
the mapping ourselves would have made the baseline our own work rather than standard tooling, and
a baseline nobody would defend is not worth beating. The measurements are in
`docs/who2016-conversion.md`.

*What it supersedes.*

- The 2026-09-16 design "one engine run per arm, over all in-scope records", whose reason was that
  InSilicoVA estimates cause fractions jointly, so per-fold runs give a record different vectors
  depending on its fold. That is true, and it is a property every trained arm already has; on
  PHMRC there is no untrained alternative. It still holds for WHO-instrument data.
- `openva-interva5-who-format` (cited as decision 4) **for PHMRC data only**: the built-in
  knowledge base is not used in PHMRC mode.

*What it costs.* 31 engine runs per arm — 5 outer fits, 25 inner fits for the out-of-fold matrix
that a meta-learner needs, and one holdout fit. Measured on this data, **P1 takes 1.6 minutes** for
all 31: `interVA_train` fits in a fraction of a second, and the per-run cost is the container and
the conversion, not the model. (An earlier estimate of two hours came from timing InterVA-5's
knowledge-base mode over the whole file, which is a different computation.) P2 samples: its largest fit, the holdout model at 10,000 draws, takes
1.7 minutes, so 31 fits would be under an hour at that chain length — but that chain does not
converge (see `insilicova-sampler`).

*What it scores.* P1 through this mode, on the 5,650-record PHMRC file: agreement **0.277** on the
pooled outer folds and 0.272 on the holdout, CSMF accuracy **0.653** and 0.638. Through the
rejected WHO 2016 route the same arm scored 0.135 and 0.328.

*What stays true.* The arms remain conventional (`is_conventional = True`): no configuration is
selected, nothing is tuned, and the engine never sees a test record's label. On WHO-instrument
data, including the partner's, P1 and P2 remain untrained.

### `insilicova-auto-length-on-phmrc` — on PHMRC, the sampler may extend its own chain

**2026-09-27.** P2 on PHMRC data runs with openVA's `auto.length`, which doubles the chain at most
twice, continuing from the last state, when the convergence check fails. On WHO-instrument data it
stays off, as `insilicova-convergence` set it.

*Why.* No fixed chain length converges on every fold. Measured on the holdout fit (4,519 training
records, 1,131 scored):

| Draws | Engine time | Converged? | Holdout agreement |
|---:|---:|---|---:|
| 10,000 | 99 s | no — Malaria failed | 0.326 |
| 20,000 | 195 s | yes | 0.332 |
| 50,000 | 482 s | no — Pneumonia failed | 0.329 |

Convergence is not monotone in chain length, and a different cause fails at each end, while the
arm's answers barely move. That is the Heidelberger–Welch test being noisy at this data size rather
than a chain that has not settled — the causes that fail sit near the 0.02 CSMF threshold, and
Malaria is 1.11% of every fold's training records. Since the check runs per fold, all 31 fits must
pass, and no length can be chosen with headroom. Letting openVA extend the chain is its own answer
to a chain that has not converged, and it is the default everywhere except our WHO-instrument path.

*What it does not do.* It does not weaken the check. `auto.length` only *tries*: if the chain still
fails after two doublings, InSilicoVA prints a message and returns, and our own `csmf.diag` still
decides whether the run is a result. Raising `--conv-csmf` so that fewer causes are tested was
considered and rejected: it would narrow the check after seeing it fail.

*What it costs in reproducibility.* A fold's chain length is no longer a single stated number. Each
fold therefore records `chain_extensions` and `nsim_effective`, in `r_session.json` and in the
arm's per-fold log, so what ran is recoverable from the stored run.

### `insilicova-phmrc-chain` — on PHMRC, P2 runs a 20,000-draw base chain, all 31 fits

**2026-09-27.** P2 on PHMRC data runs `--nsim 20000` (burn-in 10,000, thinning 20, seed 1,
convergence threshold 0.02) with `auto.length` on, so a fold may reach 80,000 draws. All 31 fits
are run — the 5 outer, the 25 inner that make the out-of-fold matrix, and the holdout — and every
one must pass the Heidelberger–Welch check for the run to be stored.

*Why 20,000.* At a 10,000 base the run was refused at its fifth fit, `outer-0/inner-3` (2,892
training records), where Renal Failure and Falls failed even after two doublings to 40,000. At a
20,000 base the same fold converges after one doubling — also 40,000 effective, but with a longer
burn-in and a different trajectory, which is further evidence that the check is noisy at this
training size rather than that the chain is short.

*Why all 31 fits, and not the outer folds and holdout only.* The 25 inner fits exist only to
produce P2's out-of-fold matrix, and only P7 — the secondary conventional-plus-narrative ensemble —
consumes it: P6.1 bars conventional arms by construction, and P6.2 consumes no other arm's output.
Skipping them would have given a converged P2 in about twenty minutes. Michael chose to pay for
the matrix now rather than rerun P2 when P7 is built.

*What it risks.* Any one of the 25 inner checks failing refuses the whole run, after 3 to 5 hours.
Every failure so far has been an inner-sized fit; every outer- and holdout-sized fit has converged
— four passes, which is consistent but not many.

*Not chosen.* Allowing unconverged folds (a run that is not a result); raising `--conv-csmf` so
fewer causes are tested (narrowing the check after seeing it fail); retrying a failed fold with
another seed (choosing the chain that happens to pass).

**Addendum, 2026-09-28: base chain 40,000, one draw in five kept.** The 20,000 base under the
corrected check (`insilicova-convergence`, addendum) was refused at fit 11, outer-1/inner-3:
Pneumonia's half-width was 11.7% of its mean at 80,000 draws — a precision failure, not a
stationarity one — and across the eleven fits the widest cause sat between 8.2% and 9.8% of its
mean in eight of them, against a 10% limit. Probes on that fold, same seed and so the same chain:

| Kept draws | Extensions | Ended at | Widest half-width |
|---|---|---|---|
| 1 in 20 (openVA's rule at this length) | 2 | 80,000 | Pneumonia 11.7%, refused |
| 1 in 5 | 1 | 40,000 | Road Traffic 9.4% |
| 1 in 1 | 1 | 40,000 | Road Traffic 9.3% |

Thinning is storage, not statistics: the sampler runs every iteration whatever `thin` is, and the
half-width, the CSMF summary and the per-record probabilities are all computed from the kept draws
(measured: the per-record probabilities of the same chain differ by up to 0.013 between 1-in-10 and
1-in-1), so keeping more of the same run can only reduce Monte Carlo noise. Below 1 in 5 the
chain's own autocorrelation sets the width and nothing more is gained. openVA thins by 20 at this
length only because its Java heap was 1 GB — in fact 512 MB, see docs/openva-engine.md — and the
heap is now set to 4 GB before openVA loads, outside the configuration hash.

Michael chose, over a 20,000 base with 1 in 5 (about 2 h, a refusal on some fold likely): **base
40,000, extended by `auto.length` to at most 160,000, 1 draw in 5 kept** (`--nsim 40000 --thin 5`;
burn-in 20,000), about 3–4 h. Half-widths shrink with the square root of the draws, so the hard
fold's 9.4% becomes about 6.6%, and the kept draws stay within the heap at every length. Everything
else is as above: seed 1, threshold 0.02, all 31 fits, every fit must pass.

**Addendum, 2026-09-28, later: Pneumonia is accepted as imprecise, by name.** The 40,000 base was
refused at its first fit: Pneumonia's half-width 11.2% of its mean after 160,000 draws, with every
other cause at 3.5% or less. This is not a chain-length problem. Pneumonia's CSMF chain does not
settle: two chains of the same fit with the same seed disagreed on its level by 1.4 percentage
points (1.5% against 2.9%), more than four times the half-width; across fits its estimate ranged
from under 2% to 4.6% against a true share of 7.5% in every fold. Nothing on our side is at fault
— checked after Michael asked: the converter finds its columns by name and codes blanks and
don't-knows as the raw file does; the frames match the raw file column for column; the seed
repeats bit for bit; and openVA's own published PHMRC example reproduces in our image (InSilicoVA
CSMF accuracy 0.732 against the paper's 0.74). In that example Pneumonia's chain mixes just as
slowly (lag-50 autocorrelation 0.55) and its CSMF is estimated at 0.8% against a true 3.5% — it
escapes the check there only by sitting below the 2% testing threshold — and the paper's own
settings fail the half-width test on 4 of 18 causes. InSilicoVA underestimates and cannot pin
Pneumonia on PHMRC adults; that is the model on this data.

Michael chose, over an absolute half-width criterion (would pass a cause whose chains disagree by
1.4 points) and Gelman–Rubin over chains (twice the cost for a refusal we can predict): **complete
the run with Pneumonia's precision failure allowed by name.** `--allow-imprecise Pneumonia`
accepts a fit only when the named cause's stationarity passes and its half-width alone fails; any
stationarity failure, any other cause's half-width failure, or a missing test result still refuses
the run. This is not `--allow-unconverged`: every cause the model can identify is checked and
passes. The allowance is part of the arm's configuration (and so of the stored run's hash), each
accepted fit lists the cause in `p2.json`, and the command says so at the end. **Reporting
obligation:** wherever P2's PHMRC results appear, Pneumonia's CSMF is reported as not identified
by the model on this data, and P2's per-record answers carry a Monte Carlo floor of about 2% of
top causes between chains (16 of 904 changed between the two chains above).

*COPD too (same day).* The run under the Pneumonia allowance was refused at fit 16 of 31
(outer-2/inner-2): COPD, mean CSMF 2.2%, half-width 13.5% of the mean after 160,000 draws,
stationarity passing; Pneumonia passed in that fit. Of the 16 fits, 14 converged outright at
40,000–80,000 draws with the widest cause at 9% or less, one needed the Pneumonia allowance, and
the causes over 8% of their mean were Pneumonia (4 fits), COPD (3), Other Non-communicable
Diseases (2) and Renal Failure (1). Same shape as Pneumonia — a respiratory cause near 2–3% whose
fraction wanders by ±0.3 points. Michael extended the allowance to COPD on the same terms
(`--allow-imprecise Pneumonia --allow-imprecise COPD`), and the run was relaunched with `--reuse`,
which reads the finished fits back and accepts the refused one from its record. The reporting
obligation covers both causes.

### `openva-interva5-who-format` — P1 runs InterVA-5 on WHO 2016 indicators

**2026-09-16.** Cited as decision 4. `codeVA` refuses WHO 2012 input to InterVA-5 with a hard
`stop()`, so P1 converts WHO 2012 answers to WHO 2016 indicators with pyCrossVA's
`2012WHO_to_InterVA5` mapping and runs InterVA-5's built-in knowledge base. Superseded for PHMRC
data by `phmrc-conventional-arms-train`.

### `insilicova-convergence` — a run that has not converged is not a result

**2026-09-16.** Cited as decision 4 in `src/va/pipelines/p2_insilicova.py` and
`docs/pipelines.md`. Each cause whose mean CSMF is above the threshold is checked with
`InSilicoVA::csmf.diag(test = "heidel")`. A run that fails is not stored unless
`--allow-unconverged` is given, and is then marked as not a result. A longer chain is a new
configuration, not a repair of the old one.

**Addendum, 2026-09-28: stationarity is decided after Holm across the causes tested in a fit.**
Michael's choice among three, after P2 on PHMRC was refused twice at fold outer-0/inner-3. What
changed: Heidelberger-Welch is two tests per cause — stationarity, a p-value, and half-width. The
half-width test is unchanged. The stationarity p-values that `csmf.diag` reports are Holm-corrected
across the causes tested in that fit, at 0.05; a cause fails stationarity only if its adjusted
p-value is below 0.05. A cause `csmf.diag` passes still passes (its p-value is at least 0.05 and
Holm never lowers one); a cause with no p-value fails. `heidel.diag` withholds the half-width for a
cause whose own stationarity test failed, so for a cause the correction keeps, the script judges
the half-width itself on the last window `heidel.diag` tried, with coda's own arithmetic (the first
launch under this rule was refused for exactly that gap: Pneumonia, raw p 0.006, adjusted 0.118,
half-width NA). The rule, the raw and adjusted p-values, the uncorrected verdict and whether the
half-width was judged this way are all in the run's record, so a reader can see what the
correction did.

*Why.* The uncorrected rule tests 16–22 causes per fit at 0.05 and fails the fit on any one; over
31 fits that is about 560 tests with no correction, so false failures are expected from converged
chains. The evidence: the same fold failed on a different cause each time (Renal Failure and Falls;
Other Cardiovascular Diseases) with a pass between; when the fit was rerun with the table recorded,
every half-width was within 5.5% of its mean against a limit of 10%, and the p-values ranged from
0.07 to 0.97 — the shape of stationary chains under an 18-way test. (Those three attempts were
also three different chains, because the seed did not reach R: `insilicova-seed`, addendum.)

*This is a change made after seeing failures*, and is recorded as such. It changes no stored result:
P2 has no stored run on PHMRC, and none on WHO-instrument data, where the same rule now applies.

*Not chosen.* A 40,000-draw base chain (would only move which seed-fixed folds fail); Gelman–Rubin
over two chains (the more rigorous diagnostic, at twice the compute and more code — still open if
the corrected rule proves inadequate); allowing unconverged folds, seed retries, or a higher
`--conv-csmf` (ruled out earlier).

### `insilicova-seed` — the seed is passed to `codeVA()`

**2026-09-16.** Cited as decision 3 in the P1/P2 handoff. InSilicoVA's sampler runs in Java, so
R's `set.seed()` does not reach it. The smoke test checks that the same seed repeats exactly and a
different seed does not.

**Addendum, 2026-09-28: the seed must also go to R — for both models.** The Java sampler is
seeded, but on PHMRC input both models' R code draws from R's own generator, and nothing seeded
that. Found when P2's failing fit, rerun with nothing changed, converged: the two runs differed on
every record and 42 of 723 top causes, and a controlled test (same fit twice, fixed 2,000-draw
chain, seed 1) differed on every record without `set.seed` and was identical with it. Then P1,
rerun to refresh its script hash, differed from its stored run on 818 of 904 records of one fold
(21 top causes), and the same InterVA fit twice differed on 897 of 904. The draw is in openVA's
`extract.prob`, which `interVA_train` calls: every conditional probability that is exactly 0 or 1
is replaced by a `runif` jitter before the quantile binning that builds InterVA's letter-grade
probbase, so the jitter can move cells across bins. `run_openva.R` now calls `set.seed(seed)`
before `codeVA()` for either model; InterVA-5's settings gain `seed` (default 1), inert on WHO
2016 input, where InterVA draws nothing. Consequences: every P1 and P2 run on PHMRC before this
date was one unrepeatable draw — the two stored P1 runs (666fe98a, d5995c33) are archived and
superseded by the seeded run; no P2 run was stored; the three attempts at fold outer-0/inner-3
(failed, passed, failed) were three different chains, not one chain judged three ways; and from
now on whether a fold passes the check is fixed by the seed, which makes the noise repeatable, not
smaller. The smoke test did not catch this because it runs the untrained path, where neither
R-side draw occurs.

### `engine-drop-fallback` — a record the engine cannot answer gets the run's cause fractions

**2026-09-16.** Cited as D1. A record the engine dropped, or returned all zeros for, is given the
run's own cause fractions after mapping, and the count is reported. On PHMRC mode the fractions
come from the fold's own run.

### `no-narrative-prior` — a record with nothing to read gets its fit's training cause frequencies

Cited as decision 3A. P4.1 gives a record with no narrative the training cause frequencies of its
own fit, and P3 does the same for a record that answered no question. Such a record takes no part
in fitting.

### `a6-selection-rule` — configuration is selected on development folds by agreement, constrained by CSMF

Cited as decision 1 and decision 3 in `docs/pipelines.md`: each A6 variant's configuration is
selected by individual-level agreement among configurations whose CSMF accuracy is within 5
percentage points of the comparator's, and both A6 variants stay in the H1 family. P6.1's pairing
is part of the configuration that rule chooses.

### `holdout-fraction` — the holdout is a fifth of the labelled records

**2026-09-14.** Cited as decision 27. Pre-registered, with one final pick and fit on it
(cited as decision 26).

### `engine-versions` — the image is pinned

**2026-09-16, revised 2026-09-27.** Originally: package, JDK and openVA versions are not pinned;
every run records what it loaded. Revised after review finding #7.5 — the base image is pinned by
digest and the R packages by a dated snapshot, and runs still record what they loaded. The JDK is
still not pinned to a version.

### `mit-licence-boundary` — GPL code never enters this repository

**2026-09-16.** Cited as decisions 6 and 7. Nilesh's scripts were resubmitted under MIT and
recreated here; openVA, InterVA5, InSilicoVA and pyCrossVA are GPL and are installed or downloaded
at run time, never copied in. Their mapping files are pinned by SHA-256 and cached outside the
repository.

### `two-platforms` — the harness runs on Windows and macOS

**2026-09-16.** Cited as decision 8. Nilesh is on Windows, Michael on macOS, so the engine adapter
is tested on both in CI with a stand-in for `docker`.

### `phmrc-age-field` — `g5_04a` is the PHMRC age

**2026-09-27.** The joined file's `age_years` comes from `g5_04a`, the structured age that IHME's
2020 release also publishes and that the join is corroborated on, not from `g1_07a`. The two differ
for about a fifth of records, mostly by 1 to 5 years, and `g1_07a` remains what openVA's own age
symptom reads. Under `g5_04a` the harness reads 5,650 of the 5,798 rows.

### `phmrc-label-space-verified` — the 34-cause list is read off the data

**2026-09-27.** `phmrc_adult_gs34` v0.2.0 replaces `Other Cancers`, which no adult record carries
at the 34-cause level, with `Other Injuries`, which 103 carry. The list is now verified against
IHME's published file and against the joined file.
