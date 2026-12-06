# Pipelines

Seven arms, four engines, one harness. The arms differ in what they consume and what they
are; they do not differ in what they emit (see HARNESS.md §1).

Engines:

1. **openVA runner** — R, containerised subprocess, emits full probability vectors → P1, P2
2. **Supervised tabular** → P3
3. **Narrative models** → P4, P5
4. **Combiners** → P6, P7

| Pipeline | Arm | Input | Description | Method |
|---|---|---|---|---|
| P1: InterVA | A1 | Structured | InterVA-5 via openVA, anchor-study settings; emits full probability vectors | InterVA-5 re-run through harness |
| P2: InSilicoVA | A2 | Structured | InSilicoVA-v1.4, same settings; full probability vectors | InSilicoVA re-run through harness |
| P3: Structured supervised | A3 | Structured | Penalised multinomial / RF / XGBoost / small NN on coded responses; choose best | Supervised learned baseline |
| P3.2: Structured with prompted LLM | A3 (secondary, never the H1 comparator) | Structured | P6.2.1 without the narrative: demographics and the coded questionnaire (V1 or V3, chosen per fit) in one prompt to Ministral, MedGemma and Gemma 4, no reasoning. Card: [cards/P3.2.md](cards/P3.2.md) | Prompted LLM on the questionnaire |
| P3.3: Structured with LoRA-tuned LLM | A3 (secondary, never the H1 comparator) | Structured | P6.3 without the narrative: Gemma 4, 16-bit LoRA, classification layer, V3, 30 fits, no out-of-fold set. Card: [cards/P3.3.md](cards/P3.3.md) | Fine-tuned questionnaire classifier |
| P4.1: Frozen embedding + classifier | A4 (primary) | Narrative | Frozen e5-large-v2 embeddings + a classifier chosen by random search among four families (see P4.1 below) | Embedding classifier |
| P4.2: LoRA-tuned LLM classifier | A4 (secondary, capped search) | Narrative | Gemma 4 26B-A4B with 16-bit LoRA through Unsloth, a classification layer over the cause list (see P4.2 and P6.3 below) | Fine-tuned narrative classifier |
| P5: Prompted LLM | A5 | Narrative | Locked prompt, pinned version, fixed decoding. Two backends behind one interface: hosted and local | Prompted LLM, locked and pinned |
| P6.1: Learned fusion | A6 (primary, Holm–Bonferroni family) | Both | Prediction-level (OOF probs → meta-learner) or feature-level (embedding + structured → one classifier) | Fusion model |
| P6.2: Data-level LLM fusion | A6 (primary, Holm–Bonferroni family) | Both | Structured responses verbalised + narrative in one prompt to the pinned LLM (LAVA style, Chen et al. 2025). Two arms: P6.2.1 on the harness's coded symptoms, P6.2.2 on the raw questionnaire | Fusion model (data-level) |
| P6.3: Fine-tuned data-level fusion | A6 (secondary, outside H1) | Both | P4.2's model and training on P6.2.1's V3 text: demographics, every coded question with its answer, and the narrative. No out-of-fold set | Fine-tuned fusion classifier (data-level) |
| P7: Conventional + narrative ensemble | A7 (secondary, on hold since 2026-10-04) | Both | Both P1 and P2 probability vectors + best narrative model → meta-learner | Ensemble with conventional algorithm |
| Ref. | — | — | Physician-assigned cause, eligible subset of the partner's data; inter-rater agreement = ceiling | Reference |

> Best-performing models are chosen on development folds — the training partitions reserved
> for tuning and selection — under nested cross-validation; held-out folds are used only for
> evaluation. Where a meta-learner combines predictions from trained models (P6.1, P7), the
> base-model predictions used to train it are out-of-fold — produced by models that did not
> train on those records. Whether P1/P2 need that treatment depends on the data: on
> WHO-instrument data they use the built-in knowledge base and never train on our labels, so
> their predictions are out-of-fold by construction; on PHMRC data they train per fold
> (`phmrc-conventional-arms-train` in [decisions.md](decisions.md)), and the runner fits them on
> the inner folds to build their out-of-fold matrix, exactly as it does for P4.1. The arm's
> `trains` declaration decides, not P7.

## Design rulings already taken

- **A6 vs A7 is defined on `is_conventional`.** A6 fuses learned components only; A7 is the
  ensemble that includes a conventional algorithm. If "best structured model" selection were
  allowed to hand P1 or P2 into P6.1, the primary arm would silently become the secondary
  one. `pipelines.reject_conventional()` enforces this in code, and there is a test for it.
- **A7 is secondary** because an ensemble can win on uncorrelated errors without the
  narrative carrying any information.
- **P7 uses both P1 and P2 vectors, not one.** The anchor study shows their errors point in
  opposite directions; a penalised meta-learner does the per-cause weighting and shrinks
  useless inputs toward zero. "Use both" contains "choose one" as a special case.
- **P4.2 is A4, not A5.** A5 is defined by no training. Fine-tuning is a labelled secondary
  analysis. It uses the shared fold file and holdout, like every arm (HARNESS.md §2–§3), which
  is also what lets it feed P6.1 and P7.
- **P6.2 is A6, not A7.** No conventional algorithm is involved; it is data-level fusion,
  and may be the strongest A6 variant.
- **Greedy pairing is not assumed.** Individually-best models are not necessarily the best
  fusion partners; try 2–3 pairings for P6.1 on dev folds (for example P3 + P4.2). The pairing
  is part of the configuration the A6 selection rule chooses (decision 3).
- **Cause-list asymmetry is real.** P1/P2 emit ~61 of InterVA-5's 64 WHO causes, mapped down
  via the anchor study's S1/S3 tables; learned arms predict the target list directly. The
  baselines carry a mapping loss the learned arms do not. Say so in the analysis plan rather
  than letting a reader discover it.

## Decisions taken — 2026-09-05

These five were open and blocking. They are now closed. Each records the choice, the
number, and the reason, because a pre-registered choice without its reasoning is just an
assertion. Nothing here may be revisited after the first confirmatory run.

### 1. Both A6 variants are primary; the H1 family is corrected for two tests

P6.1 and P6.2 both carry H1. The family is two comparisons:

* P6.1 versus the best of A1–A3
* P6.2 versus the best of A1–A3

**Holm–Bonferroni** (step-down Bonferroni) across the family, at a family-wise error rate of
**0.05, two-sided**. The p-values against the margin are one-sided, so the smaller is tested
at 0.0125 and the larger at 0.025 only if the first passes; equality is not a rejection. It
dominates single-step Bonferroni at no cost, so there is no case for the single-step version.

Description and decision are kept apart: both differences are always reported with **97.5%
confidence intervals** at a fixed level, while the superiority decision runs Holm–Bonferroni
on bootstrap p-values against the margin. That way no reported interval's level depends on
the other test's outcome. The p-value and the interval come from the same replicates, so they
almost always agree, but the decision is the p-value rule: the two can disagree when a
replicate count sits exactly on a bar. The other arm, once the first has won, is tested at
0.025, so it can be superior while its 97.5% interval includes 3 points.

**The comparator selection is pinned, not chosen later.** "Best of A1–A3" means the arm with
the highest individual-level agreement on the inner folds of each outer fold, chosen before
that fold's test records are scored. H1 is decided on the pooled outer-fold predictions
(HARNESS.md §2), so choosing on all development folds at once would choose on the deciding
records and bias the comparator upward. The pooled comparator is each fold's pick; reports
name them. The holdout is scored by one final pick, made the same way once more on all
non-holdout records, with their outer folds as the selection folds (HARNESS.md §2). If the
ranking changes on the holdout, we do not re-pick.
Selecting the comparator after seeing the result is the same error as selecting an A6
variant's configuration after seeing the result.

The cost of this choice is real and is stated here so it is not discovered later: testing
twice moves the first-step bar from one-sided 0.025 to 0.0125 — roughly, from a 95% to a 97.5%
interval. Holm–Bonferroni gives the second arm 0.025 back, but only when the first arm has
already won — which, at our power, is rare. A fixed-sequence test would have cost no power
at all, but it requires a defensible ordering of the two variants in advance, and we do not
have one strong enough to commit to.

### 2. The H1 margin is 3 percentage points of individual-level agreement

Chu 2025 is the only published comparison of multimodal VA fusion against a properly tuned
structured learner, on VA narratives, with matched folds: tuned LightGBM 0.665, best fusion
0.695. The gain is **3.0 points**.

Why this is the right prior and not merely the only one:

1. **It uses the correct baseline.** The widely quoted 0.646 vs 0.470 compares a narrative
   model against an untuned conventional algorithm. A3 exists so that we do not make that
   comparison. Against her A3-equivalent, fusion gained 3 points.
2. **It is generous to us.** Chu had 4,999 labelled narratives; we have at most 876. Her
   training-size curves plateau near 1,500 deaths, and at ~500 training samples her
   fine-tuned model sat near the InSilicoVA baseline. We are on the steep, data-starved part
   of that curve and should expect less than 3 points, not more.
3. **Her narratives were richer** — SANCOD, English, full prose, typo-corrected. Our
   narrative quality is still unknown.

Setting the margin at what a better-resourced study achieved protects against claiming a win
on noise.

#### We are underpowered for this margin, and say so

Treated as a paired comparison over records, detectable difference depends on the
discordance rate between the two arms. For models near 45% agreement, 25–45% discordance is
the plausible range.

| Labelled n | Records deciding H1 (after the 20% holdout) | Smallest difference distinguishable from **zero** at 80% power | Smallest difference at which the **superiority verdict** fires at 80% power |
|---|---|---|---|
| 876 | about 700 | 6.9 points | **9.9 points** |
| 640 | 512 | 8.1 points | **11.1 points** |

The last column is the one the decision rule uses, and it is the one that matters.
Superiority requires the difference to clear the *margin*, not zero, so the bar sits one
margin higher. Both columns are computed at Holm's first-step bar, one-sided 0.0125. H1 is
decided on pooled outer-fold predictions for the non-holdout records (HARNESS.md §2), so the
holdout's labels add no power. At n ≈ 700, when the other variant has no effect, the
superiority verdict fires about **1%** of the time at Chu's 3-point prior, 18% at 6 points and
67% at 9 points. When both variants carry the same effect, Holm's second step lifts these to
about 2%, 20% and 75% (simulated through the H1 decision path; HARNESS.md §6). Under a true
effect of zero, "ruled out" fires 19% of the time. So "inconclusive" is the expected outcome
whichever way the truth falls.

The response is not to inflate the margin to something we can detect — that would be a
number chosen for our convenience. The response is to pre-register a three-way outcome, so
the study is informative whichever way it lands:

| Result for (A6 − best of A1–A3), on pooled outer-fold predictions | Conclusion |
|---|---|
| Holm–Bonferroni rejects "difference ≤ 3 points": one-sided p below 0.0125 for the arm with the smaller p-value, below 0.025 for the other once the first is rejected | **Superiority.** H1 supported. |
| Otherwise, and the 97.5% upper bound is below 3 points | **Ruled out.** A relevant gain does not exist here — a real negative finding. |
| Otherwise | **Inconclusive.** Underpowered. Report the estimate and its 97.5% interval; do not call it a null. |

Every row is read on the no-cutoff run: top-1 agreement, as Chu measured the margin
(HARNESS.md §6), and so is the holdout confirmation. The 0.4-cutoff run is reported beside it
and is not tested.

The power calculation and its discordance assumption go into the pre-registration. Measure
the actual discordance rate early on PHMRC, on the no-cutoff run: it is the only unknown in
the table, it is cheap, and it turns these ranges into numbers.

### 3. Agreement selects each A6 variant's configuration, subject to a 5-point CSMF constraint

One metric selects; the other constrains. The rule:

> Each A6 variant's configuration is selected on development folds by individual-level
> agreement, among its configurations whose CSMF accuracy is no more than **5 percentage
> points** below the comparator's.

Selection runs separately inside P6.1 (its pairing and fusion method) and inside P6.2, so both
variants stay in the H1 family (decision 1). Chu 2025 shows why the rule must name its metric:
soft voting maximised accuracy (0.695) while stacking maximised CSMF and CCCSMF (0.950 /
0.863). "Pick the best configuration" has two different answers.

**Why 5 points.** A non-inferiority margin should be set by what the field already tolerates,
not by what we hope to achieve. On our own data, the anchor study reports CSMF accuracy of
88% for InterVA-5 and 83% for InSilicoVA — a 5-point gap between two methods openVA ships
side by side and that practitioners treat as interchangeable. That is the field's revealed
tolerance, measured on the anchor study's two populations.

We expect to clear it comfortably: Chu saw no CSMF loss from fusion at all (LightGBM 0.899,
fusion 0.902–0.950). That is the right shape for a constraint. It exists to catch a fusion
arm that wins on individuals by wrecking the population estimate, which is a real failure
mode and the reason H5 exists.

Application differs between selection and test:

* **Selection** (the inner folds of each outer fold, like the comparator) uses point estimates,
  to filter eligible configurations. A configuration exactly 5 points below is eligible. In a
  fold where none is eligible, the variant uses its configuration with the highest CSMF
  accuracy, and the report names the fold. The holdout model's configuration is selected the
  same way once more, on all non-holdout records (HARNESS.md §2).
* **H5** uses the interval, on the same pooled outer-fold predictions as H1: the lower bound of
  the two-sided 97.5% CI on the CSMF difference must sit strictly above −5 points. The CSMF
  accuracy in that difference is scored on 500 resampled Dirichlet compositions of the test
  records (Murray et al. 2011), not on their natural composition: the folds are stratified, so
  any calibrated model matches the natural composition without reading a record, and a
  difference measured on it could not fail (HARNESS.md §5; `h5-resampled-composition` in
  [decisions.md](decisions.md)). The natural figure is reported beside it, as description. The
  holdout reports the difference and its interval as a confirmation, without a second test. Each
  primary variant is tested on its own, with no multiplicity correction, because H5 is a
  constraint every variant must meet rather than a claim made across them.

CSMF accuracy is one number per population, so 5 outer folds give 5 numbers — too thin for
an interval. Compute it by bootstrapping records within the pooled outer-fold predictions,
resampling the same records for both arms so the comparison stays paired, and scoring every
resample on the same fixed compositions. Report **CCCSMF
alongside**: an uninformative arm's CSMF accuracy averages about 0.632 over random true CSMFs
(HARNESS.md §5), so 5 points near the top of the scale is a larger real difference than it
looks.

### 4. P1/P2 use the built-in knowledge base

`codeVA()` re-estimates P(symptom | cause) from training data when it is given any. That
produces a different model with the same name. We use the **built-in** knowledge base.

1. **It is the only version that answers our question.** We ask whether the narrative carries
   information beyond what conventional VA algorithms already extract. The conventional
   algorithm as used in the field uses its built-in table. A trained InterVA is deployed
   nowhere and is not what the data partner would run.
2. **Comparability with the anchor study.** Our reproduction tolerance is defined against
   40.5% and 38.2%, produced with the built-in KB, InterVA-5 and InSilicoVA-v1.4, the same
   SCI matrix and a 0.4 cutoff. A reproduction against a different configuration is not one.
3. **It costs no labels.** A trained KB consumes our scarcest resource. The built-in KB spends
   none — which is also what lets P1/P2 run over all 1,564 records including site B,
   where we have no physician codes. A trained KB would confine them to the labelled site A
   subset and make the cross-site CSMF comparison impossible.
4. **It keeps the leakage claim true.** `trains=False` is what lets P1/P2 skip out-of-fold
   treatment and feed P7 directly. Under a trained KB that declaration in
   `pipelines/base.py` would be false, and the guard would be enforcing an untruth. (The PHMRC
   arms declare `trains=True` for exactly this reason, and pay for it with 25 inner fits each —
   see the scope caveat below.)
5. **No baseline strength is lost.** The objection is that a trained InterVA is a stronger
   baseline. It is already answered: **A3 is that arm**, and a penalised multinomial or
   gradient-boosted model on the coded symptoms is better specified than InterVA's machinery
   bent into a supervised learner. We keep the honest as-deployed conventional arms *and* a
   strong learned structured baseline.

**Scope caveat — on PHMRC data the arms train (revised 2026-09-27).** This ruling covers the
WHO-instrument runs. `codeVA` gives no choice for PHMRC: `data.type="PHMRC"` forces the trained
path through `ConvertData.phmrc()` and, for InterVA, `interVA_train()`. When this section was
written that path was to be plumbing validation only. It is now the P1 and P2 result on PHMRC
data, because the untrained alternative — mapping PHMRC to WHO 2016 indicators — was measured
and found degenerate (`phmrc-conventional-arms-train` in [decisions.md](decisions.md);
[who2016-conversion.md](who2016-conversion.md)). On PHMRC the arms therefore declare
`trains=True`, are fitted per fold, and get out-of-fold treatment before they feed P7; reports
must say the PHMRC number is a trained conventional baseline, not the label-free one. Note that
`codeVA`'s `convert.type` does not reach the PHMRC converter — its parameter is `cutoff`, which the
adapter pins to `"default"` (see "On PHMRC data" below).

**Recorded secondary sensitivity analysis**, if compute allows: one trained-KB run, so that
"what if you had trained it?" has an answer rather than a shrug.

### 5. The P4.2 search is capped at 4 configurations and 55 fits (2 and 43 if the gate fires)

> **Revised 2026-10-04 and 2026-10-05** ([decisions.md](decisions.md) `finetune-gemma4-lora16`,
> `finetune-classification-head`, `p6-3-arm`, `p6-3-no-oof`). The cap, the search and the fit
> count below stand. What changed: the model is Gemma 4 26B-A4B, not Ministral 3 14B; training is
> 16-bit LoRA through Unsloth, not 4-bit NF4 QLoRA; the probabilities come from a classification
> layer; and training runs on a rented 4-H100 pod, not on the Mac, so the cost figures and the
> calendar arithmetic below (written for about 560 records per fit, on the Mac) are superseded
> by the estimates in "P4.2 and P6.3" further down until the smoke test measures them. P6.3 uses
> the same search with 30 fits: the 25 out-of-fold fits are not made.

| Item | Decision |
|---|---|
| Searched | LoRA rank `r ∈ {8, 16}` × learning rate `∈ {1e-4, 2e-4}` = 4 configurations |
| Inner selection | one inner split per outer fold — inner fold 0 of the pre-registered 5 — not all 5 inner folds |
| Out-of-fold predictions | the chosen configuration is refit on inner fold 0 and fit on inner folds 1–4 of each outer fold, all with the epoch count from the search, so P4.2 has a full out-of-fold matrix and can feed P6.1 and P7 (`require_oof()`, HARNESS.md §2). No out-of-fold fit stops early on the rows it predicts. Inner fold 0's rows still carry selection optimism, because the configuration and its epoch count were chosen on them (1 of 5 folds) |
| Holdout model | the same search once more, for the holdout (HARNESS.md §2): the 4 configurations on outer fold 0's split, with epochs by early stopping there, then the chosen one fit on all non-holdout records with that epoch count. It predicts only holdout records, which none of its fits saw |
| Fits | 5 outer × 4 configs = 20 on inner fold 0, plus 5 refits of the chosen configuration on inner fold 0, plus 5 × 4 = 20 on inner folds 1–4, plus 5 refits on the full training partition = 50 for cross-validation, plus 4 on outer fold 0 and 1 fit on all non-holdout records for the holdout model = **55** |
| Fixed, not searched | 4-bit NF4, double quantisation, adapters on all linear layers, bf16 compute, epochs by early stopping on inner fold 0 during the search, and that epoch count reused for every later fit of the chosen configuration (inner folds 0–4 and the full refits), so no out-of-fold fit stops early on the rows it predicts, max sequence length from the narrative length distribution, one seed |
| Estimated cost | ~27.5 GPU-h: ~25 for cross-validation, down from 52.5 for a full search over the 5 inner folds, which gives out-of-fold predictions for every configuration (5 × 4 × 5 + 5 = 105 fits), and ~2.5 for the holdout model |

Why this cap and not a larger one:

1. **P4.2 carries no hypothesis of its own.** Spending more than half of the full search's
   52.5 GPU-h on tuning precision for a secondary arm is a poor trade. The cost is stated, not
   hidden: when P6.1's pairing includes P4.2, P6.1's H1 result inherits this capped search, and
   P6.1's card says so (below).
2. **The arm is data-limited, not tuning-limited.** Chu's curves plateau near 1,500 deaths,
   and at ~500 training samples a fine-tuned model performs at roughly the InSilicoVA
   baseline. With about 560 records in each outer training partition (about 450 once the inner
   split is held out) we are on the steep part. Search does not rescue that.
3. **QLoRA is not very sensitive to rank in this range.** Which modules carry adapters
   matters more than whether `r` is 8, 16 or 32, so a 2×2 over rank and learning rate is the
   honest sweep rather than a token one.
4. **Calendar is the constraint, not dollars.** At the Mac's 8× multiplier, the full 52.5
   GPU-hours is about 17.5 days continuous; 25 is about 8.3, and 27.5 with the holdout model
   about 9.2. The project costs less than a laptop either way. What cannot be bought back is
   weeks in a 15-week term.

Two conditions attached:

* **Gate the cap on a real measurement.** The 0.5 GPU-h per fit figure is untested. Time one
  real fit on the actual data before committing. If it exceeds 1.0 GPU-h, drop to 2
  configurations: 40 fits in cross-validation, because the 25 out-of-fold fits and 5 full refits
  stay, and 3 for the holdout model, 43 in total — about 43 GPU-h, or about 14.3 days at 8×.
  This is the cheapest high-value measurement in the compute plan.
* **Checkpoint every fit.** It makes spot and preemptible instances usable (roughly −75% on
  the cloud GPU line) and means a long run that dies near its end is not lost.

**Required sentence in the P4.2 card's results section**, to stop the predictable misreading:

> The hyperparameter search for this arm was capped in advance at 4 configurations (2 if the
> timing gate fired) with a single selection split. A weak result for P4.2 reflects a capped search
> on a data-limited arm and is not evidence that fine-tuning does not work for this task.

**Required sentence in the P6.1 card's results section**, when P6.1's pairing includes P4.2 in
any outer fold:

> P6.1's base models include P4.2, whose hyperparameter search was capped in advance at 4
> configurations (2 if the timing gate fired) with a single selection split (docs/pipelines.md §5).
> P6.1's result carries that cap.

## P4.2 and P6.3: Gemma 4 fine-tuned on a training pod (built 2026-10-05)

`va run p4.2` and `va run p6.3` ([running.md](running.md)). Both arms are one class with two
inputs (`va/pipelines/p4_2_lora.py`); the pod side is one file the harness uploads
(`va/finetune_worker.py`), and the client, the cache and the job runner are `va/finetune.py`.

| Item | Decision |
|---|---|
| Model | `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, the prompted arms' checkpoint (`finetune-gemma4-lora16`) |
| Training | Unsloth's `FastModel` in bf16, LoRA on the language layers' attention and MLP modules (vision layers frozen), alpha equal to the rank, no dropout, Unsloth's gradient checkpointing. AdamW, no weight decay, constant rate after a warm-up of 3% of an epoch, gradient clipping at 0.1 (`finetune-lr-grid`), the classification layer at ten times the adapters' rate (`finetune-head-lr`), 16 sequences per step in micro-batches of at most 16,384 padded tokens, seed 0 |
| Probabilities | A linear layer over the cause list on the last token's hidden state, trained with the adapters; its bias starts at the training records' log cause frequencies. One forward pass, no text to parse, no failed answer (`finetune-classification-head`). transformers has no Gemma 4 classification class, so the layer is the worker's own |
| Inputs | P4.2: the narrative. P6.3: P6.2.1's user message under rule V3 — demographics, every coded question with its answer, the narrative (`p6-3-arm`). Longer texts keep their first 64 tokens and their end; the maximum is 1,024 tokens for P4.2 and 3,584 for P6.3, above the longest measured texts |
| Search | Four candidates (rank 8 or 16 × learning rate 5e-5 or 1e-4, `finetune-lr-grid`; §5 had 1e-4 and 2e-4) on the fit's first selection fold. Each stops early on the validation loss (patience 1, at most 5 epochs); the highest agreement on the validation records wins, a tie keeps the earlier candidate, and its best epoch count is reused by every later fit |
| Final fit | The chosen candidate on all the fit's records, trained as one job with the records to predict (the outer fold's test records, or the holdout): the pod keeps no model between jobs |
| Out-of-fold set | P4.2: the chosen candidate refit on every selection fold, inner fold 0 included, so no out-of-fold prediction comes from a fit that stopped early on its own rows. P6.3: none (`p6-3-no-oof`) |
| Nothing to read | P4.2: a record without a narrative gets its fit's training cause frequencies, as in P4.1. P6.3: none, every record has a questionnaire |
| Jobs | P4.2: per outer fold 4 + 5 + 1, the holdout model 4 + 1 = 55. P6.3: per outer fold 4 + 1, the holdout model 4 + 1 = 30. Independent jobs run together, one per GPU |
| Cache | Every result in `~/.cache/va/finetune`, keyed by the model, the revision, the trainer and its version, the text set, the training labels, the settings and the records predicted. `--cache-only` rebuilds a stored run with no pod |
| Labels | Leave the laptop only for the records a job trains on (and a search job's validation records, from the same training partition). The text set on the pod has none. PHMRC is public; private data waits on `partner-processing-environment` |
| Pod | Started and stopped by Michael (`training-pod`): `va finetune pod-settings` prints the console settings — 4 × H100 80 GB, `unsloth/unsloth:core` pinned by digest, a 120 GB container disk holding the Hugging Face cache (`HF_HOME=/root/hf`, `finetune-weights-local`), port 8001 only, a bearer token. The start command is a bootstrap that accepts the worker upload, because the repository is private |
| Timing gate | `va finetune smoke`: one P4.2 search fit in full, and 150 P6.3 steps projected to a whole fit. It reports the speed, the memory, texts cut, where the adapters went and the versions, against the proposed gates (`finetune-timing-gates`: 1 H100-hour per P4.2 fit, 6 per P6.3 fit) |
| Records | `finetune.json` beside the stored run: settings, what each search found, what each job cost, adapter checksums — no record. The viewer shows it under "Fine-tuned model" |

**Smoke tests, 2026-10-05** (one H100 80 GB, rank 8, rate 1e-4, clipping 1.0, before
`finetune-lr-grid` and `finetune-head-lr`): the trainer runs, the adapters reach the expert layers
(238 of 247 million trainable parameters), no text was cut.

| Arm | Training tokens/s | Tokens per record | Peak memory | 3-epoch fit, training only |
|---|---|---|---|---|
| P4.2 | about 2,000 | about 107 | 60.5 GB | 0.14 H100-hours |
| P6.3 | about 4,900 | about 1,900 | 64.3 GB | 1.0 H100-hour |

Each job also spent about 12 minutes before its first step — 2.5 importing Unsloth, 9.1 loading
the model from the volume disk — hence `finetune-weights-local`. Estimates from these figures, at
about $3.49 per H100-hour, before the loading fix: P4.2 about 11 H100-hours of training, P6.3 about
40, plus up to 12 minutes per job of loading (55 and 30 jobs).

## P4.1: frozen embedding + classifier (decided 2026-09-14)

| Item | Decision |
|---|---|
| Data | The data file, through `va/ingest.py`, like every arm. P4.1 reads the `narrative` column |
| Embedder | `intfloat/e5-large-v2` (MIT), revision `f169b11e22de13617baa190a028a32f3493550b6`, frozen: 1,024 numbers per narrative, `query: ` prefix, mean pooling, normalised. It runs on the CPU at 32-bit precision, so every run gives the same vectors (`va/embeddings.py`) |
| Embedding pass | Once, over every labelled narrative, holdout included, because the embedder never sees a label. The vectors are cached outside the repository, keyed by the embedder's settings and a hash of each text |
| Two processes | The embedding pass runs in its own process: `va embed narratives`, which `va run p4.1` starts when vectors are missing. XGBoost crashes with a segmentation fault when torch is loaded in the same process (macOS, pinned wheels), so the selector refuses XGBoost in a process where torch is loaded |
| Classifier families | Penalised multinomial regression, Random Forest, XGBoost and scikit-learn's `MLPClassifier`, with no class weighting (`va/classifiers.py`, shared with P3) |
| Search | Random search: 20 candidates per family, drawn once from search seed 0. The list is part of the config hash. Each fit's seed comes from the search seed, the candidate and the fold |
| Selection | Inside each outer fold, on its 5 inner folds; for the holdout model, on the 5 outer folds. The score is agreement with the physician cause, pooled over the scored records, on the top cause with no cutoff. A tie goes to the earlier family, then the lower candidate number. A candidate that fails on any fold is left out and logged |
| Out-of-fold predictions | The chosen candidate's predictions from selection, so nothing is refit. They carry selection optimism, because the candidate was chosen on them |
| No narrative | The fit's training cause frequencies. In the out-of-fold set, the frequencies of the selection fold that scored the record |
| Fits | 20 candidates × 4 families × 30 selection fits (25 on inner folds, 5 on outer folds for the holdout model) = 2,400, plus 6 refits of the chosen candidates |
| Timing gate | Measured 2026-09-14 on the format twin, on one inner split (293 narrated records, 1,024 numbers each, 34 causes), one CPU core per fit on this Mac. Penalised regression took 82–132 s per fit, XGBoost 26–35 s, Random Forest 1–7 s, the network 0.1 s or less. At 600 selection fits per family that is about 25 CPU-hours, three quarters of it regression; about 2.5 hours with `--jobs 10`. Real data with more labelled records will take longer |
| Run | `va run p4.1 --data … --label-space study34 --folds … --results …`. Each fit's pick is written to `selection.json` beside the stored run |

Search spaces. Ranges include both ends; "log" means drawn uniformly on a log scale.

| Family | Searched | Fixed |
|---|---|---|
| Penalised multinomial | `C` 0.001–100, log | ridge (`l2`), `lbfgs` solver, `max_iter` 5,000, inputs **not** scaled |
| Random Forest | `n_estimators` 200–1,000; `max_features` {sqrt, log2, 0.1, 0.3}; `min_samples_leaf` 1–10; `max_depth` {none, 10, 20} | Gini criterion |
| XGBoost | `n_estimators` 100–800; `learning_rate` 0.01–0.3, log; `max_depth` 2–8; `min_child_weight` 0.5–10, log; `subsample` 0.5–1; `colsample_bytree` 0.3–1; `reg_lambda` 0.01–10, log | `hist` tree method |
| `MLPClassifier` | `hidden_layer_sizes` {(64), (128), (256), (128, 64)}; `alpha` 0.00001–0.1, log; `learning_rate_init` 0.0001–0.01, log | `max_iter` 300, no early stopping, inputs scaled inside the fit |

**Why the regression is ridge, and unscaled (changed 2026-09-27).** It was elastic net through
`saga`, with the inputs scaled. Both parts were wrong for these features, and the first only became
visible on real data. Measured on 3,614 PHMRC records over 503 indicator columns and 34 causes, one
fit:

| Variant | Time | Agreement |
|---|---:|---:|
| elastic net, `saga`, scaled — as it was | 903 s | 0.396 |
| elastic net, `saga`, unscaled | 123 s | 0.445 |
| ridge, `lbfgs`, scaled | 0.7 s | 0.372 |
| **ridge, `lbfgs`, unscaled — as it is** | **1.3 s** | **0.437** |

Scaling is the larger fault: a 0/1 indicator divided by its standard deviation grows by about ten
when it is rare, so the penalty stops reaching exactly the columns it should hold back. It cost both
time and agreement. The solver is the smaller choice: `saga` is the only one scikit-learn offers for
elastic net, and at 500 fits per P3 run it means about 17 hours against 11 minutes. The 0.8-point gap
between elastic net and ridge on this probe sits inside the ~1-point resolution of the measure, and
was accepted for that reason. One candidate on one fold is not a benchmark; it sizes the choice.

The neural net keeps its scaler, measured the same way: 0.389 scaled against 0.375 unscaled, and
faster. Gradient descent wants scaled inputs; a penalty wants untouched ones.

**Why the network has no early stopping:** early stopping sets aside a validation split balanced
by cause. That split fails when a cause has one training record, and several causes have only 1–3
labels.

**A cause missing from a fit's records gets probability 0.** A fold's training records do not
always hold every cause, and the output contract needs a vector over all 34.

## The prompted arms run on three models (2026-10-01)

P5, P6.2.1 and P6.2.2 are each three pipelines in the store and the viewer, one per pinned model
(`p5-three-models` in [decisions.md](decisions.md)): `-ministral3-14b` (the baseline),
`-medgemma-27b` (the knowledge arm, medical text tuning, public data only) and
`-gemma4-26b-a4b` (the reasoning arm, thinking mode off). Everything below about P5 and P6.2
holds for every model; what changes between the three is the weights, the serving image and,
for Gemma 4, one request field. `va run p5 --llm medgemma-27b`, and so on.

## P5: the prompted model on the narrative (built 2026-09-30)

`va run p5` ([running.md](running.md) has the commands and the pod). Nothing is trained: a pinned
open-weight model reads the narrative under a locked prompt with fixed decoding and names causes
with probabilities. What is pinned, and hashed into the run's configuration:

| Item | Decision |
|---|---|
| Model | `mistralai/Ministral-3-14B-Instruct-2512-BF16`, Mistral's Hugging Face-format copy of Ministral 3 14B Instruct (Apache 2.0), at revision `3cea74c1ebaf5ce5f5a2553de470e2ceab825142`; served in BF16 by vLLM 0.29.0 (`vllm/vllm-openai:v0.29.0`) on one A100 80 GB (`p5-model-pinned` in [decisions.md](decisions.md)) |
| Inputs | the narrative only. Age, sex and the questions are P6.2's, not P5's |
| Prompt | `prompts/p5_v1.txt`: a physician reviewing a verbal autopsy; the 34 causes by name; the five redaction tokens named as redactions; step-by-step reasoning "in about as many words as the narrative, at least 60" — the timeline, underlying cause against complications and immediate mechanism, comorbidities and injuries; then up to five causes with probabilities summing to 1, and a one-sentence rationale. Its structure follows Chen et al. (2025, LAVA, on PHMRC), with two differences: narrative only (Wen et al. 2025), and numeric probabilities rather than high/medium/low, because the harness needs a vector (`p5-prompt-v1`) |
| Answer | JSON enforced by the server at decoding time (vLLM structured output) with the label space's causes as an enum, so an answer outside the list cannot occur; the harness's vector is the listed probabilities, normalised, zero elsewhere |
| Decoding | temperature 0, seed 0, 1,000 tokens; an answer cut off at the budget is asked again once at 2,000; a second cut-off gets a uniform vector and is counted |
| No narrative | a uniform vector, counted (P5 has no labels to take frequencies from) |
| Cache | every answer, outside the repository (`~/.cache/va/llm`), keyed by model, revision, prompt hash, schema hash, decoding and record id: a record is asked once per configuration, a pre-empted pass resumes, the out-of-fold sets and the holdout cost nothing more |
| Repeatability | `va llm repeat`: the first 200 sorted development records of outer fold 0 asked three more times at the same settings (each pass its own cache key); the record says how many top causes and how much probability mass moved. Published work reports non-determinism at fixed settings; the check measures ours |
| Prompt development | on development records only: `va score --stage oof` scores each outer fold's out-of-fold set. The outer folds and the holdout are read once the prompt is frozen and its hash recorded in the register. **Prompt v1 is frozen** (2026-09-30, `p5-v1-frozen`): config hash `ce5e3bf14126cedc`; any change to the prompt or the decoding is a new, separately reported variant |

What the run records (`p5.json` beside the stored run, shown in the viewer): the configuration
and the prompt text, the server's fingerprint, and per fit how many records were asked, answered
from the cache, retried, failed or had no narrative, with tokens and seconds. The narratives,
the answers and the model's reasoning are record-level data and live in the cache and the
store; for public PHMRC data, and only there, the viewer also shows them as a per-record table
(`va site build --records`; decision `viewer-phmrc-records`).

**The first run** (2026-09-30, prompt v1, 87 minutes at 16 requests in flight): of 5,650
records, 93.0% got a complete answer, 5.5% were cut off at the 2,000-token retry — in 308 of
312 cases the model repeating itself until the budget ended, a known failure of greedy decoding
in small models, more often on long narratives — and 1.5% were abstentions: the model set every
probability to 0 on narratives it judged to carry no medical content. Both kinds got the uniform
vector, as the answer rule says. The model's reasoning ran to a median of 220 words, three to
four times the narrative, although the prompt asked for about the narrative's length.

The reference point on this data: Chen et al. (2025, LAVA, arXiv:2509.09602) report GPT-5 at 48.6% top-1 on PHMRC adults
with demographics, the symptom responses and the narrative; our P3 sits at 0.487 from the
questions alone. P5 reads the narrative alone with a 14B model, and its number is expected below
that — the arm exists to measure what the narrative carries on its own, and to feed the fusion
arms.

## P6.2.1: data-level fusion on the coded questionnaire (built 2026-10-01)

`va run p6.2.1` ([running.md](running.md)). P5 with the questionnaire in the prompt: the user
message is the demographics line (age, sex, site), the harness's 166 coded symptoms written as
text under a verbalisation rule, and the narrative, in that order; the system prompt is P5's with
one paragraph added (`prompts/p6_2_v1.txt`, `p6-2-prompt-v1`). The model, decoding, schema,
cache and fallbacks are P5's. P6.2.2, the same arm on the raw PHMRC questionnaire, follows.

| Item | Decision |
|---|---|
| Inputs | age, sex, site; the 166 openVA-binarised symptoms (P3's columns, prior-diagnosis questions included); the narrative |
| Verbalisation | two pinned rules (`va/verbalize.py`, `p6-2-verbalisation-v1`): **V1** lists the questions answered *yes* by section; **V3** lists every question with its answer. The 58 openVA-derived symptoms have their own statements ("the fever lasted more than 8.8 days"); sex and age columns are dropped (the demographics line has them) |
| Selection | the A6 rule inside each fit: the rule with the highest agreement on the selection folds among rules whose resampled CSMF accuracy is within 5 points of the comparator's (the best of P1–P3 on the same development records, from their stored out-of-fold sets; `va/select_a6.py`). No rule passes → the rule with the highest CSMF accuracy, and the log says so |
| Out-of-fold set | each selection fold predicted by the rule chosen on the other selection folds; the outer prediction by the rule chosen on all of the fit's development records |
| Cost | every record is asked once per rule and cached, so selection is bookkeeping after the two passes |
| No narrative | asked anyway; the narrative line says none was recorded |
| Record | `prompted.json` beside the run: configuration, prompt text, a sample user message per rule filled from a **fabricated** record (`SAMPLE_RECORD`, no real death behind it), the comparator constraints, per-fit counts and the rule chosen; `selection.json` with each fit's agreement and CSMF per rule and its pick |

**The first run** (2026-10-01, prompt v1, rules V1 and V3, 124 minutes at 48 requests in flight;
config hash `5fefd86b98c02217`): **V1 was chosen in every fit and on every selection fold** —
on the development records V1 scored 0.378–0.391 agreement against V3's 0.367–0.377, and both
passed the CSMF constraint with room (0.665–0.678 against P3's 0.647–0.651). V1 also failed
less: 6.2% of records cut off at the 2,000-token budget against V3's 7.9%, and no abstentions
under either rule (the questionnaire always gives the model something). Development-fold
agreement 0.385, 3 points above P5's 0.354 on the same records, with the best resampled CSMF
accuracy of any arm so far (0.676); still well below P3's 0.483, the comparator the
pre-registered H1 test reads. Development numbers only; the rules and the prompt are not frozen.

### P6.2.2: the same arm on the raw questionnaire (built 2026-10-01)

`va run p6.2.2` with `--raw-answers` and `--raw-codebook` ([running.md](running.md)). The
structured input is the raw PHMRC questionnaire from a side table the data pack exports
(`p6-2-2-raw-questionnaire`): 162 columns as the family answered them — durations in days,
categories, counts and the short "other, specify" texts — rather than the 166 binarised
symptoms. Rules **R1** (the informative answers: every *yes*, every amount above zero with its
unit, every choice, every text) and **R3** (every question with its answer as given); the A6
rule chooses between them exactly as for P6.2.1. Everything else — prompt, model, decoding,
cache, fallbacks, the run record and the selection log — is P6.2.1's. A win of P6.2.2 over
P6.2.1 measures what the raw values add over the binarised symptoms; neither arm's comparison
with P3 changes.

**The first run** (2026-10-01, prompt v1, rules R1 and R3, 138 minutes at 48 requests in flight;
config hash `08b68dfd9a613157`): **R3 was chosen in every fit** — narrowly on agreement
(0.368–0.378 against R1's 0.362–0.370) and clearly on CSMF accuracy (0.666–0.668 against
R1's 0.638–0.646; the constraint was 0.598–0.601), with R1 picked on two of the thirty selection
folds. R3 also failed most of any rule so far: 9.1% of records cut off at the 2,000-token budget
(R1: 4.5%, the fewest). Development-fold agreement **0.373**: above P5's 0.354, below P6.2.1's
0.385 — the raw values did not add to what the binarised symptoms gave the model — and well
below P3's 0.483. Development numbers only; nothing is frozen.

**Where the reasoning went.** Under both P6.2 arms the model left the `reasoning` field empty
in 39–59% of its answers (P5: 1%) and wrote a long `rationale` instead (median ~165 words
against ~45 when the reasoning is present); those answers were *more* often right (top-1 0.41–0.43
against 0.34–0.39), so it is a change of where the thinking is written, not a loss of it. The
schema requires the key, not its length. A prompt v2 would either require a minimum length for
`reasoning` in the schema or merge the two fields; the records table shows the rationale, so the
thinking is on view either way.

Why `trains=True`: the arm fits nothing, but it chooses between two configurations on labelled
development records, and a choice made on labels is a fit — the runner must hand it labels and
selection folds and build its out-of-fold set as it does for P3 and P4.1. It stays A6, not A5:
A5 is defined by no learning of any kind.

## P3: the supervised baseline on the coded responses (built 2026-09-17)

`va run p3` ([running.md](running.md) has the command). P3 is P4.1 with different features: the same four families, the same 20 candidates
per family and the same seed, selected inside each fold by the shared selector. The two arms
therefore differ in what they read and in nothing else, which is what makes the comparison
between structured and narrative worth making.

**What it reads** (`va/features.py`): every question as three indicator columns — `yes`, `no`,
and asked-but-unknown (`dk` or `ref`) — with an empty answer as all three zero, plus sex and the
study's three age bands. Site and year are excluded: they are not clinical, and an arm should
not learn which site a death came from.

Three reasons for that encoding: no imputation is needed, so all four families read one matrix;
an empty answer usually means "not asked because an earlier answer ruled it out", which is
different from "asked, unknown"; and a question's columns can then be permuted as a block.

**Per-fit decisions stay per fit.** Columns that do not vary are dropped for that fit alone. A
decision taken over the whole dataset would have looked at the holdout.

**A record that answered nothing** gets its fit's training cause frequencies, exactly as P4.1
treats a record with no narrative (decision 3A). It takes no part in fitting.

**Out-of-fold predictions come from selection itself**, so P6.1 gets the matrix it needs with no
extra pass over the data.

## What a fit leaned on (built 2026-09-17)

Every run now reports two things per outer fold, measured on the records that fold was scored
against, and written to `importance.json` beside the stored run:

* **Grouped permutation importance.** One question's columns are shuffled together, and the drop
  in agreement is the question's importance. It is the only measure the four families share:
  coefficients, impurity importance and gain are three different quantities, and the chosen
  family changes from fold to fold. The top 20 questions are reported with their spread over
  five repeats — with ~700 records over 34 causes, a question that leads one fold and disappears
  in another is noise, and the spread is what shows it.

  Two limits to read it with. **Resolution:** top-1 agreement over ~100 test records moves in
  steps of about one point, so a gap of a point or two between two questions is below what the
  measure can see; the ranking is usable, the exact differences are not. **The permutation breaks
  the questionnaire's skip logic:** shuffling one question's block moves answers onto records
  whose earlier answers would have skipped that question, and it can turn a record that answered
  nothing into one that answered something, or the reverse. That is standard for permutation
  importance, and it is the same caveat as correlated questions: the number says how much the fit
  leaned on that block, not what a real questionnaire without it would have produced.
* **McFadden's pseudo-R².** "Explained variance" has no exact form for a categorical outcome.
  This is the standard analogue: how much of the log-likelihood the fit explains against a null
  model that predicts the training cause frequencies. 0 means no better than that prior, and a
  negative value means worse. It needs only probabilities, so every arm reports it, P1 and P2
  included.

  **Both the fit and the null are smoothed the same way**, by mixing 1e-3 of a uniform
  distribution into every probability vector. Without it the figure is decided by hard zeros
  rather than by fit: a conventional arm that gives a record's true cause exactly 0 contributes
  −27.6 to the log-likelihood on its own, and on the format twin the same P1 folds scored 0.05 to
  0.29 under a 1e-12 floor against 0.64 to 0.75 under this smoothing. The null needs it in reverse,
  for a test record whose cause never appears in its training fold. `importance.json` records the
  smoothing used, how many records had no probability for their cause, and how many had a cause
  missing from the training fold, so a reader can see what the smoothing carried.

**Coefficients** are reported as well when the chosen family is penalised regression: the five
largest per cause, signed.

These are associations inside one model, not causes, and not clinical validation. On the format
twin they are circular, because the answers were drawn from InterVA-4's table given the cause.

## P1 and P2 over the engine (built 2026-09-16, PHMRC mode added 2026-09-27)

`va run p1` and `va run p2` — the exact commands, with paths and times, are in
[running.md](running.md). They have **two modes, and the data decides which**:

| | WHO-instrument data (the partner's) | PHMRC data |
|---|---|---|
| What the engine reads | WHO 2016 indicators, converted from WHO 2012 answers | the PHMRC questionnaire itself |
| Trains? | **No.** InterVA-5's built-in knowledge base | **Yes.** `codeVA(data.type="PHMRC")` requires training records and fits `interVA_train` |
| Engine runs | one, over every record, sliced into the folds | one **per fit**: 5 outer, 25 inner for the out-of-fold matrix, 1 holdout — 1.6 minutes for P1, because `interVA_train` is fast and the cost is the container and the conversion |
| Cause map | `who2016_to_study34.yaml` | none: the engine answers in the label space's own causes |
| Flag | (the default) | `--phmrc-questionnaire <file>` |

Both modes are conventional: nothing is tuned, no configuration is selected, and the engine never
sees a label for a record it is about to answer for. Why PHMRC mode trains, and why that is still
the standard tooling faithfully applied, is recorded in [decisions.md](decisions.md) under
`phmrc-conventional-arms-train`.

### On WHO-instrument data

The engine runs once over every record; the arm maps, slices and
stores. Both share `cause_maps/who2016_to_study34.yaml`, transcribed from the anchor
study's S1 table (harmonisation of physician, InterVA-5 and InSilicoVA causes) and S3 table
(ICD-10 to the WHO and broad lists): the engines emit the same 61 causes, and S1's two algorithm
columns never disagree.

P2 adds the sampler: a seeded chain, and a convergence check that must pass before a run is
stored (decision 4). P1 draws nothing, so it reports no convergence.

Three points the reader of a P1 number must know:

- **The map is checked, not re-derived.** Michael checked it against S1 and S3 on 2026-09-16;
  the file carries `verified: true`, and each run logs the map's hash. It is documented in
  [cause-maps.md](cause-maps.md).
- **Six entries are inference, not transcription.** S1 gives no InterVA name for Measles,
  Tetanus, Pertussis, Dengue fever, Ectopic pregnancy and Anaemia of pregnancy — most likely
  none occurred in their data. Each is filled from the category S3 gives it.
- **S1 puts Stroke and chronic obstructive pulmonary disease under "Cardiac disease."** That is
  the anchor study's own harmonisation, carried over as it stands so that our numbers can be
  compared with theirs.

InterVA-5's neonatal and stillbirth causes are outside the study population (adults 15+): their
probability is dropped and the row renormalised, with the mass reported, together with the number
of records whose most probable engine cause was one of them — the map calls such a record an error
to report. A record with no row of its own gets the run's cause fractions (decision D1).

Two consequences of running the engine once, over the whole file, rather than per fold:

- **The D1 fallback is computed over every record, the holdout included.** No labels are involved,
  so no label reaches a training fold; but the fallback vector given to a training-fold record
  without a row of its own is shaped partly by answers from the holdout. It is a cause-fraction
  average, the same for every record that needs it, and P1 and P2 do not train, so the harness
  accepts it rather than running the engine once per fold.
- **The indicator file must cover the data file.** A file from another data file or an older
  conversion leaves records to the fallback, so `va run p1` and `va run p2` compare its ids with
  the labelled ids and refuse before the engine starts, unless `--allow-missing-records` is
  passed.

### On PHMRC data

`--phmrc-questionnaire` points at the questionnaire file — IHME's own adult CSV, not the joined
file the other arms read, because openVA's converter looks for PHMRC's column names. What the arm
does with it:

- **It reads the questionnaire with the labels removed.** The twelve gold-standard columns and the
  679 `word_*` narrative stems are dropped as the file is read, so no frame the engine sees can
  carry a cause or the narrative it came from. 254 answer columns remain.
- **Each fit writes two frames and runs the engine once.** openVA converts the training and test
  records together, so the fit holds its records until it is asked to predict. Both frames carry a
  `Cause` column, because `phmrc_adult_convert` stops unless their column names match exactly; the
  records being scored carry `(withheld)` there, never their cause. The adapter refuses a run whose
  two frames share a record.
- **The thresholds are PHMRC's published ones.** `cutoff = "default"`. openVA's other option,
  `adapt`, picks thresholds from the causes of every record it is given — the test records
  included — so it cannot be used inside a fold and the adapter refuses it. Note that `codeVA`'s
  own `convert.type` argument does not reach the PHMRC converter: that function's parameter is
  `cutoff`, so `convert.type` falls into `...` there. It is not dead, though (corrected 2026-09-28):
  `codeVA` also hands it to `insilico.train` and `interVA_train` as `type`, the letter-grade
  conversion of the learned probbase. The adapter passes `cutoff` by name and pins `convert.type`
  to `"quantile"`, openVA's default and the choice in its published PHMRC example.
- **A record the engine returns nothing for** gets its fit's training cause frequencies, as every
  trained arm here does, rather than the whole run's fractions.
- **P2's convergence is checked per fold**, and a fold that fails fails the run unless
  `--allow-unconverged`. Since no fixed chain length passes every fold, the sampler runs with
  openVA's `auto.length`: it doubles the chain at most twice, from the last state, and each fold's
  effective length is logged. The check's stationarity p-values are Holm-corrected across the
  causes tested in the fit (`insilicova-convergence`, addendum of 2026-09-28), because the
  uncorrected rule — every cause at 0.05, any one fails the fit — refused converged chains.

`p1.json` beside the stored run records every fit: its fold, how many records trained it, how many
it scored, how many of those it could not answer, and its seconds.

**What the reader of a PHMRC P1 number must know.** It is a trained model, so it is not the
label-free baseline the WHO-instrument mode gives. It is still conventional, and it is the
comparison the literature makes on PHMRC data, where the gold standard exists to be trained
against. The untrained alternative — pyCrossVA's PHMRC-to-WHO-2016 mapping — was measured and
rejected: see [who2016-conversion.md](who2016-conversion.md).

**Still open:** the settings. The paper states no HIV or malaria level, no InSilicoVA chain
length, burn-in, thinning or seed, and does not say whether the algorithms ran per site or over
both together. Until the data partner answers, runs use openVA's defaults and record them, and our numbers
are not comparable with the study's. On WHO-instrument data one setting is deliberately *not*
openVA's default: `auto.length = FALSE`. openVA extends a chain that has not converged; there we
refuse the run instead, because a lengthened chain is a different configuration and the anchor
study does not say whether it ran one. **PHMRC mode turns it back on**, because no fixed chain
length converges on all 31 folds there and extending is openVA's own answer to that; each fold
records the chain it ran (docs/openva-engine.md, docs/decisions.md
`insilicova-auto-length-on-phmrc`).

## Risks to carry into the cards

- InterVA-5's knowledge base was partly trained on half of PHMRC, so PHMRC is not a clean
  out-of-sample test for P1.
- Three-generation instrument gap: our data is WHO 2012, InterVA-5 targets WHO 2016,
  deployment would use WHO 2022.
- **`codeVA` refuses WHO 2012 input to InterVA-5 outright** (`data.type="WHO2012"` with
  `version="5"` is a hard `stop()`). Since decision 4 puts P1 on the built-in-KB WHO-format
  path, P1 and P2 read WHO 2016 indicators converted from the WHO 2012 answers with pyCrossVA's
  `2012WHO_to_InterVA5` mapping: `va convert who2016` (docs/who2016-conversion.md). 107 of the
  353 indicators have no WHO 2012 source and are always missing. The anchor study ran
  InterVA-5 on this data, so it had a conversion; confirm with the data partner that it is this one.
- On PHMRC input both conventional arms draw random numbers in R: InSilicoVA's R code before
  its Java sampler starts (which takes its own `seed`), and InterVA inside `interVA_train`, where
  openVA jitters exact 0/1 conditional probabilities before binning them. Nothing in openVA seeds
  R, so the engine calls `set.seed(seed)` for either model — without it the same fit gave
  different answers on PHMRC data (found 2026-09-28; docs/openva-engine.md). The engine fails a
  run whose chain has not converged — an unconverged run writes the same shape of output as a
  converged one.
- Java/rJava is the most common openVA install failure; the JDK architecture must match the
  R build. The engine image installs R, the JDK and rJava together. Package and JDK versions
  are not pinned (accepted, 2026-09-16); every run records them in `engine.json`.
- The Tariff package is not IHME-affiliated and does not fully replicate SmartVA-Analyze.
  Name the implementation wherever it is reported.

## Free acceptance tests (before real data)

- **openVA toolkit paper's PHMRC example** (Li, Thomas, Choi, McCormick & Clark 2023, *The R Journal*,
  <https://journal.r-project.org/articles/RJ-2023-020/>) — adult, Andhra Pradesh held out (1,554 test /
  6,287 train), `gs_text34`: CSMF accuracy InterVA 0.53, InSilicoVA 0.74, NBC 0.77,
  Tariff 0.68. **Reproduced 2026-09-28** in the engine image on our copy of the file, with the
  paper's calls (`convert.type = "quantile"`, InSilicoVA `Nsim = 10000`, no extension; `set.seed(1)`):
  InSilicoVA CSMF accuracy **0.732** (mean of the probability vectors), top-1 agreement 0.330;
  InterVA CSMF accuracy 0.61, top-1 0.27. Two things the paper does not say: its InSilicoVA settings
  fail the Heidelberger–Welch half-width test on 4 of 18 causes (Falls at 13.6% of its mean), and
  Pneumonia's chain mixes very slowly there too (lag-50 autocorrelation 0.55 at our settings) with
  its CSMF estimated at 0.8% against a true 3.5% — below the 2% testing threshold, so untested. In
  our stratified folds Pneumonia is 7.5% of the truth, estimated at 2–4.6%, so it is tested and its
  half-width fails (docs/decisions.md, `insilicova-phmrc-chain`). The reproduction script is
  outside the repository (`~/va-tmp/phmrc-check/paper2.R`), because it reads the raw file.
- **`RandomVA5`**, the synthetic WHO-2016 dataset shipped with openVA — exercises P1/P2 plus
  the contract and metric layers before any real data.
- **Null pipelines** (M0, done) — the arms that must lose. Mean CCCSMF ≈ 0 over many simulated
  true CSMFs.

## Candidate arms not yet in the table

- `physician_debias()` / `phy.debias` — lets InSilicoVA incorporate physician coding directly,
  de-biased across coders. We have physician labels on site A only.
- `subpop` — separate CSMFs per sub-population under a shared probability matrix; the right
  way to handle site A vs site B.
- **NBC** (`nbc4va`) — a nearly-free fifth baseline that beat everything at 0.77 in the
  openVA paper's own example.
- **Bag-of-words baseline** (Jeblee et al. 2019 style, word counts + ANOVA feature
  selection). If frozen embeddings cannot beat word counts, that is itself a finding.
