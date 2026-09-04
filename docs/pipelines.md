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
| P4.1: Frozen embedding + classifier | A4 (primary) | Narrative | Embeddings unchanged during training + classifier head | Embedding classifier |
| P4.2: LoRA-tuned LLM classifier | A4 (secondary, own holdout) | Narrative | QLoRA fine-tune of the pinned local model; output constrained to the cause list | Fine-tuned narrative classifier |
| P5: Prompted LLM | A5 | Narrative | Locked prompt, pinned version, fixed decoding. Two backends behind one interface: hosted and local | Prompted LLM, locked and pinned |
| P6.1: Learned fusion | A6 | Both | Prediction-level (OOF probs → meta-learner) or feature-level (embedding + structured → one classifier) | Fusion model |
| P6.2: Data-level LLM fusion | A6 | Both | Structured responses verbalised + narrative in one prompt to the pinned LLM (LA-VA / Chu style) | Fusion model (data-level) |
| P7: Conventional + narrative ensemble | A7 (secondary) | Both | Both P1 and P2 probability vectors + best narrative model → meta-learner | Ensemble with conventional algorithm |
| Ref. | — | — | Physician-assigned cause, eligible Rakai subset; inter-rater agreement = ceiling | Reference |

> Best-performing models are chosen on development folds — the training partitions reserved
> for tuning and selection — under nested cross-validation; held-out folds are used only for
> evaluation. Where a meta-learner combines predictions from trained models (P6.1, P7), the
> base-model predictions used to train it are out-of-fold — produced by models that did not
> train on those records. P1/P2 need no such treatment, as they do not train on our labels.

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
  analysis with its own holdout.
- **P6.2 is A6, not A7.** No conventional algorithm is involved; it is data-level fusion,
  and may be the strongest A6 variant.
- **Greedy pairing is not assumed.** Individually-best models are not necessarily the best
  fusion partners; try 2–3 pairings on dev folds.
- **Cause-list asymmetry is real.** P1/P2 emit ~60/64 WHO causes mapped down via the anchor
  study's S1/S3 tables; learned arms predict the target list directly. The baselines carry a
  mapping loss the learned arms do not. Say so in the analysis plan rather than letting a
  reader discover it.

## Open decisions — must be closed before any confirmatory run

These are in the repository so they cannot quietly disappear.

1. **Which A6 variant is the pre-registered primary: P6.1 or P6.2?** Both are currently
   marked primary. Only one can carry H1.
2. **What is the H1 margin?** Best available prior is Chu 2025: 0.665 → 0.695, i.e. ~3
   points, not the ~18 the headline framing suggests.
3. **What metric selects the A6 winner — individual-level agreement or CSMF?** Chu shows
   different winners: soft voting maxed accuracy, stacking maxed CSMF/CCCSMF. Since H5 is a
   CSMF constraint, the selection rule has to name its metric.
4. **P1/P2: built-in knowledge base or re-estimated from training data?** openVA's `codeVA`
   re-estimates conditional probabilities when handed training data — "InterVA-5 as deployed"
   is not "InterVA trained on our labels". The anchor study used the built-in KB. If we pass
   `data.train`, `convert.type` (`quantile` | `fixed` | `empirical`) must be pinned too.
5. **The P4.2 search cap.** 33 of 41 GPU-hours go to a secondary arm, already assuming a
   capped search; full nested CV would exceed 100. The cap is a decision to record, not a
   silent default.

## Risks to carry into the cards

- InterVA-5's knowledge base was partly trained on half of PHMRC, so PHMRC is not a clean
  out-of-sample test for P1.
- Three-generation instrument gap: our data is WHO 2012, InterVA-5 targets WHO 2016,
  deployment would use WHO 2022.
- Java/rJava is the most common openVA install failure; the JDK architecture must match the
  R build. Pin the JDK in the container image alongside R and the packages.
- The Tariff package is not IHME-affiliated and does not fully replicate SmartVA-Analyze.
  Name the implementation wherever it is reported.

## Free acceptance tests (before real data)

- **openVA toolkit paper's PHMRC example** — adult, Andhra Pradesh held out (1,554 test /
  6,287 train), `gs_text34`: CSMF accuracy InterVA 0.53, InSilicoVA 0.74, NBC 0.77,
  Tariff 0.68. We have this dataset; reproducing it is the M2/M3 gate.
- **`RandomVA5`**, the synthetic WHO-2016 dataset shipped with openVA — exercises P1/P2 plus
  the contract and metric layers before any real data.
- **Null pipelines** (M0, done) — the arms that must lose. CCCSMF ≈ 0 for random assignment.

## Candidate arms not yet in the table

- `physician_debias()` / `phy.debias` — lets InSilicoVA incorporate physician coding directly,
  de-biased across coders. We have physician labels on Rakai only.
- `subpop` — separate CSMFs per sub-population under a shared probability matrix; the right
  way to handle Rakai vs Kyamulibwa.
- **NBC** (`nbc4va`) — a nearly-free fifth baseline that beat everything at 0.77 in the
  openVA paper's own example.
- **Bag-of-words baseline** (Jeblee et al. 2019 style, word counts + ANOVA feature
  selection). If frozen embeddings cannot beat word counts, that is itself a finding.
