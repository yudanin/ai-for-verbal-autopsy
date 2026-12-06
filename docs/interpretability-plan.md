# Interpretability analysis plan (PHMRC)

**Status:** draft, 2026-11-16, for Michael's approval. Nothing in it has been run.
**Decisions it rests on:** `interpretability-no-shap` (2026-11-16), `claude-p3-2-interpretability`
(2026-11-05), `h2-h4-tests` (P6.1.0-trained as the recalibration control), `p6-1-6-cpu-option`,
`p6-1-7-e2b-cpu`.

## 1. Questions

1. **Why does fusion beat P3?** Where do the gains in agreement and CSMF accuracy come from, by
   cause and by death, and how much is recalibration rather than new information?
2. **What does each component rely on?** P3 on the questionnaire; the narrative arms on the
   narrative.
3. **How does the combiner use its inputs?** Which input it follows when they disagree, and how
   much each input carries.
4. **Link between the levels:** in the deaths where fusion changed the outcome, what did the
   narrative input rely on?

## 2. Rules for every method

- **PHMRC only**, pooled outer folds (4,519 deaths). The confirmation set (holdout) is never read.
- **No SHAP and no other post-hoc attribution of a black box** (`interpretability-no-shap`). A
  fusion's components are treated as units; how an LLM uses its input is shown only by
  interventions on realistic inputs (M8).
- **Descriptive, not hypothesis tests.** Uncertainty is shown with a paired bootstrap over deaths
  (10,000 resamples, seed 0) where a figure is a difference.
- **Associations, not clinical claims.** Any statement that reads as clinical meaning cites a
  source or is labelled unsourced.
- **Exploratory pipelines stay labelled** (P6.1.6, P6.1.7, P4.2-e2b-cpu: outside H1–H5).
- **Fixed before running:** samples, seeds, matching rules and the sentence splitter for M8 are
  written into this plan (appendix) before any model call.

## 3. Methods

| ID | Method | What it answers | Data | New run? | Cost, time |
|---|---|---|---|---|---|
| **M1** | **Uniform light layer**: McFadden's pseudo-R², per-cause sensitivity and precision, input-shuffle importance for fusions, the chosen combiner or rule per fit (all already stored) | A comparable first look at every pipeline | Stored | No | $0; minutes; shown in the viewer |
| **M2** | **Gain decomposition against P3**: the change in agreement split exactly into per-cause terms (deaths of a cause × change in its sensitivity ÷ N); the change in CSMF accuracy split into per-cause terms (change in \|predicted share − true share\|; exact for natural CSMF, per draw then averaged for resampled CSMF); **net flips** (deaths P3 got wrong and fusion right, minus the reverse), each flip labelled by which input agreed with the fusion | Q1 | Stored predictions | No | $0; minutes |
| **M3** | **Recalibration vs information**: P6.1.0-trained (the same combiner search over P3 alone, H4's control) − P3 = recalibration; fusion − P6.1.0-trained = information from the other inputs; for agreement, CSMF accuracy and ECE. P6.1.0 (with soft voting) as a sensitivity check | Q1 | Stored | No | $0; minutes |
| **M4** | **Combiner behaviour**: on deaths where the inputs' top causes differ, the share of times the fusion follows each input, and its agreement when it does; stored input-shuffle importance per fold; the combiner chosen per fold and for the final model | Q3 | Stored | No | $0; minutes |
| **M4b** | **Combiner internals** (optional): refit the chosen combiner (`va run p6.1 --jobs 8`), check that it reproduces the stored probabilities exactly, then read its coefficients (logistic) or splits (trees) | Q3, in depth | Stored inputs | Yes: combiner refit only | $0; ~10 min per pipeline |
| **M5** | **Stratified gain**: the fusion − P3 gain by narrative length quintile, by site, by P3's confidence band, and by cause group (WHO 2022 categories, Chu Level 3; `va/cause_groups.py`) | Q1: when it helps | Stored | No | $0; minutes |
| **M6** | **P3's grouped permutation importance with fold stability**: the stored top-20 questions per outer fold; rank stability across the five folds; reported as what this model leaned on in PHMRC | Q2 (P3) | Stored (`explanations`) | No | $0; minutes |
| **M7** | **Narrative lens** (descriptive): word stems over-represented in the deaths fusion rescued, per cause, from PHMRC's 679 `word_*` columns (used by no arm), with the base rate in all deaths of that cause | Q4, descriptive | Stored + data | No | $0; minutes |
| **M8a** | **Deletion test, Gemma 4 E2B** (P4.2-e2b-cpu): each death scored by the saved outer-fold model that did not train on it; (i) leave one sentence out, every sentence; (ii) delete pre-specified symptom sentences; control: random sentences of matched length from the same narrative. The model is deterministic, so no repeat control. Measures: change in the top cause, change in the probability of the original top cause and of the true cause | Q2, Q4 (E2B) | Saved E2B models (`~/work/e2b-fold0`, `~/work/e2b-5fold`) | Yes: inference only, local | $0; about 0.35 s per death per condition; well under an hour for the sample |
| **M8b** | **Deletion test, Claude** (P5, P6.2.2; P3.2 as in `claude-p3-2-interpretability`): delete what the stored rationale cites; controls: the same amount deleted at random, and the unchanged prompt asked again (Claude kept the same top cause on 86–90% of identical calls). Optional: sufficiency (keep only what is cited). For P6.2.2, narrative and questionnaire deleted separately. Measured on probabilities as well as the top cause (Siegel et al. 2024) | Q2, Q4 (Claude) | Stored answers + new calls | Yes: API calls | See §5; needs Michael's go-ahead; public PHMRC only |
| **M8c** | **Deletion test, open prompted models** (optional; Gemma 4 P6.2.1 v1, the H1 input; P5): as M8b, with a repeat control (Gemma P5 kept its top cause on only about 73% of repeats) | Q2 for the H1 input | New calls on a pod | Yes: pod | Pod time; Michael starts the pod |
| **M9** | **Global surrogate** (Claude P3.2 only, as decided): ridge multinomial regression on the coded answers, cross-fitted; reported with its fidelity as a description, never as the reason for a prediction | Q2 (P3.2), description | Stored predictions | No | $0; minutes |
| **M10** | **Referral curve**: agreement on the deaths kept when the least confident X% go to a physician; by pipeline | When to trust a prediction (slide 20's question to physicians) | Stored probabilities | No | $0; minutes |

**Sample for M8:** 200 deaths from the outer folds, seed 0: 100 drawn from the deaths P6.1.7 (for
M8a) or P6.1.3 (for M8b) rescued from P3's errors, 100 drawn at random from all deaths. This
connects the component tests to the fusion gain (Q4) while keeping a general baseline.

## 4. Methods by pipeline

● = planned; ○ = optional; c = used as the control or comparator; – = not applicable or not
possible. "In depth" pipelines are the H1 model, RHSP's two CPU options and one Claude reference;
every other pipeline gets M1 only.

| Pipeline | Role | M1 | M2 | M3 | M4 | M4b | M5 | M6 | M7 | M8 | M9 | M10 | Why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P3** | Structured comparator | ● | c | c | – | – | c | ● | – | – | – | ● | The baseline every gain is measured against; what it leans on |
| **P6.1.4** | H1 model (P3 + P4.2 + P6.2.1 Gemma) | ● | ● | ● | ● | ○ | ● | – | ● | – | – | ● | The paper's main claim |
| **P6.1.6** | RHSP CPU option 1, exploratory (P3 + P4.1) | ● | ● | ● | ● | ○ | ● | – | ● | – | – | ● | A deployment candidate |
| **P6.1.7** | RHSP CPU option 2, exploratory (P3 + P4.1 + E2B) | ● | ● | ● | ● | ○ | ● | – | ● | via E2B | – | ● | A deployment candidate; its E2B input can be tested locally |
| **P6.1.3** | Claude reference (P3 + P4.1 + P6.2.2 Claude) | ● | ● | ● | ● | ○ | ● | – | ○ | via P6.2.2 | – | ○ | Upper reference for the paper |
| **P6.1.0-trained** | H4's control (combiner over P3 alone) | ● | – | c | – | – | – | – | – | – | – | – | Separates recalibration from information |
| **P4.2-e2b-cpu** | Input to P6.1.7, exploratory | ● | – | – | – | – | – | – | – | **M8a** | – | – | Saved, deterministic, local: interventional evidence at $0 |
| **P4.1** | Input to P6.1.3, P6.1.6, P6.1.7 | ● | – | – | – | – | – | – | – | – | – | – | Model not saved; no interpretable features (embeddings) |
| **P4.2** | Input to P6.1.4 | ● | – | – | – | – | – | – | – | – | – | – | Weights not kept: outputs only |
| **P6.2.1 Gemma v1** | Input to P6.1.4 | ● | – | – | – | – | – | – | – | ○ M8c | – | – | Needs a pod |
| **P6.2.2 Claude** | Input to P6.1.3 | ● | – | – | – | – | – | – | – | **M8b** | – | – | Narrative and questionnaire deleted separately |
| **P5 Claude** | Narrative-only reference | ● | – | – | – | – | – | – | – | **M8b** | – | – | The purest narrative arm |
| **P3.2 Claude** | Questionnaire-only LLM | ● | – | – | – | – | – | – | – | **M8b** | ● | – | Already decided (`claude-p3-2-interpretability`) |
| P1, P2 | Conventional algorithms | ● | – | – | – | – | – | – | – | – | – | ○ | M1 only |
| P6.1.1, P6.1.2, P6.1.5, P7.1–P7.4, P6.1.x single-family rows | Other fusions and variants | ● | – | – | – | – | – | – | – | – | – | – | M1 only: not chosen, not deployed |
| P3.3, P6.3 | Fine-tuned (weights not kept) | ● | – | – | – | – | – | – | – | – | – | – | M1 only |
| P5, P3.2, P6.2 on Gemma, MedGemma, Ministral; prompt and thinking variants | Prompted variants | ● | – | – | – | – | – | – | – | – | – | – | M1 only |
| Null models | Must lose | – | – | – | – | – | – | – | – | – | – | – | – |

## 5. Cost of the model calls (M8b)

Per call, measured on our Claude runs with the batch discount: P5 $0.005, P3.2 $0.010, P6.2.1
$0.010, P6.2.2 $0.014. 200 deaths per arm.

| Arm | Conditions per death | Calls | Cost |
|---|---|---|---|
| Pilot (20 deaths, P5 and P6.2.2) | as below | ~160 | ~$2 |
| P5 | cited deletion, random control, repeat | 600 | ~$3 |
| P6.2.2 | cited narrative, cited answers, a random control for each, repeat | 1,000 | ~$14 |
| P3.2 (already decided) | cited deletion, random control, repeat | 600 | ~$6 |
| **Total** | | **~2,360** | **~$25** |

Adding the sufficiency condition adds one call per death (~+$6); 400 deaths per arm doubles the
cost. Without the batch discount, double everything. No call is made without Michael's go-ahead.

## 6. Order of work

| Phase | Methods | Needs |
|---|---|---|
| A | M1–M7, M9, M10 on stored data | Nothing new; CPU minutes |
| B | M4b (optional), M8a on E2B | Local CPU; short |
| C | M8b: pilot, then P5, P6.2.2, P3.2 | Michael's go-ahead for the calls (~$25) |
| D | M8c (optional) | A pod, started by Michael |

## 7. Outputs

- One table or figure per method and pipeline, with the numbers in a JSON file beside it.
- A "why fusion gains" summary for P6.1.4 and P6.1.7 (M2, M3, M5): the per-cause contributions,
  the recalibration and information shares, and where the gain is concentrated.
- A section for the final report, including the justification for not using SHAP
  (`interpretability-no-shap`).
- Viewer: M1 for every pipeline; the M2/M3 summary on the in-depth pipelines' run pages (to be
  agreed).

## 8. Limits

- Component analyses do not add up to an explanation of a fusion: the combiner reweights inputs
  death by death. M8's sample over-includes the deaths fusion rescued for that reason.
- The deletion test shows what a model's answer depends on in realistic inputs; it does not show
  the mechanism inside the model. Deleting sentences still shortens the narrative; the matched
  random control accounts for length.
- A rationale-deletion result can reflect self-consistency rather than faithfulness (Parcalabescu
  and Frank 2024).
- P4.2, P3.3, P6.3 (weights not kept), P4.1 and the combiners (models not saved) can be analysed
  only through their stored outputs, except by refitting (M4b).
- Everything describes models fitted on PHMRC.

## References

Method sources (PDFs in `Capstone/Papers`): Li, Monroe and Jurafsky 2016; DeYoung et al. 2020
(ERASER); Hooker et al. 2019 (ROAR); Jacovi and Goldberg 2020; Atanasova et al. 2023; Lanham et al.
2023; Turpin et al. 2023; Chaturvedi et al. 2024; Parcalabescu and Frank 2024; Madsen et al. 2024;
Siegel et al. 2024; Matton et al. 2025; Fisher, Rudin and Dominici 2019; Breiman 2001 (not saved).
For the SHAP decision: Lundberg and Lee 2017; Rudin 2019; Slack et al. 2020; Kumar et al. 2020;
Hooker, Mentch and Zhou 2021. Verbal autopsy context: Chu 2025; Chen et al. 2025 (LA-VA); Mapundu
et al. 2023 (LIME on narratives); Wen et al. 2025.

## Appendix: fixed before Phase B/C (to be filled in and approved)

- Sentence splitter for PHMRC narratives.
- Symptom sentence sets for M8a (ii): how P3's top questions map to sentences.
- Rule for matching a rationale to sentences and to questionnaire answers (M8b).
- Sample draw: seeds and the exact rescued-death definition.
