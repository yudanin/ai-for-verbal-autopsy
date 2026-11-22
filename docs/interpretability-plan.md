# Interpretability analysis plan (PHMRC)

**Status:** draft, 2026-11-16, revised 2026-11-21. Nothing in it has been run.
**Decisions it rests on:** `interpretability-no-shap` (2026-11-16), `claude-p3-2-interpretability`
(2026-11-05), `h1-h5-result` (2026-10-26), `h2-h4-tests` and `h2-h4-result` (2026-11-04).

## 1. Questions

1. **Why does learned fusion beat P3, and why does prompted fusion not?** P6.1.4 is 6.5 points
   of agreement above P3, and P6.2.1 is 2.5 points below it. Which causes and which cases make
   up each difference, and how much of P6.1.4's gain is only a better calibration of P3's own
   probabilities rather than new information from the narrative?
2. **What does each component's answer depend on?** For P3, which questions; for the narrative
   inputs, which parts of the narrative and the coded answers.
3. **How does P6.1.4's combiner use its three inputs?** Which input it follows when their top
   causes differ, and how much of its agreement each input carries.
4. **The link between questions 1 and 2:** in the cases P6.1.4 gets right and P3 gets wrong,
   and where P6.2.1 gave the fusion's answer, what did P6.2.1's answer depend on?
5. **Where is a fusion no better than its parts?** Which cases and causes an input of P6.1.4
   got right and the fusion did not, whether recalibrating P3 alone changes the cause shares
   without picking better causes, and why P6.2.1, which reads the same questionnaire as P3 and
   the narrative as well, falls below P3.
6. **When can a prediction be trusted?** How agreement rises when a pipeline's least confident
   cases are sent to a physician instead.

**How they serve the paper's research questions.** The paper answers RQ2 descriptively, and this
plan is that answer; it also explains the results behind RQ1, RQ3 and RQ4.

| Paper | Plan questions | Main methods |
|---|---|---|
| RQ1: does adding the narrative improve agreement? (H1, H4) | 1, 3, 5 | M2, M3, M4, M12, M13 |
| RQ2: which parts of the narrative drive any improvement? | 2, 4 | M8, M9, M14 |
| RQ3: which causes gain most from the narrative? (H2, H3) | 1 | M2 (by cause), M6 (by cause group) |
| RQ4: beat InterVA and InSilicoVA without losing CSMF accuracy? (H1, H5) | 1 | M2 and M3 (CSMF accuracy) |
| The abstention rule (top probability below 0.4 flagged) | 6 | M11 |

## 2. Scope

### 2.1 Data

- **PHMRC adult data only** (the 34-cause label space `phmrc_adult_gs34`). The Rakai data is set
  aside for now.
- **Two stages, the same analysis.**
  1. **The pooled outer-fold predictions** of the runs H1–H5 were decided on: 4,519 cases, each
     scored by a model that did not train on it, in the no-cutoff run (every case answered).
  2. **The holdout** (1,131 cases), scored by the final models trained on all 4,519 development
     cases. It is opened once, after the fold analysis is frozen, together with the paper's
     holdout validation of H1–H5, and the analysis is repeated on it without change (§7).

### 2.2 Pipelines in scope

Only the pipelines that H1–H5 use.

| Pipeline | Role in H1–H5 |
|---|---|
| **P3** | The comparator: picked in all five outer folds from the comparator pool. Also an input to P6.1.4 |
| **P6.1.4** | H1's learned fusion (superior to P3), the pipeline tested in H2–H4, and H5's learned fusion. Its inputs are P3, P4.2 and P6.2.1 Gemma 4 v1 |
| **P6.2.1 Gemma 4 v1** | H1's prompted fusion (ruled out) and H5's prompted fusion. Also an input to P6.1.4 |
| **P4.2** | An input to P6.1.4: Gemma 4 26B-A4B LoRA-tuned on the narrative |
| **P6.1.0-trained** | H4's control: the same combiner search as P6.1.4 over P3 alone |
| **P1, P2, P3.2** (Gemma 4, MedGemma 27B, Ministral 3 14B, Claude Opus 5.5) | The rest of the comparator pool, never picked. P3.2 Gemma 4 is also P6.2.1's questionnaire-only counterpart in M13 |

## 3. Methods

### Approach, and why not SHAP

**What SHAP does.** SHAP [1] explains one prediction by dividing the difference between
the model's output for that case and its average output among the inputs, using Shapley values
from game theory. To compute the division it replaces inputs with values taken from other cases
and records how the output changes. LIME and other post-hoc attribution methods work the same
way in principle: they probe a fitted model from the outside and fit an explanation to its
responses.

**Why it is not used** (decision `interpretability-no-shap`):

1. **It describes behaviour, not mechanism.** It reports which inputs move a fitted model's
   output on our data. For a language model read as a black box, this finds what goes together
   with the answer in our cases. It gives no evidence that the model uses those inputs to decide,
   or that the same inputs would come out on another fit or another data set. For high-stakes
   uses, Rudin [2] argues that post-hoc explanations of black boxes can mislead, and that
   interpretable models or direct tests should be used instead.
2. **Correlated inputs make the division arbitrary.** When two inputs carry the same
   information, how the credit is divided between them is a convention of the method, not a
   property of the model [3]. Verbal autopsy answers are strongly correlated: symptom
   clusters, and skip logic that makes one answer depend on another.
3. **The probed inputs do not occur in reality.** Replacing an input with another case's value
   makes combinations no real case has (for example "no fever" with "fever for two weeks"). The
   model's response to them says little about real cases [4]. For a narrative, masking
   words makes text unlike any real narrative.
4. **It can be gamed.** A model can be built to show harmless-looking attributions while it
   relies on something else [5], so a plausible attribution is not evidence by itself.
5. **It needs the fitted model, and we do not have it.** The harness stored predictions, not
   P3's or the combiners' fitted models, and P4.2's weights were not kept. For a prompted model,
   SHAP would need thousands of calls for every case explained.

In verbal autopsy work, Chu [6] used SHAP only in the dissertation's models of how much information a
questionnaire carries, not for cause assignment; LA-VA [7] used no feature attribution; and
Mapundu et al. [8] applied LIME to narratives, the approach this plan does not take.

**What is used instead,** in this order of preference:

- **Exact decompositions of stored predictions** (M2, M3, M4, M6, M12, M13). Each fusion input is
  treated as one unit. The figures need no fitted model and no artificial inputs, and their terms
  add up exactly to the difference being explained.
- **Interventions on realistic inputs, against controls** (M9). To learn what a language model's
  answer depends on, the real input is changed (whole sentences or answers deleted) and the real
  model is asked again; random deletions of the same size and an unchanged repeat show how much
  change to expect anyway.
- **Reading an interpretable model directly** (M5): the combiner's own weights, when the refit
  reproduces it exactly.
- **Descriptions, labelled as such** (M7, M8, M10): P3's permutation importance with its fold
  stability, the words in the rescued cases' narratives, and a surrogate of Claude's answers
  with its fidelity. None of them is reported as the reason for a prediction.

### M1: Standard profile of each pipeline

- **Questions:** background for questions 1–6.
- **What it answers:** how each pipeline in scope behaves, using the same metrics for every
  pipeline, so that the later methods start from a common view. It shows how far the pipeline's
  probabilities are from a model that knows only the cause shares, which causes it gets right,
  which causes its answers are trustworthy for, and, for a fusion, which of its inputs it cannot
  do without.
- **Why this method:** later differences must not come from measuring pipelines in different
  ways. Per-cause figures are how verbal autopsy studies report a method's strengths (Chu
  [6] uses confusion matrices, LA-VA [7] per-cause accuracy), and the pseudo-R² uses the
  whole probability vector, not only the top cause.
- **How:**
  - *McFadden's pseudo-R²* [9]: 1 − (log-likelihood of the pipeline's probabilities for
    the true causes) ÷ (log-likelihood of the training folds' cause shares). 0 means no better
    than guessing from the cause shares; higher is better.
  - *Per-cause sensitivity* (of the cases with cause *c*, the share the pipeline assigns to *c*)
    and *per-cause precision* (of the cases the pipeline assigns to *c*, the share that have
    cause *c*), for the 34 causes.
  - *Input-shuffle importance*, fusions only (already stored for P6.1.4 and P6.1.0-trained): in
    each outer fold's test cases, one input's probability vectors are shuffled across cases and
    the fall in agreement is recorded [10].
  - *Combiner per fit*, fusions only (already stored): the family and setting the selection rule chose
    in each outer fold and for the final model.
- **Data:** stored outer-fold probabilities and run records.
- **New run?** No.
- **Cost, time:** $0; minutes. Shown in the viewer.

### M2: Gain decomposition against P3

- **Questions:** 1; the labels on the flips also serve question 3.
- **What it answers:** which causes, and how many cases, make up the difference between a
  pipeline and P3: P6.1.4's +6.5 points of agreement and +4.8 points of CSMF accuracy, and
  P6.2.1's −2.5 and +2.7. It also says, for each case a fusion changed, which input gave the
  fusion's new answer.
- **Why this method:** the split is exact. Its terms add up to the whole difference, it needs no
  fitted model and no artificial inputs, and it makes no assumption about how the inputs
  interact, which is where SHAP's division is arbitrary. It uses the same predictions H1 and H5
  were decided on.
- **How:**
  - *Agreement* splits exactly by cause: the difference = Σ over causes of (cases with cause *c*
    ÷ 4,519) × (pipeline's sensitivity for *c* − P3's sensitivity for *c*). Each term is one
    cause's contribution.
  - *CSMF accuracy* [11] splits by cause the same way: each cause contributes the change
    in |predicted share − true share|, divided by the formula's denominator. This is exact for
    the test cases' own cause mix; for the resampled figure (500 random cause mixes, the H5
    figure) it is computed per mix and averaged.
  - *Net flips:* cases P3 got wrong and the pipeline got right ("rescued") minus cases P3 got
    right and the pipeline got wrong ("lost"). Rescued minus lost, divided by 4,519, equals the
    agreement difference. For P6.1.4 each flip is labelled by which input's top cause matches the
    fusion's answer (P3, P4.2, P6.2.1, several, or none).
  - *Uncertainty:* every difference gets a 95% interval from a paired bootstrap over cases
    [12] (10,000 resamples, seed 0, cases sorted by id, as for H1–H5). The figures are
    descriptive; no hypothesis is tested. A per-cause term describes these models on PHMRC and
    is not a clinical claim; any statement that reads as clinical meaning cites a source or is
    labelled unsourced.
- **Data:** stored outer-fold probabilities of P3, P6.1.4, P4.2 and P6.2.1.
- **New run?** No.
- **Cost, time:** $0; minutes.

### M3: Recalibration against new information

- **Questions:** 1 and 5.
- **What it answers:** how much of P6.1.4's gain over P3 a trained combiner gives from P3's
  probabilities alone, and how much needs the narrative inputs. Fusion can gain by reshaping
  P3's probabilities, which needs no narrative, or by using what the narrative inputs add.
- **Why this method:** the only way to separate the two without new runs is a control that has
  the same combiner search and no narrative. P6.1.0-trained is exactly that, already run as H4's
  control on the same folds.
- **How:**
  - *Two parts:* (P6.1.0-trained − P3) is the part from recalibration, and (P6.1.4 −
    P6.1.0-trained) is the part from the narrative inputs. Both are computed for agreement,
    resampled CSMF accuracy and ECE [13], and both are split by cause as in M2.
  - *Cause shares:* P6.1.0-trained is 0.3 points below P3 on agreement but 1.4 points above it
    on resampled CSMF accuracy: it reshapes P3's cause shares without picking better causes. For
    each cause, how far P6.1.0-trained moves the predicted share from P3's, and how much of
    P6.1.4's CSMF term for that cause (M2) P6.1.0-trained already has. This shows whether
    P6.1.4's CSMF gain comes from the narrative or from the same reshaping.
  - *Uncertainty:* paired bootstrap intervals as in M2; descriptive.
- **Data:** stored outer-fold probabilities of P3, P6.1.0-trained and P6.1.4.
- **New run?** No.
- **Cost, time:** $0; minutes.

### M4: Combiner behaviour

- **Questions:** 3.
- **What it answers:** which of its three inputs P6.1.4 follows when their top causes differ,
  and how often it is right when it follows each.
- **Why this method:** it counts what the combiner actually did on real cases, rather than
  modelling it. The cases where the inputs disagree are the only ones where combining makes a
  difference.
- **How:** on the cases where the top causes of P3, P4.2 and P6.2.1 are not all the same, a
  table of how often the fusion's top cause is each input's (or none of them), with the fusion's
  agreement in each cell, by pattern of disagreement (for example P3 alone against the two
  narrative inputs). Read beside M1's input-shuffle importance and the combiner chosen per fold.
  Agreement in each cell gets a paired bootstrap interval as in M2.
- **Data:** stored outer-fold probabilities of P6.1.4 and its inputs; stored importance and
  selection logs.
- **New run?** No.
- **Cost, time:** $0; minutes.

### M5: Combiner internals (optional)

- **Questions:** 3.
- **What it answers:** how P6.1.4's combiner weighs each input for each cause. For example, a
  logistic combiner may put more weight on P6.2.1 for some causes and on P3 for others.
- **Why this method:** the combiner is a small model whose parameters can be read directly,
  which is the kind of explanation Rudin [2] recommends over post-hoc attribution. It is
  optional because M4 shows the combiner's behaviour without a refit.
- **How:** the combiners were not saved, so they are refitted from the stored inputs with the
  stored settings (`va run p6.1 --jobs 8`, identical to `--jobs 1`). The refit is accepted only
  if it reproduces the stored outer-fold probabilities exactly; otherwise it would be a
  different model. Then its coefficients (logistic family) or its splits and gain per input
  (tree families) are read, per fold, and kept where they agree across folds.
- **Data:** stored input probabilities and selection logs.
- **New run?** Yes: the combiner refit only, local CPU.
- **Cost, time:** $0; about 10 minutes per fold, under an hour.

### M6: Stratified gain

- **Questions:** 1.
- **What it answers:** for which kinds of cases fusion helps (P6.1.4) or hurts (P6.2.1), and
  whether the gain sits where the narrative is longest or where P3 is least sure.
- **Why this method:** a gain averaged over all cases can hide where it sits. The groups are
  fixed here, from earlier work and from the hypotheses, so that no search for a striking
  subgroup takes place.
- **How:** the M2 agreement difference against P3 computed within groups of cases, with paired
  bootstrap intervals as in M2:
  - narrative length in words, in quintiles (LA-VA [7] reports accuracy by narrative
    length);
  - the six PHMRC sites;
  - P3's top probability, in quintiles;
  - cause group: Chu's Level 3 [6] (`va/cause_groups.py`), the grouping H2 and H3 use.
- **Data:** stored outer-fold probabilities; the data file for length and site.
- **New run?** No.
- **Cost, time:** $0; minutes.

### M7: P3's question importance with fold stability

- **Questions:** 2.
- **What it answers:** which questionnaire questions P3's predictions depend on most in PHMRC,
  and whether the same questions come out in every fold. A question that ranks high in one fold
  only is not a finding.
- **Why this method:** P3's inputs have names, and the importance is already stored for every
  fold, measured on test cases rather than training cases [10], [14]. Shuffling a
  question has the same weakness as SHAP's probing, inputs that do not occur in reality
  [4], so it is kept only as a description, with its fold stability, and not as an
  explanation of any prediction.
- **How:** on each outer fold's test cases all columns of one question are shuffled together,
  and the fall in agreement is that question's importance. Reported: the top 20 per fold, the
  number of folds in which each question is in the top 20, and the mean fall. Described as "what
  this P3 fit depended on in PHMRC", with the known limits: two questions carrying the same
  information share it, a shuffle breaks the skip logic, and agreement moves in steps of about
  one point per fold. A question's rank is not a clinical claim about the symptom.
- **Data:** stored importance tables (`importance.json`).
- **New run?** No.
- **Cost, time:** $0; minutes.

### M8: Narrative word lens

- **Questions:** 4, descriptive only.
- **What it answers:** which words occur more often in the narratives of the cases P6.1.4
  rescued than in all cases of the same cause. This describes the rescued cases; it is not
  evidence that any model used those words.
- **Why this method:** the word columns are independent of every pipeline, so they describe what
  the rescued narratives contain without attributing anything to a model. M9 then tests what the
  model used.
- **How:** PHMRC's 679 `word_*` columns (stemmed word indicators in the released PHMRC data
  [15]; no pipeline uses them). For each cause with at least 10 rescued cases: the
  share of rescued cases whose narrative has the word, against the share in all cases of that
  cause, with a paired bootstrap interval for the difference as in M2. A word that stands out is
  an association, not a clinical sign; any clinical reading cites a source or is labelled
  unsourced. The paper excludes these columns from the questionnaire because they can carry a
  diagnosis the family heard during earlier care; such words (for example a named disease) are
  reported as such, not as symptoms.
- **Data:** M2's rescued cases; the data file.
- **New run?** No.
- **Cost, time:** $0; minutes.

### M9: Deletion test

- **Questions:** 2 and 4; condition 5 serves question 5 (through M13).
- **What it answers:** whether a language model's answer depends on the parts of its input that
  its own rationale cites. A rationale is faithful to the extent that deleting what it cites
  changes the answer more than deleting other parts of the same size [16]. On the rescued
  cases this answers question 4.
- **Why this method:** a model's rationale is not evidence of how it decided [17]; changing
  the real input and asking the real model again tests the dependence directly. Erasing parts of
  the input is an established test [18]–[20], and it has been applied to
  language models' own explanations [21]–[24]. Deleting whole
  sentences or answers keeps the input closer to a real narrative than masking words. The two
  controls separate a cited deletion from any deletion and from the model's own variation. We
  found no verbal autopsy study that uses such a test.
- **How:** each sampled case is asked again with the run's model revision, prompt, verbalisation
  rule and decoding, under these conditions:
  1. the narrative sentences the stored rationale cites, deleted;
  2. the coded answers it cites, deleted (both tests; condition 1 is P6.2.1 only, since P3.2 sees
     no narrative);
  3. for each of 1 and 2, the same number of other sentences or answers of the same case deleted
     at random (control for removing any text [25]);
  4. the unchanged prompt asked again (control for the model's own variation);
  5. the whole narrative deleted (M9a only): P6.2.1's own prompt with the questionnaire alone,
     the clean counterpart M13 needs.

  Measured for each condition: the share of cases whose top cause changes, and the change in
  the probability of the original top cause and of the true cause, since the top cause alone
  hides smaller shifts [26]; for condition 5 also whether the answer is right. Cases with
  no stored rationale, or a rationale that cites nothing that can be matched, are counted and
  left out of conditions 1 and 2. Shares get paired bootstrap intervals as in M2.
  - **M9a, P6.2.1 Gemma 4 v1:** both H1's prompted fusion and an input to P6.1.4. Sample: 200
    cases from the outer folds, seed 0: 100 from the cases P6.1.4 rescued where P6.2.1's top
    cause is the fusion's answer, and 100 at random from all cases.
  - **M9b, P3.2 Claude Opus 5.5:** a comparator candidate; as already decided in
    `claude-p3-2-interpretability`, on the coded answers only. Sample: 200 cases at random.
  - **Fixed before running:** the sentence splitter, the rule that matches a rationale to
    sentences and answers, the samples and their seeds are written into the appendix and
    approved before any model call, so that no choice is made after seeing results.
- **Data:** stored answers and rationales (the answer cache), the data file, the prompt files.
- **New run?** Yes. M9a: calls to Gemma 4 on a pod that Michael starts. M9b: calls to the Claude
  API. Public PHMRC data only.
- **Cost, time:** see §5. Each needs Michael's go-ahead; each starts with a 20-case pilot.

### M10: Global surrogate for P3.2 Claude

- **Questions:** 2.
- **What it answers:** whether Claude's answers on the coded questionnaire can be described as a
  linear function of the answers it saw, and if so, which answers go with which cause. A
  description only, never the reason for a given answer.
- **Why this method:** the hosted model gives no weights and no token probabilities, so a
  surrogate fitted to its stored answers is the only global description that needs no calls
  [27]. Reporting its fidelity first shows how far the description can be trusted.
- **How:** as decided in `claude-p3-2-interpretability`: a ridge multinomial regression fitted
  to Claude's stored P3.2 top causes from the coded answers, cross-fitted over the five outer
  folds (fitted on four, scored on the fifth). Reported first: its *fidelity*, the share of
  held-out cases where it picks Claude's cause. Coefficients only where their sign agrees in
  all five folds. Low fidelity is itself the finding. A coefficient is not a clinical claim.
- **Data:** stored P3.2 Claude predictions; the data file.
- **New run?** No (a local fit, not a pipeline run).
- **Cost, time:** $0; minutes.

### M11: Referral curve

- **Questions:** 6.
- **What it answers:** how agreement on the cases a pipeline keeps rises as more of its least
  confident cases are sent to a physician. It shows when a prediction can be trusted, which is
  slide 20's question to the physicians.
- **Why this method:** it uses only each pipeline's own confidence and answers the physicians'
  question in their terms; it is the standard way to show a classifier that may abstain
  [28].
- **How:** cases sorted by the pipeline's top probability; for each share *x* from 0% to 50% the
  least confident *x* are removed and agreement on the rest is computed. One curve per
  pipeline, with paired bootstrap bands as in M2. Each curve marks the point where the paper's
  abstention rule (top probability below 0.4) would place it, so the curve and the rule can be
  read together.
- **Data:** stored outer-fold probabilities.
- **New run?** No.
- **Cost, time:** $0; minutes.

### M12: What P6.1.4 keeps, creates and drops

- **Questions:** 5 and 3.
- **What it answers:** where P6.1.4 is worse than one of its parts. Overall it beats each of its
  inputs, but in some cases and causes an input may be right where the fusion is not. It
  also says how much a better combiner could still gain at most, and why an input that is weak
  alone (P4.2, 0.404) can still add to P3.
- **Why this method:** a fusion that beats each input overall can still drop correct answers its
  inputs had; only a case-by-case count shows it. The oracle rate and the diversity measures are
  the standard ways to describe what an ensemble's members offer [29].
- **How:**
  - *Four groups of cases:* **selected** (at least one input right, the fusion right),
    **dropped** (at least one input right, the fusion wrong), **created** (no input right, the
    fusion right) and **none** (all wrong). Counted overall, by cause and by which inputs were
    right.
  - *Oracle rate:* the share of cases at least one input gets right. It is a ceiling that needs
    knowing in advance which input is right; the gap between it and P6.1.4's agreement is the
    most a better combiner could gain.
  - *Causes where an input beats the fusion:* for each cause, P6.1.4's sensitivity and its CSMF
    term (as in M2) against each input's, not only P3's. The causes where an input is ahead are
    listed.
  - *How differently the inputs err:* for each pair of inputs, the share of cases both get wrong
    (double fault) and the share where exactly one is right (disagreement). Inputs that are
    wrong on different cases leave the combiner something to gain.
  - *Uncertainty:* paired bootstrap intervals as in M2.
- **Data:** stored outer-fold probabilities of P6.1.4, P3, P4.2 and P6.2.1.
- **New run?** No.
- **Cost, time:** $0; minutes.

### M13: Why prompted fusion falls below P3

- **Questions:** 1 and 5.
- **What it answers:** why P6.2.1, which reads the same coded questionnaire as P3 and the
  narrative as well, is 2.5 points of agreement below P3. It splits the loss into what the
  language model loses by reading the questionnaire worse than P3, and what the narrative adds
  inside the language model; and it shows in which cases the narrative seems to pull the model
  away from a correct answer.
- **Why this method:** P3.2 Gemma 4 is the same language model reading the questionnaire alone,
  so it isolates how well the model reads the questionnaire. M9a's condition 5 removes the one
  difference that remains, the prompt.
- **How:**
  - *Two-part split:* P6.2.1 − P3 = (P3.2 Gemma 4 − P3) + (P6.2.1 − P3.2 Gemma 4). The first
    part is the language model reading the questionnaire alone against P3 (0.299 against 0.487:
    −18.8 points); the second is what adding the narrative gives inside the language model (0.462
    against 0.299: +16.3 points). Each part is split by cause as in M2, with paired bootstrap
    intervals.
  - *The cases P3 gets right and P6.2.1 gets wrong,* split by whether P3.2 Gemma 4 gets them
    right. Wrong suggests the language model cannot read those answers well enough; right
    suggests the narrative pulled it away from a correct answer.
  - *The clean version:* P3.2 uses a different prompt from P6.2.1, so the split above is
    approximate. M9a's condition 5 asks P6.2.1, with its own prompt, the questionnaire alone,
    and the split is repeated on M9a's 200 cases.
  - Read beside M12: learned fusion keeps P3's reading of the questionnaire and adds the
    narrative to it; prompted fusion asks the language model to do both.
- **Data:** stored outer-fold probabilities of P3, P3.2 Gemma 4 and P6.2.1; M9a's condition 5.
- **New run?** No, apart from M9a's condition 5 (see M9).
- **Cost, time:** $0; minutes. Condition 5 is counted in M9a's cost.

### M14: Coding the cited sentences

- **Questions:** 4.
- **What it answers:** what kind of narrative content P6.2.1's answers depend on, above all in
  the cases fusion rescued: a condition the family names (often a doctor's diagnosis or a test
  result), the event that caused the death, or a clinical history that names neither; and how
  often a named condition is already the reference cause.
- **Why this method:** M9a shows that the rescued answers rest on the few narrative sentences the
  rationale cites, but not what those sentences say. A fixed coding rule, applied by two coders
  who do not see the outcome, turns that into a measure; a fixed word list repeats it on every
  case, the holdout included. The categories were drawn from reading 40 rescued cases on the
  outer folds, so M14 is exploratory there and the holdout is its test (deviation log, §11).
- **How:**
  - *Unit:* one case; its text is the narrative sentences its stored P6.2.1 rationale cites
    (appendix A.2). Coders see the whole narrative for context and code only the cited sentences.
  - *Cases:* the 200 M9a outer-fold cases (100 rescued, 100 random); on the holdout, the 100 M9a
    holdout cases.
  - *A. Content category,* the first that applies:
    1. **named condition:** a cited sentence names a disease or an organ failure as something the
       person had or died of ("diagnosed with breast cancer", "he had a tetanus", "blood cancer",
       "heart attack", "kidneys are spoiled", "the liver had stopped working"). A symptom or sign
       alone ("jaundice", "fever", "vomited blood"), a test without a result, or a disease the
       person was said not to have does not count;
    2. **fatal event:** a cited sentence states the external event that caused the death
       (drowning, a fall, a bullet wound, a beating, poison, a burn, a road crash);
    3. **clinical history only:** symptoms, signs, course, treatment or risk factors (alcohol,
       smoking), with no named condition and no fatal event;
    4. **no clinical content:** places, dates, the interview, care-seeking with nothing medical.
  - *B. Source,* for categories 1 and 2: **care or record** when the sentence attributes it to a
    doctor, a test, a hospital report, a post-mortem or records ("the doctor said", "after
    tests", "diagnosed", "the report says"); otherwise **family**.
  - *C. Match with the reference cause,* for category 1, in a second pass: whether the named
    condition belongs to the same one of the 34 PHMRC causes as the reference cause (yes, no,
    unclear), following the PHMRC cause list [15].
  - *Coders:* two team members, independently. For A and B they see the cited sentences and the
    narrative only: not the reference cause, not P3's or P6.2.1's answers, not whether the case is
    rescued. Agreement is Cohen's κ [30] for A and for B; disagreements are settled by
    discussion and the settled code is analysed. One worked example per category (cases 5973,
    1007, 5989 and 2337) goes into the coding sheet and is left out of the agreement figure.
  - *Word list:* a case is flagged when its cited sentences contain both a source word (doctor,
    diagnos-, test, report, result, record, post-mortem, autopsy, x-ray, scan, biopsy, detected,
    "told us") and a condition word (one of the 34 cause names, or a fixed list of lay terms:
    blood cancer, sugar, heart attack, kidney, liver and others). The lay-term list is unsourced;
    it is written down in the code and frozen with the plan. The word list runs on the 200 coded
    cases, where it is set against the human codes, and on every rescued and every other
    outer-fold case.
  - *Analysis:* the share of cases in each category and source, rescued against random; M9a's
    top-cause change when the cited sentences are deleted, by category; the share of
    named-condition cases whose condition matches the reference cause; the word-list flag rate,
    rescued against other cases. Paired bootstrap intervals as in M2; descriptive.
- **Data:** the stored P6.2.1 rationales (the answer cache), the data file, M2's rescued cases and
  M9a's answers; the two coders' sheets.
- **New run?** No model call. Two coders, about 1 to 2 hours each for 200 cases.
- **Cost, time:** $0; the word list takes minutes.

## 4. Methods by pipeline

● = planned; ○ = optional; c = used as the comparator or control; – = not applicable or not
possible. Hover over a column heading for the method's name; click it to go to the method.

| Pipeline | [M1](#m1-standard-profile-of-each-pipeline "M1: Standard profile of each pipeline") | [M2](#m2-gain-decomposition-against-p3 "M2: Gain decomposition against P3") | [M3](#m3-recalibration-against-new-information "M3: Recalibration against new information") | [M4](#m4-combiner-behaviour "M4: Combiner behaviour") | [M5](#m5-combiner-internals-optional "M5: Combiner internals (optional)") | [M6](#m6-stratified-gain "M6: Stratified gain") | [M7](#m7-p3s-question-importance-with-fold-stability "M7: P3's question importance with fold stability") | [M8](#m8-narrative-word-lens "M8: Narrative word lens") | [M9](#m9-deletion-test "M9: Deletion test") | [M10](#m10-global-surrogate-for-p32-claude "M10: Global surrogate for P3.2 Claude") | [M11](#m11-referral-curve "M11: Referral curve") | [M12](#m12-what-p614-keeps-creates-and-drops "M12: What P6.1.4 keeps, creates and drops") | [M13](#m13-why-prompted-fusion-falls-below-p3 "M13: Why prompted fusion falls below P3") | [M14](#m14-coding-the-cited-sentences "M14: Coding the cited sentences") | Why |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P3** | ● | c | c | – | – | c | ● | – | – | – | ● | c | c | – | The comparator every difference is measured against; M7 shows which questions its predictions depend on most |
| **P6.1.4** | ● | ● | ● | ● | ○ | ● | – | ● | via P6.2.1 | – | ● | ● | – | – | H1's supported pipeline and the one H2–H4 test: its gain is the main result to explain, and M12 shows where it is still worse than an input |
| **P6.2.1 Gemma 4 v1** | ● | ● | – | – | – | ● | – | – | ● M9a | – | ● | c | ● | ● M14 | H1's ruled-out pipeline (M13: why it falls below P3), and the input of P6.1.4 that can be tested by deletion |
| **P4.2** | ● | – | – | c | – | – | – | – | – | – | – | c | – | – | Input to P6.1.4; its weights were not kept, so only its outputs can be analysed |
| **P6.1.0-trained** | ● | – | c | – | – | – | – | – | – | – | – | – | – | – | H4's control: separates recalibration from new information, and shows a fusion no better than its input on agreement |
| **P3.2 Claude** | ● | – | – | – | – | – | – | – | ● M9b | ● | – | – | – | – | Comparator candidate; both methods already decided (`claude-p3-2-interpretability`) |
| **P3.2 Gemma 4** | ● | – | – | – | – | – | – | – | – | – | – | – | c | – | Comparator candidate never picked; P6.2.1's questionnaire-only counterpart |
| **P1, P2, P3.2 MedGemma, Ministral** | ● | – | – | – | – | – | – | – | – | – | – | – | – | – | Comparator candidates never picked |

## 5. Cost of the model calls (M9)

| Test | Conditions per case | Calls | Cost, time |
|---|---|---|---|
| M9a pilot (20 cases) | 1, 2, a random control for each, repeat, whole narrative deleted | 120 | Pod time, minutes |
| M9a, P6.2.1 Gemma 4 v1 (200 outer-fold cases) | as above | 1,200 | Pod time: the run recorded 98,109 backend seconds for 8,134 calls (about 12 s a call, summed over concurrent requests), so at most about 4 hours, less with concurrent requests; the pilot measures it |
| M9a on the holdout (100 cases, §7) | as above | 600 | Pod time, at most about 2 hours |
| M9b pilot (20 cases) | 1, random control, repeat | 60 | ~$0.60 |
| M9b, P3.2 Claude (200 outer-fold cases) | as above | 600 | ~$6 at the measured $0.010 a call with the batch discount |

No call is made without Michael's go-ahead, and Michael starts and stops the pod.

## 6. Order of work

| Phase | Methods | Needs |
|---|---|---|
| A | M1–M4, M6–M8, M10–M13 on the outer folds (M13's clean version waits for M9a) | Nothing new; CPU minutes |
| B | M5 (optional) | Local CPU; under an hour |
| C | M9a on the outer folds: pilot, then the full sample | Michael's go-ahead and a pod |
| D | M9b: pilot, then the full sample | Michael's go-ahead for the calls (~$7) |
| D2 | M14: coding sheets for the 200 M9a cases, two coders, agreement, then the word list | Two coders' time |
| E | Freeze (§7.1): the plan, code, fold outputs and a summary of the fold results committed and recorded as a decision | Before the holdout is opened |
| F | The holdout, opened once with the H1–H5 holdout validation: every method of §7.2, then M9a's holdout sample | A pod for M9a; Michael's go-ahead |
| G | The paper (§9): tables, figures and numbers regenerated from the outputs of both stages | |

## 7. Replication on the holdout

### 7.1 Freeze point

- Before the holdout is opened: the appendix is filled in and approved, Phases A–D are done, and
  the plan, the analysis code, the fold outputs and a written summary of the fold results are
  committed. The commit is recorded as a decision (`interpretability-plan-frozen`) and its hash
  goes into the paper. The paper itself is written later.
- The analysis command refuses to read the holdout until that decision exists.
- The holdout is opened once, for this plan and the paper's holdout validation of H1–H5 together.
- Between the two stages only the record set changes: every script takes it as a parameter
  (`--set outer` or `--set holdout`), with the same settings and seeds. No method, threshold,
  sample rule or criterion below changes after the freeze; any change goes into the deviation
  log (§11).

### 7.2 What runs on the holdout

The holdout predictions of every pipeline in scope are stored. They come from the final models,
trained on all 4,519 development cases, so the holdout describes the models as they would be
deployed rather than the fold models.

| Method | On the holdout | Note |
|---|---|---|
| M1 | Yes | Input-shuffle importance is stored for the outer folds only: on the holdout it needs the final P6.1.4 and P6.1.0-trained combiners refitted, accepted only if they reproduce the stored holdout probabilities exactly |
| M2, M3, M4 | Yes | |
| M5 | Yes, if run | The final combiner, refitted on the same condition as in M1 |
| M6 | Descriptive only | Many strata have fewer than 30 holdout cases |
| M7 | Yes | Needs P3's final model refitted, accepted only if it reproduces the stored holdout probabilities exactly |
| M8 | Descriptive only | Few causes will have 10 rescued holdout cases |
| M9a | Yes, on 100 holdout cases drawn at random (seed 0), all five conditions | The holdout has too few rescued cases for the rescued half; condition 5 gives M13's clean split on the holdout |
| M9b | No | A comparator candidate never picked; the folds suffice |
| M10 | Yes | The surrogate fitted on the outer folds is scored on the holdout: a clean test of its fidelity |
| M11, M12, M13 | Yes | |
| M14 | Yes | The two coders code the 100 M9a holdout cases; the word list runs on every holdout case |

### 7.3 What counts as holding on the holdout

Fixed now, before either stage. Each figure is reported as **consistent**, **not consistent** or
**too few cases** (when it rests on fewer than 30 holdout cases). These are descriptive
judgements, not hypothesis tests, and a figure that is not consistent is reported as it is.

| Method | Consistent when |
|---|---|
| M2 | The overall differences in agreement and CSMF accuracy have the same sign as on the folds and their holdout intervals contain the fold estimates; of the five causes with the largest fold contributions, at least four have the same sign on the holdout |
| M3 | The narrative part (P6.1.4 − P6.1.0-trained) of the agreement gain has a holdout interval above zero, and the recalibration part has the fold sign |
| M4 | In each disagreement pattern with at least 30 holdout cases, the input the fusion follows most often is the same as on the folds |
| M7 | At least half of the fold-stable questions (in the top 20 in all five folds) are in the final model's holdout top 20 |
| M9a | On the random half, deleting the cited sentences changes the top cause more often than the random control, as on the folds; condition 5 moves agreement in the same direction as on the folds |
| M10 | The holdout fidelity's interval overlaps the fold fidelity's |
| M11 | The holdout curve stays inside the fold curve's 95% band at 10%, 20% and 30% referred |
| M12 | The holdout intervals of the four group shares and of the oracle rate contain the fold estimates |
| M13 | Both parts of the split have the fold signs |
| M14 | On the holdout, the word-list flag rate is higher among the cases P6.1.4 rescued than among the other cases, with the interval of the difference above zero |

M1, M5, M6 and M8 have no criterion and are reported descriptively on both stages.

### 7.4 Size

1,131 cases over 34 causes leave many causes with fewer than 20 holdout cases. The figures in
§7.3 are the replication test; per-cause holdout figures are reported as descriptive only. With
34 causes and 95% intervals, about two per-cause intervals will exclude zero by chance alone, on
either stage.

## 8. Outputs

- One table or figure per method, pipeline and stage, with the numbers in a JSON file beside it.
- A summary of why P6.1.4 beats P3 (M2, M3, M4, M6, M12) and why P6.2.1 does not (M2, M6,
  M13): the per-cause contributions, the recalibration and information shares, where the gain
  or loss is concentrated, and where a fusion is still no better than one of its parts.
- A replication table: each §7.3 figure on the folds and on the holdout, with its verdict.
- M14's coding sheets (record-level, kept with the records) and its category table.
- The paper's tables, figures and number macros, generated from the JSON (§9.2).
- Viewer: M1 for every pipeline in scope; the M2 and M3 summary on P6.1.4's and P6.2.1's run
  pages (to be agreed).

## 9. From plan to paper

### 9.1 Where each part goes

| Plan | Paper (`main.tex`) |
|---|---|
| §1 and the RQ table | Introduction: RQ2, which the paper now answers "descriptively", points to this analysis |
| §2 and §3, without the internal items (go-aheads, the pod, costs, the viewer) | Methods: a new subsection "Interpretability analysis", with a short paragraph on why SHAP is not used |
| §7.1 | Methods: one paragraph stating that the plan was fixed before the holdout was opened, with the commit hash |
| M2, M3, M12, M13 results | Results: they replace and extend the current "Sources of the fusion gain" subsection |
| M8, M9 results | Results: a new subsection answering RQ2 |
| M11 | Results, beside the abstention rule |
| §7.3 replication table | Results: a subsection "Replication on the holdout" |
| The reasons for not using SHAP | Discussion |
| §10 | Limitations |
| §11, if not empty | Appendix: deviations from the plan |

Main text: the M2 per-cause figure for P6.1.4 against P3, the M3 split, the M12 four-group
table, the M13 split, the M9a results, the M11 curves and the replication table. Appendix: M1,
M4, M6, M7, M8, M10 and every per-cause holdout table.

### 9.2 How numbers reach the paper

- The analysis writes LaTeX tables (`booktabs`, as the paper uses), PDF figures and two macro
  files, `interp-numbers-outer.tex` and `interp-numbers-holdout.tex` (for example
  `\InterpGainAgreementPsixonefour`), from the same JSON as everything else. The paper inputs
  them; no number is typed by hand. The holdout stage fills the second file.
- The files are copied into the Overleaf project's `figures/` and a new `interp/` folder.

### 9.3 References and terms

- **References:** the paper uses natbib with `IEEEtranN`. Seven of this plan's references are
  already in its `references.bib` under these keys: `chen2025lava`, `chu2025`,
  `murray2011design`, `murray2011metrics`, `guo2017`, `efron1979` and `cohen1960`. The other 24
  go in as new BibTeX entries.
- **Terms:** "deaths" for the people and their causes, "cases" for the data and the metrics
  (as Chen et al. [7] do; decided 2026-11-21). The draft paper says "record" in Data and
  Methods; the final paper uses "case" there. The plan uses the paper's "holdout" and "selection
  rule" and its pipeline labels.
- **Figures:** the plan quotes differences from the stored results, unrounded before
  subtraction. P6.1.4's CSMF accuracy is 4.84 points above P3's (the H5 estimate), so 4.8; the
  draft's "4.9" is the difference of the rounded figures (0.699 − 0.650). P6.2.1's is 2.71, so
  2.7.

## 10. Limits

- The component analyses do not add up to an explanation of P6.1.4: the combiner reweights its
  inputs case by case. M9a's sample over-includes the cases P6.1.4 rescued for that reason.
- The deletion test shows what an answer depends on in realistic inputs; it does not show the
  mechanism inside the model. Deleting sentences also shortens the input; the random control of
  the same size accounts for that, and a deleted sentence's information may remain in another
  sentence, so reliance can be understated [25].
- A rationale-deletion result can reflect the model's self-consistency rather than the
  faithfulness of its rationale [31].
- M13's split with P3.2 Gemma 4 compares two prompts, not one prompt with and without the
  narrative; only M9a's condition 5 gives the clean comparison, and only on 200 outer-fold and
  100 holdout cases.
- M12's oracle rate is a ceiling no real combiner reaches: it knows which input is right.
- M14's categories were drawn from reading 40 rescued outer-fold cases, so its fold figures are
  exploratory; the holdout is its test. A cited set is incomplete where the rationale paraphrases.
- P4.2 (weights not kept) and the combiners (not saved) can be analysed only through their stored
  outputs, except by refitting (M5, and the holdout refits in §7.2).
- The fold stage describes the fold models and the holdout stage the final models; they are
  related but not the same models.
- Everything describes models fitted on PHMRC.

## 11. Deviation log

Every change to this plan after the freeze point (§7.1), and every change after the fold results
are seen, is recorded here, with its reason. None yet.

| Date | Change | After the fold results? | After the holdout results? | Reason |
|---|---|---|---|---|
| 2026-11-21 | M14 added: coding the sentences P6.2.1's rationales cite (two coders, blind to the outcome; a fixed word list), with its holdout criterion (§7.3) | Yes: after Phase A and M9a on the outer folds | No | M9a showed that the rescued answers rest on the cited sentences; reading 40 of them suggested many name a condition the family heard from a doctor. M14 measures this with a fixed rule; exploratory on the outer folds, tested on the holdout |
| 2026-11-21 | M9, condition 2: wording corrected to "both tests; condition 1 is P6.2.1 only" | Yes | No | The earlier wording put the P3.2 note on the wrong condition; the code always ran condition 2 on both |


## References

[1] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 4765–4774.

[2] C. Rudin, "Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead," *Nature Mach. Intell.*, vol. 1, no. 5, pp. 206–215, 2019.

[3] I. E. Kumar, S. Venkatasubramanian, C. Scheidegger, and S. Friedler, "Problems with Shapley-value-based explanations as feature importance measures," in *Proc. 37th Int. Conf. Mach. Learn. (ICML)*, 2020, pp. 5491–5500.

[4] G. Hooker, L. Mentch, and S. Zhou, "Unrestricted permutation forces extrapolation: Variable importance requires at least one more model, or there is no free variable importance," *Statist. Comput.*, vol. 31, no. 6, Art. no. 82, 2021.

[5] D. Slack, S. Hilgard, E. Jia, S. Singh, and H. Lakkaraju, "Fooling LIME and SHAP: Adversarial attacks on post hoc explanation methods," in *Proc. AAAI/ACM Conf. AI, Ethics, Soc. (AIES)*, 2020, pp. 180–186.

[6] Y. Chu, "Leveraging language models and machine learning in verbal autopsy analysis," Ph.D. dissertation, Dept. Sociol., The Ohio State Univ., Columbus, OH, USA, 2025. arXiv:2508.19274.

[7] Y. T. Chen, T. H. McCormick, L. Liu, and A. Datta, "LAVA: Language model assisted verbal autopsy for cause-of-death determination," arXiv:2509.09602, 2025.

[8] M. T. Mapundu, C. W. Kabudula, E. Musenge, V. Olago, and T. Celik, "Explainable stacked ensemble deep learning (SEDL) framework to determine cause of death from verbal autopsies," *Mach. Learn. Knowl. Extr.*, vol. 5, no. 4, 2023, doi: 10.3390/make5040079.

[9] D. McFadden, "Conditional logit analysis of qualitative choice behavior," in *Frontiers in Econometrics*, P. Zarembka, Ed. New York, NY, USA: Academic Press, 1974, pp. 105–142.

[10] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.

[11] C. J. L. Murray, R. Lozano, A. D. Flaxman, A. Vahdatpour, and A. D. Lopez, "Robust metrics for assessing the performance of different verbal autopsy cause assignment methods in validation studies," *Popul. Health Metr.*, vol. 9, Art. no. 28, 2011.

[12] B. Efron, "Bootstrap methods: Another look at the jackknife," *Ann. Statist.*, vol. 7, no. 1, pp. 1–26, 1979.

[13] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 1321–1330.

[14] A. Fisher, C. Rudin, and F. Dominici, "All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously," *J. Mach. Learn. Res.*, vol. 20, no. 177, pp. 1–81, 2019.

[15] C. J. L. Murray *et al.*, "Population Health Metrics Research Consortium gold standard verbal autopsy validation study: Design, implementation, and development of analysis datasets," *Popul. Health Metr.*, vol. 9, Art. no. 27, 2011.

[16] A. Jacovi and Y. Goldberg, "Towards faithfully interpretable NLP systems: How should we define and evaluate faithfulness?" in *Proc. 58th Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2020, pp. 4198–4205.

[17] M. Turpin, J. Michael, E. Perez, and S. R. Bowman, "Language models don't always say what they think: Unfaithful explanations in chain-of-thought prompting," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2023.

[18] J. Li, W. Monroe, and D. Jurafsky, "Understanding neural networks through representation erasure," arXiv:1612.08220, 2016.

[19] J. DeYoung *et al.*, "ERASER: A benchmark to evaluate rationalized NLP models," in *Proc. 58th Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2020, pp. 4443–4458.

[20] A. Chaturvedi, S. Bhar, S. Saha, U. Garain, and N. Asher, "Analyzing semantic faithfulness of language models via input intervention on question answering," *Comput. Linguist.*, vol. 50, no. 1, 2024.

[21] P. Atanasova, O.-M. Camburu, C. Lioma, T. Lukasiewicz, J. G. Simonsen, and I. Augenstein, "Faithfulness tests for natural language explanations," in *Proc. 61st Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2023.

[22] T. Lanham *et al.*, "Measuring faithfulness in chain-of-thought reasoning," arXiv:2307.13702, 2023.

[23] A. Madsen, S. Chandar, and S. Reddy, "Are self-explanations from large language models faithful?" in *Findings Assoc. Comput. Linguist.: ACL 2024*, 2024.

[24] K. Matton, R. O. Ness, J. Guttag, and E. Kıcıman, "Walk the talk? Measuring the faithfulness of large language model explanations," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2025.

[25] S. Hooker, D. Erhan, P.-J. Kindermans, and B. Kim, "A benchmark for interpretability methods in deep neural networks," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019.

[26] N. Y. Siegel, O.-M. Camburu, N. Heess, and M. Perez-Ortiz, "The probabilities also matter: A more faithful metric for faithfulness of free-text explanations in large language models," in *Proc. 62nd Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2024.

[27] M. W. Craven and J. W. Shavlik, "Extracting tree-structured representations of trained networks," in *Proc. Adv. Neural Inf. Process. Syst. (NIPS)*, 1996, pp. 24–30.

[28] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 4878–4887.

[29] L. I. Kuncheva and C. J. Whitaker, "Measures of diversity in classifier ensembles and their relationship with the ensemble accuracy," *Mach. Learn.*, vol. 51, no. 2, pp. 181–207, 2003.

[30] J. Cohen, "A coefficient of agreement for nominal scales," *Educ. Psychol. Meas.*, vol. 20, no. 1, pp. 37–46, 1960.

[31] L. Parcalabescu and A. Frank, "On measuring faithfulness or self-consistency of natural language explanations," in *Proc. 62nd Annu. Meeting Assoc. Comput. Linguist. (ACL)*, 2024.

PDFs of [1]–[7], [14], [16]–[26] and [31] are in `Capstone/Papers`.

## Appendix: fixed before Phases C and D

**Status:** drafted 2026-11-21, for approval. Drafted from the stored outer-fold answers of
P6.2.1 Gemma 4 v1 and P3.2 Claude (the checks are quoted below). No model call has been made and
the holdout was not read. Once approved, the code that applies these rules is committed and its
hash recorded here before any call.

### A.1 Sentence splitter

- The narrative is the text the run sent.
- It is split after ".", "!", "?" or ";" followed by a space. Each piece is trimmed; empty pieces
  are dropped. A piece of fewer than 3 words is joined to the sentence before it. Redaction
  marks such as "[HOSPITAL]" stay as words.
- Outer-fold narratives have a median of 6 sentences (mean 6.7).
- After a deletion, the remaining sentences are joined in their original order with one space.
  If every sentence is deleted, the narrative is given as the run gives a case with no narrative.

### A.2 Matching a rationale to sentences and answers

- **Words.** Lowercase alphabetic words of 3 or more letters. A fixed stop list is removed:
  function words, and words that name the person, the setting or the reasoning rather than a
  finding (for example deceased, patient, hospital, doctor, told, died, cause, suggests,
  points, consistent, history, known). One suffix is stripped from a fixed list (-ations,
  -ation, -ings, -ing, -edly, -ed, -ies, -es, -s, -ly, -ness, -ment, -ive, -al, -ic, -ous)
  when at least 4 letters remain.
- **A narrative sentence is cited** when it shares at least one word, so reduced, with the
  rationale.
- **An answer is cited** when its line is a "yes" answer ("…: yes") and shares at least one word
  with the rationale. Deleting an answer removes its line and the lines right after it that
  describe the same finding (lines that begin "the …", for example "the fever lasted 8.8 days or
  less"). "No" and "not known" answers are never deleted, so a deletion never states a new
  answer.
- **How often it matches** (P6.2.1, outer folds): at least one cited sentence in 73% of cases
  (3,307 of 4,519), 25% of all sentences; at least one cited "yes" answer in 89% of cases
  (4,015), a median of 2 of 13.
- **Known weakness.** A word-level rule misses paraphrase ("uterine rupture" for "the womb had
  ruptured") and can match a word used in another sense. It is chosen because it is fixed,
  transparent and the same for every case. Cases with nothing cited are counted and left out of
  conditions 1 and 2 (M9).

### A.3 Random controls

- For each case and each of conditions 1 and 2, the same number of uncited sentences (or uncited
  "yes" answers) is deleted at random. The seed is the first 8 hexadecimal digits of
  SHA-256 of "<record id>|<condition>".
- If fewer uncited items exist than cited ones, every uncited item is deleted and the shortfall
  recorded; if none exist, the control is missing for that case and counted.

### A.4 Samples

- **Rescued case** (M9a): an outer-fold case P6.1.4 gets right, P3 gets wrong, and whose
  P6.2.1 top cause is P6.1.4's answer. 425 of the 589 rescued cases qualify.
- **M9a, outer folds:** 100 rescued cases drawn without replacement from the qualifying record
  ids in sorted order with NumPy's `default_rng(0)`; 100 cases drawn the same way with
  `default_rng(1)` from the other outer-fold cases. Pilot: the first 10 of each draw.
- **M9a, holdout** (Phase F): 100 holdout cases with `default_rng(2)` over the sorted holdout
  record ids, which the fold file lists without any outcome.
- **M9b:** 200 outer-fold cases with `default_rng(3)`. Pilot: the first 20.
- Each draw is written to the records folder, and its hash recorded, before any call.

### A.5 How each call is made

- The stored run's model revision, prompt file and hash, answer schema, decoding, verbalisation
  rule (V3 in every fit of both runs), answer parser and retry rule. The hosted model also keeps
  the run's effort level and batch mode.
- The answers are cached under their own key, so they never mix with the run's answers.
- Condition 4 sends the unchanged message. A served model at the pinned decoding may return the
  same reply every time; that is reported as it is.
