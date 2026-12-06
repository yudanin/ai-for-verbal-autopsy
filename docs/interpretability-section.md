# Interpretability

*Draft for the final paper, 2026-11-21. Markdown for editing; to be converted to LaTeX for
Overleaf. Citations are BibTeX keys: `[@key]`; the keys already in the paper's `references.bib`
are reused, and the others are listed at the end. Figures are generated from the analysis
outputs by `scripts/interp_figures.py`. Results are from the outer folds, with their replication
on the holdout in Section 4.7.*

This section asks why the pipelines score as they do: where fusion's gain over the
questionnaire classifier comes from, what each component's answer depends on, and when a
prediction can be trusted. The analysis plan was fixed before any of it was run, and it reads
only the stored predictions of the pipelines the hypotheses use, apart from one intervention test
(Section 3.3).

## 1. Questions

1. **Why does learned fusion beat P3, and why does prompted fusion not?** P6.1.4 is 6.5 points of
   agreement above P3, and P6.2.1 is 2.5 points below it. Which causes and which cases make up
   each difference, and how much of P6.1.4's gain is only a better calibration of P3's own
   probabilities rather than new information from the narrative?
2. **What does each component's answer depend on?** For P3, which questions; for the language
   models, which parts of the narrative and of the coded answers.
3. **How does P6.1.4's combiner use its three inputs?**
4. **In the cases P6.1.4 gets right and P3 gets wrong, what did the narrative input's answer
   depend on?**
5. **Where is a fusion no better than its parts?**
6. **When can a prediction be trusted?**

Table I1 links them to the paper's research questions. This section is the answer to RQ2, which
the earlier sections leave to a descriptive analysis, and it explains the results behind RQ1,
RQ3 and RQ4.

**Table I1.** Interpretability questions and the paper's research questions.

| Research question | Questions here | Main methods |
|---|---|---|
| RQ1: does the narrative improve agreement? (H1, H4) | 1, 3, 5 | Gain decomposition, recalibration against information, what the combiner keeps and drops, prompted fusion's loss |
| RQ2: which parts of the narrative drive any improvement? | 2, 4 | Deletion test |
| RQ3: which causes gain most? (H2, H3) | 1 | Gain decomposition by cause, gain by cause group |
| RQ4: better agreement without losing CSMF accuracy? (H1, H5) | 1 | Gain decomposition and recalibration, for CSMF accuracy |
| The abstention rule (Section 3.1) | 6 | Referral curve |

## 2. Scope

### 2.1 Data

PHMRC adult data, 34 causes. The analysis runs in two stages with the same code and settings:
first on the pooled outer-fold predictions the hypotheses were decided on (4,519 cases, each
scored by a model that did not train on it), then on the holdout (1,131 cases, scored by the
final models), which is opened once, together with the holdout validation of H1–H5. Before the
holdout is opened, the plan, the code and the outer-fold results are committed, and the criteria
for calling a holdout result consistent with the outer-fold one are fixed. Sections 4.1 to 4.6
report the outer-fold stage, and Section 4.7 its replication on the holdout.

### 2.2 Pipelines in scope

Only the pipelines that H1–H5 use (Table 2 describes each):

| Pipeline | Role |
|---|---|
| P3 | The comparator, picked in every outer fold; an input to P6.1.4 |
| P6.1.4 | Learned fusion of P3, P4.2 and P6.2.1; H1's supported pipeline and the one H2–H4 test |
| P6.2.1 (Gemma 4, prompt v1) | Prompted fusion; H1's ruled-out pipeline; an input to P6.1.4 |
| P4.2 | Gemma 4 fine-tuned on the narrative; an input to P6.1.4 |
| P6.1.0-trained | H4's control: the same combiner search as P6.1.4, over P3 alone |
| P1, P2, P3.2 (four models) | The rest of the comparator pool, never picked |

## 3. Methods

### 3.1 Approach, and why not SHAP

SHAP [@lundberg2017] explains one prediction by dividing the difference between the model's
output for that case and its average output among the inputs, using Shapley values. To compute
the division it replaces inputs with values taken from other cases and records how the output
changes. LIME and other post-hoc attribution methods probe a fitted model in the same way. We
do not use them, for five reasons:

1. **They describe behaviour, not mechanism.** An attribution reports which inputs move a fitted
   model's output on our data. For a language model read as a black box, this finds what goes
   together with the answer in our cases, with no evidence that the model uses those inputs to
   decide, or that the same inputs would come out on another fit or data set. Rudin argues that
   in high-stakes uses post-hoc explanations of black boxes can mislead [@rudin2019].
2. **Correlated inputs make the division arbitrary.** When two inputs carry the same information,
   how the credit is divided between them is a convention of the method, not a property of the
   model [@kumar2020]. Verbal autopsy answers are strongly correlated through symptom clusters and
   skip logic.
3. **The probed inputs do not occur.** Replacing an input with another case's value makes
   combinations no real case has; the model's response to them says little about real cases
   [@hooker2021]. Masking words in a narrative makes text unlike any narrative.
4. **They can be gamed.** A model can show harmless-looking attributions while relying on
   something else [@slack2020].
5. **They need the fitted models.** The harness stored predictions, not P3's or the combiners'
   fitted models, and P4.2's weights were not kept; for a prompted model, SHAP would need
   thousands of calls per case.

In verbal autopsy work, Chu used SHAP for models of how much information a questionnaire
carries, not for cause assignment [@chu2025]; Chen et al. used no feature attribution
[@chen2025lava]; Mapundu et al. applied LIME to narratives [@mapundu2023].

Instead, the analysis uses, in order of preference: exact decompositions of the stored
predictions, which treat each fusion input as one unit and whose terms add up to the difference
being explained; interventions on realistic inputs, against controls, for the language models;
the combiner's own weights, read directly; and descriptions labelled as such, never offered as the
reason for a prediction (Appendix I).

**Uncertainty.** Every difference has a 95% interval from a paired bootstrap over cases (10,000
resamples, seed 0, cases sorted by record identifier, as for H1–H5) [@efron1979]. The intervals
are descriptive; no hypothesis is tested. A per-cause figure describes these models on PHMRC and
is not a clinical claim.

### 3.2 Decompositions of the stored predictions

**Gain decomposition against P3** (questions 1 and 3). The difference in agreement between a
pipeline and P3 is split exactly by cause: cause *c* contributes (cases with cause *c* ÷ *N*) ×
(the pipeline's sensitivity for *c* − P3's sensitivity for *c*), and the terms add up to the
whole difference. CSMF accuracy [@murray2011metrics] is split the same way: each cause contributes
the fall in its |predicted share − true share|, divided by the formula's denominator, computed
for each of the 500 random cause mixes and averaged. Cases P3 got wrong and the pipeline got
right are *rescued*, the reverse *lost*; rescued minus lost, divided by *N*, is the agreement
difference. For P6.1.4, each flip is labelled by which input's top cause the fusion gave. *Why:*
the split is exact, needs no fitted model and makes no assumption about how inputs interact,
which is where an attribution's division is arbitrary.

**Recalibration against information** (questions 1 and 5). A combiner can gain by reshaping P3's
probabilities, which needs no narrative, or by using what the narrative inputs add.
P6.1.0-trained runs the same combiner search as P6.1.4 over P3 alone, so (P6.1.0-trained − P3)
is the part from recalibration and (P6.1.4 − P6.1.0-trained) the part from the narrative inputs,
for agreement, resampled CSMF accuracy and ECE [@guo2017]. *Why:* without new runs, only a
control with the same combiner search and no narrative separates the two, and H4's control is
exactly that.

**Gain by group** (question 1). The agreement difference against P3 within fixed groups: narrative
length in fifths (Chen et al. report accuracy by narrative length [@chen2025lava]), site, P3's
top probability in fifths, and the cause groups of Chu's Level 3 [@chu2025]. *Why:* a gain averaged
over all cases can hide where it sits; the groups were fixed in advance so that no search for a
striking subgroup takes place.

**What P6.1.4 keeps, creates and drops** (questions 5 and 3). Every case falls in one of four
groups by whether at least one input got it right and whether the fusion did: *selected*,
*dropped*, *created*, *none*. The oracle rate, the share at least one input gets right, is a
ceiling that needs knowing which input is right. For each pair of inputs, the share both get wrong
and the share exactly one gets right describe how differently they err [@kuncheva2003]. *Why:* a
fusion that beats each input overall can still drop correct answers its inputs had.

**Why prompted fusion falls below P3** (questions 1 and 5). P6.2.1 − P3 = (P3.2 Gemma 4 − P3) +
(P6.2.1 − P3.2 Gemma 4): the same language model reading the questionnaire alone, against P3, and
what adding the narrative gives inside the language model. P3.2 uses a different prompt, so the
deletion test's no-narrative condition gives a clean version on a sample (Section 3.3).

### 3.3 Deletion test

(Questions 2 and 4.) Every answer of the prompted pipelines comes with a one-sentence rationale.
A rationale is not evidence of how the model decided [@turpin2023]; whether the answer depends on
what the rationale cites can be tested by changing the input and asking again [@jacovi2020].
Erasing parts of the input is an established test [@li2016; @deyoung2020; @chaturvedi2024], and it
has been applied to language models' own explanations [@atanasova2023; @lanham2023; @madsen2024;
@matton2025]. We found no verbal autopsy study that uses it.

Each sampled case is asked again with the stored run's model revision, prompt, verbalisation
rule, decoding and answer parser, under these conditions: (1) the narrative sentences the stored
rationale cites, deleted; (2) the "yes" answers it cites, deleted with the lines that describe
them; (3) for each of 1 and 2, the same number of other sentences or answers deleted at random;
(4) the unchanged prompt asked again; (5) the whole narrative deleted. Conditions 3 and 4 control
for removing any text [@hooker2019] and for the model's own variation. Measured: the share of
cases whose top cause changes from the run's answer, and the change in the probability of the
true cause, since the top cause alone hides smaller shifts [@siegel2024]. A sentence or answer is
*cited* when it shares a content word with the rationale (a fixed rule: function words and words
such as "patient" or "hospital" removed, one suffix stripped); the rule misses paraphrase.

- **P6.2.1 (Gemma 4):** 200 outer-fold cases, half drawn from the 425 rescued cases in which
  P6.2.1 gave the fusion's answer, half at random; 1,043 calls on the run's own server version.
- **P3.2 (Claude Opus 5.5):** 200 random outer-fold cases, conditions 2 to 4 (it reads no
  narrative); 590 calls.

### 3.4 Referral curve

(Question 6.) Cases are sorted by the pipeline's top probability; for each share *x* from 0% to
50%, the least confident *x* go to a physician and agreement is computed on the rest
[@geifman2017]. Each curve marks where the abstention rule (top probability below 0.4) falls.
*Why:* it answers the physicians' question, when to trust an answer, using only each pipeline's
own confidence.

## 4. Results

### 4.1 Why learned fusion beats P3, and prompted fusion does not (question 1)

P6.1.4 is 6.5 points of agreement above P3 (95% interval +5.2 to +7.8) and 4.84 points above it in
resampled CSMF accuracy (+4.32 to +5.32). P6.2.1 is 2.5 points below P3 (−4.0 to −0.9) and 2.71
above it in CSMF accuracy (+1.69 to +3.57).

**P6.1.4's gain is new information, not recalibration** (Table I2). Of the 6.5 points of
agreement, the narrative inputs bring 6.8 (+5.6 to +8.1); recalibrating P3 alone brings −0.3
(−1.1 to +0.5). In CSMF accuracy recalibration brings 1.40 points and the narrative inputs 3.44.
In calibration the order is reversed: recalibration improves ECE by 4.79 points, and the narrative
inputs by 1.28 (−0.26 to +2.59), in line with H4's inconclusive result.

**Table I2.** P6.1.4's difference from P3, split into recalibration and information (points;
ECE: positive means better calibrated).

| Part | Agreement | CSMF accuracy (resampled) | ECE improvement |
|---|---|---|---|
| Recalibration (P6.1.0-trained − P3) | −0.3 (−1.1 to +0.5) | +1.40 (+1.06 to +1.71) | +4.79 (+3.29 to +5.82) |
| Information (P6.1.4 − P6.1.0-trained) | +6.8 (+5.6 to +8.1) | +3.44 (+2.91 to +3.95) | +1.28 (−0.26 to +2.59) |
| Total (P6.1.4 − P3) | +6.5 (+5.2 to +7.8) | +4.84 (+4.32 to +5.32) | +6.07 (+4.16 to +7.37) |

**By cause** (Figure I1). P6.1.4's largest contributions come from Other non-communicable diseases (+1.95 points), renal
failure (+1.31), other infectious diseases (+0.64) and colorectal cancer (+0.46); 13 causes
contribute more than zero. Two contribute less: diabetes (−0.69; sensitivity 0.55 against P3's
0.68) and fires. P6.1.4 rescues 589 cases and loses 294 (net 295).

**Figure I1** (`figures/interp_cause_contributions.pdf`). Each cause's contribution to the
agreement difference from P3, in points, with 95% intervals; the contributions add up to the
difference in the panel title. Causes in order of their contribution to P6.1.4's gain; the number
of cases of each cause in brackets. Bars: pooled outer folds, 4,519 cases. Diamonds: the holdout
estimate (1,131 cases; per-cause holdout figures are descriptive).

**By group** (Table I3). The gain grows with the length of the narrative, from +1.8 points in the
shortest fifth to +16.0 in the longest, and it is largest where P3 is least sure: +15.4 in P3's
least confident fifth, +0.8 in its most confident. By site it ranges from +1.6 (Dar es Salaam) to
+17.9 (Bohol). By cause group it is largest for non-communicable causes (+8.9) and other
infections (+7.7), and near zero for HIV and TB (+0.5) and maternal causes (−1.1).

**Table I3.** Agreement difference from P3 by group (points).

| Group | Cases | P6.1.4 − P3 | P6.2.1 − P3 |
|---|---|---|---|
| Narrative words, shortest fifth (4–23) | 879 | +1.8 | −9.8 |
| Narrative words, longest fifth (128–462) | 905 | +16.0 | +6.1 |
| P3's top probability, lowest fifth | 904 | +15.4 | +7.9 |
| P3's top probability, highest fifth | 904 | +0.8 | −7.1 |
| Non-communicable causes | 2,499 | +8.9 | −1.3 |
| Injuries | 694 | +3.0 | −7.6 |
| Maternal conditions | 281 | −1.1 | −9.6 |

**P6.2.1** loses where P3 is sure and the narrative is short: −9.8 points in the shortest fifth
and −7.1 to −8.4 in P3's two most confident fifths. Its largest losses by cause are diabetes
(−2.72 points; sensitivity 0.17 against P3's 0.68), pneumonia (−0.93) and falls (−0.80).

### 4.2 What each component depends on (question 2)

**P3** (Appendix I, M7). Thirteen questions are among the 20 most important in all five folds.
The four that matter most are diagnoses reported before the final illness: AIDS (agreement falls
by 4.2 points when the question is shuffled), diabetes (3.2), cancer (3.2) and heart disease (2.7);
the next is a road traffic injury (2.6).

**The language models** (Table I4). For Gemma 4 (P6.2.1), deleting the narrative sentences its
rationale cites changes the top cause in 61% of cases, against 11% for the same number of other
sentences and 13% for the unchanged prompt asked again: 49 points more than the random control
(+40 to +58). For Claude (P3.2), deleting the "yes" answers its rationale cites changes the top
cause in 70% of cases, against 21% for other answers and 6% for asking again: 47 points more
(+37 to +57). In both, each model's rationale points to the parts of its input that its answer
depends on. A linear surrogate of Claude's P3.2 answers on the coded answers picks Claude's cause
in 74.9% of held-out cases (Appendix I, M10).

**Table I4.** Deletion test: share of cases whose top cause changed from the run's answer.

| Condition | P6.2.1 (Gemma 4), all 200 | P6.2.1, 100 rescued | P3.2 (Claude), 200 |
|---|---|---|---|
| Cited narrative sentences deleted | 61% (54–68) | 71% (61–80) | – |
| Same number of other sentences | 11% (6–16) | 11% (5–18) | – |
| Cited "yes" answers deleted | 31% (24–38) | 16% (9–25) | 70% (64–76) |
| Same number of other answers | 20% (14–27) | 16% (9–25) | 21% (15–27) |
| Unchanged prompt asked again | 13% (8–18) | 12% (6–19) | 6% (3–10) |
| Whole narrative deleted | 68% (62–74) | 81% (73–88) | – |

### 4.3 How P6.1.4's combiner uses its inputs (question 3)

The selection rule chose a logistic combiner in four outer folds and XGBoost in one; refitted from
the stored inputs, all five reproduce the stored probabilities exactly (Appendix I, M5). In the
logistic folds the inputs carry similar shares of the coefficients (P3 about 37%, P6.2.1 36%, P4.2
27%), and every input's belief in a cause raises the fusion's score for that cause, for all 34
causes. When two inputs agree against the third, the fusion follows the two in 79% to 89% of
cases; when all three differ, it follows P3 in 37%, P6.2.1 in 24%, P4.2 in 19% and none of them in
20% (Appendix I, M4).

### 4.4 What the narrative input relied on in the rescued cases (question 4)

In the 100 rescued cases of the deletion test, deleting the narrative sentences P6.2.1's rationale
cites (a median of 2 of 8) changes its answer in 71% of cases and lowers the true cause's
probability by 0.49 (0.43 to 0.55), almost as much as deleting the whole narrative (81%; 0.54).
Deleting other sentences changes 11% (0.04), and deleting the "yes" answers the rationale cites
changes no more than asking again (16% and 12%). **In the cases fusion rescued, P6.2.1's answer
rested on the few narrative sentences its rationale names, not on the questionnaire.**

Among the words over-represented in the rescued narratives, against all cases of the same cause
(Appendix I, M8), are "doctor" and "told" (acute myocardial infarction), "liver" (cirrhosis),
"kidney" and "dialysis" (renal failure), "pneumonia" (pneumonia) and "leukemia"
(leukemia/lymphomas).

### 4.5 Where a fusion is no better than its parts (question 5)

**What P6.1.4 drops.** In 14.2% of cases (13.2 to 15.3) at least one input was right and the
fusion was wrong; in 1.3% no input was right and the fusion was. At least one input is right in
68.1% of cases, 12.9 points above the fusion. Pair by pair, the inputs are wrong together in 38.0%
to 42.2% of cases, and exactly one is right in 28.9% to 33.7%, which is what leaves the combiner
something to gain from an input as weak alone as P4.2 (0.404).

**Recalibration alone.** P6.1.0-trained is 0.3 points below P3 in agreement but 1.40 points above
it in CSMF accuracy: it reshapes P3's cause shares without picking better causes.

**Why prompted fusion falls below P3** (Table I5). Gemma 4 reading the questionnaire alone is 18.8
points below P3, and adding the narrative inside the same model gives 16.3 back. The deletion
test's no-narrative condition, on its 100 random cases with P6.2.1's own prompt, gives the same
picture: agreement 0.56 with the narrative, 0.34 without it, against P3's 0.47. Learned fusion
keeps P3's reading of the questionnaire and adds the narrative to it; prompted fusion asks one
language model to do both, and it reads the questionnaire worse than P3.

**Table I5.** P6.2.1 − P3, split into reading the questionnaire and adding the narrative
(agreement, points).

| Part | From stored predictions (4,519 cases) | Deletion test, random half (100 cases) |
|---|---|---|
| Reading the questionnaire (Gemma 4 without narrative − P3) | −18.8 (−20.3 to −17.3) | −13 (−23 to −3) |
| Adding the narrative (P6.2.1 − Gemma 4 without narrative) | +16.3 (+14.8 to +17.8) | +22 (+12 to +33) |

### 4.6 When a prediction can be trusted (question 6)

Sending the least
confident 20% of cases to a physician raises agreement on the rest from 0.487 to 0.555 for P3,
from 0.552 to 0.631 for P6.1.4 and from 0.462 to 0.539 for P6.2.1. The abstention rule (top
probability below 0.4) would refer 62% of P3's cases (agreement 0.742 on the rest), 39% of
P6.1.4's (0.713) and 9% of P6.2.1's (0.502): the prompted pipeline is confident where it is wrong.

**Figure I2** (`figures/interp_referral_curves.pdf`). Agreement on the cases kept when the least
confident share of cases goes to a physician, with 95% bands, for 0% to 50% referred. Open
circles: where the abstention rule (top probability below 0.4) falls; for P3 it refers 62% of
cases, beyond the curves. Left: pooled outer folds, 4,519 cases. Right: the holdout, 1,131
cases.

### 4.7 Replication on the holdout

After the outer-fold results were written and committed, every method was run once on the holdout
(1,131 cases, scored by the final models), with the same code and settings. Fitted models the
store did not keep (P3's final model and the final combiners) were refitted exactly as the runs
fitted them; all reproduce the stored holdout predictions exactly. The criteria for calling a
holdout result consistent with the outer-fold one were fixed before the holdout was opened.

**22 of 26 criteria are consistent** (Table I6). P6.1.4 beats P3 by 4.3 points of agreement
(+1.9 to +6.7), and the narrative inputs still carry the gain (+4.0; +1.6 to +6.5). The holdout
confirms the direction of H1, not its margin: at H1's 97.5% level the difference is +1.6 to +7.2
points, so the estimate is above the 3-point margin but the lower bound is not, and judged on the
holdout alone the verdict would be inconclusive. H1 is decided on the outer folds; the holdout
decides nothing. The gain sits
in the same places: it grows with narrative length (−3.5 points in the shortest fifth, +11.4 in
the longest) and is largest where P3 is least sure (+13.3). The combiner follows the same input as
on the folds in every disagreement pattern; P3 leans on the same questions (12 of the 13
fold-stable questions are in the final model's top 20); and deleting the narrative sentences
P6.2.1's rationale cites changes its answer more often than deleting other sentences (+24 points;
+10 to +37).

**Four are not.** P6.1.4's CSMF gain is smaller (+3.47 against +4.84 points), and on the holdout
it comes mostly from recalibration (+3.09) rather than from the narrative inputs (+0.39; −1.05 to
+1.74). P6.2.1 falls further below P3 (−5.9 against −2.5 points), and its referral curve lies
below its outer-fold band accordingly. The recalibration part of the agreement gain changes sign
(−0.3 to +0.4); both values are near zero, and this criterion was noted as fragile before the
holdout was opened.

**Table I6.** Replication on the holdout: selected criteria (all 26 in the supplementary material).

| Criterion | Outer folds | Holdout | Verdict |
|---|---|---|---|
| P6.1.4 − P3, agreement | +6.5 (+5.2 to +7.8) | +4.3 (+1.9 to +6.7) | consistent |
| P6.1.4 − P3, CSMF accuracy | +4.84 (+4.32 to +5.32) | +3.47 (+2.58 to +4.31) | not consistent |
| Narrative part of the agreement gain | +6.8 (+5.6 to +8.1) | +4.0 (+1.6 to +6.5) | consistent |
| Recalibration part, same sign | −0.3 (−1.1 to +0.5) | +0.4 (−1.4 to +2.0) | not consistent |
| P6.2.1 − P3, agreement | −2.5 (−4.0 to −0.9) | −5.9 (−9.0 to −2.9) | not consistent |
| Prompted fusion: reading the questionnaire / adding the narrative | −18.8 / +16.3 | −22.7 / +16.8 | consistent |
| Deletion test: cited minus random sentences | +37 (+23 to +52) | +24 (+10 to +37) | consistent |
| Fold-stable P3 questions in the holdout top 20 | 13 | 12 | consistent |
| Oracle rate | 68.1% | 67.6% | consistent |
| Referral curve inside the outer-fold band: P3 / P6.1.4 / P6.2.1 | – | yes / yes / no | 2 of 3 |

## 5. Discussion and limitations

**What the answers mean for the research questions.** For RQ1, the narrative's contribution to
learned fusion is real information, not a side effect of training a combiner: recalibrating the
questionnaire classifier alone gains nothing in agreement. For RQ2, in the cases fusion rescued,
the gain rests on a few narrative sentences, and in the examples we read these are often sentences
in which the family repeats a diagnosis or test result from a doctor, or states the event that
caused the death; the over-represented words point the same way. This reading is informal: it was
not coded. For RQ3, the gain is concentrated in non-communicable causes, where H2 found it, and in
long narratives. For RQ4, fusion keeps CSMF accuracy above the questionnaire classifier's on both
stages, but where that gain comes from is less settled: on the outer folds mostly from the
narrative inputs, on the holdout mostly from recalibration. The narrative's contribution to
agreement replicates; its contribution to CSMF accuracy beyond recalibration does not.

**Learned and prompted fusion.** The two fusions read the same inputs. The learned one keeps the
questionnaire classifier's answer and adds what the narrative contributes; the prompted one hands
both inputs to one language model, which reads the questionnaire far worse than the classifier
does, and the narrative does not make up the difference. This explains the H1 result for P6.2.1
and supports the design choice of learned fusion for the tool.

**Diagnoses reported from earlier care.** The questionnaire classifier leans most on questions
about diagnoses made before the final illness, and fusion's rescued cases rest on narrative
sentences that often report a diagnosis. PHMRC deaths occurred in health facilities, so families
had contact with clinicians; for deaths outside facilities, the intended use of verbal autopsy, the
narrative may hold fewer such statements and the gain may be smaller. This adds weight to the
paper's caution about the `word_*` columns and to the limitation on hospital deaths.

**Rationales.** Studies of language models' explanations often find them unfaithful
[@turpin2023; @matton2025]. Here, deleting what the rationale cites changes the answer far more
than deleting other parts of the same size, for both models. This is evidence that the rationales
point to what the answers depend on in these inputs, not that they describe the model's reasoning;
a deletion result can also reflect the model's consistency with its own rationale rather than the
rationale's faithfulness [@parcalabescu2024].

**Limitations.**
- PHMRC only, and hospital deaths; nothing here describes community deaths or the partner's data.
- The outer-fold stage describes the fold models and the holdout stage the final models. The
  holdout has 1,131 cases, so its per-cause figures are descriptive; asking the same question again
  changed 21% of Gemma's answers on the holdout sample, against 13% on the folds.
- The figures are descriptive, and many are reported; with 34 causes, about two per-cause
  intervals will exclude zero by chance alone.
- The deletion test shows what an answer depends on in realistic inputs, not the mechanism inside
  the model. The matching rule misses paraphrase, so cited sets can be incomplete. Asking the same
  question again changes 13% of Gemma's answers and 6% of Claude's at the runs' own settings; every
  effect is read against that.
- Half of the Gemma deletion sample are rescued cases, by design; the random half is the
  representative one.
- P4.2's weights were not kept, so P4.2 is analysed only through its outputs.
- Component analyses do not add up to an explanation of the fusion: the combiner reweights its
  inputs case by case.

## Appendix I. Other methods and results

**M1, pipeline profile.** For every pipeline in scope: McFadden's pseudo-R² [@mcfadden1974] against
the cause shares its model trained on, with both sides smoothed; per-cause sensitivity and
precision. Pseudo-R²: P6.1.4 0.500, P3 0.434, P6.1.0-trained 0.420, P4.2 0.312; the prompted
pipelines are below zero (P6.2.1 −0.077, P3.2 Claude −0.047), because they give the true cause a
probability of zero in many cases (1,202 of 4,519 for P6.2.1).

**M4, which input the combiner follows.** On the cases where P6.1.4's inputs do not all agree, how
often the fusion's answer is each input's, and how often it is right then.

| Pattern | Cases | Follows | Share | Fusion right |
|---|---|---|---|---|
| All three differ | 1,359 | P3 / P6.2.1 / P4.2 / none | 37% / 24% / 19% / 20% | 37% / 38% / 34% / 16% |
| P3 alone | 615 | P4.2 and P6.2.1 / P3 | 79% / 16% | 55% / 50% |
| P4.2 alone | 840 | P3 and P6.2.1 / P4.2 | 89% / 6% | 60% / 31% |
| P6.2.1 alone | 484 | P3 and P4.2 / P6.2.1 | 79% / 16% | 56% / 41% |

**M5, combiner internals.** Each fold's combiner refitted from the stored inputs with the stored
settings and seed, accepted only if it reproduces the stored probabilities (all five did, exactly),
then read: each input's own-cause coefficient and coefficient share (logistic), each input's share
of the total gain (XGBoost: P3 49%, P6.2.1 30%, P4.2 21%).

**M7, P3's question importance with fold stability.** The stored grouped permutation importance
[@breiman2001; @fisher2019], measured on each fold's test cases: all columns of a question shuffled
together. The 13 questions in the top 20 of all five folds: AIDS, diabetes, cancer and heart disease
before the final illness; road traffic injury; TB; paralysis; age; fall; burn; drowning; sex; yellow
eyes. A shuffle has the same weakness as attribution probing [@hooker2021], so this is a
description only.

**M8, words in the rescued narratives.** PHMRC's stemmed word indicators (`word_*`, used by no
pipeline): for each cause with at least 10 rescued cases (15 causes), each word's share in the
rescued narratives against its share in all cases of that cause. A description of the rescued
narratives, not evidence that a model used the words.

**M10, global surrogate for P3.2 Claude.** A ridge multinomial regression on the coded answers,
fitted to Claude's stored answers and cross-fitted over the outer folds [@craven1996]: fidelity
74.9% (73.7 to 76.2). The surrogate agrees with the reference cause in 39.5% of cases (Claude
41.4%).

## Citation keys

Already in `references.bib`: `chen2025lava`, `chu2025`, `murray2011metrics`, `guo2017`,
`efron1979`. New (full IEEE entries in docs/interpretability-plan.md, References):

| Key | Reference |
|---|---|
| lundberg2017 | Lundberg and Lee, NeurIPS 2017 (SHAP) |
| rudin2019 | Rudin, Nature Mach. Intell. 2019 |
| kumar2020 | Kumar et al., ICML 2020 |
| hooker2021 | Hooker, Mentch and Zhou, Statist. Comput. 2021 |
| slack2020 | Slack et al., AIES 2020 |
| mapundu2023 | Mapundu et al., Mach. Learn. Knowl. Extr. 2023 |
| kuncheva2003 | Kuncheva and Whitaker, Mach. Learn. 2003 |
| turpin2023 | Turpin et al., NeurIPS 2023 |
| jacovi2020 | Jacovi and Goldberg, ACL 2020 |
| li2016 | Li, Monroe and Jurafsky, arXiv 2016 |
| deyoung2020 | DeYoung et al., ACL 2020 (ERASER) |
| chaturvedi2024 | Chaturvedi et al., Comput. Linguist. 2024 |
| atanasova2023 | Atanasova et al., ACL 2023 |
| lanham2023 | Lanham et al., arXiv 2023 |
| madsen2024 | Madsen, Chandar and Reddy, Findings ACL 2024 |
| matton2025 | Matton et al., ICLR 2025 |
| hooker2019 | Hooker et al., NeurIPS 2019 (ROAR) |
| siegel2024 | Siegel et al., ACL 2024 |
| geifman2017 | Geifman and El-Yaniv, NeurIPS 2017 |
| parcalabescu2024 | Parcalabescu and Frank, ACL 2024 |
| mcfadden1974 | McFadden, in Frontiers in Econometrics, 1974 |
| breiman2001 | Breiman, Mach. Learn. 2001 |
| fisher2019 | Fisher, Rudin and Dominici, JMLR 2019 |
| craven1996 | Craven and Shavlik, NIPS 1996 |
