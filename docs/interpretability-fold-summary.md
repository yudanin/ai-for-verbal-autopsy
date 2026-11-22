# Interpretability analysis: outer-fold results (summary for the freeze)

**Status:** draft, 2026-11-21. The written summary the freeze point needs
(docs/interpretability-plan.md §7.1). Aggregates only: no record id and no narrative text.

**What it covers.** Every method of the plan (M1 to M13) on the pooled outer folds of PHMRC: 4,519
cases, each scored by a model that did not train on it. The holdout was not read.

**Where the numbers are.** `runs/2026-09-27/interp/outer/` beside the result store, one JSON file
per method, each stamped with the commit that produced it: dab125a (M1–M4, M6–M8, M10–M13),
eec518f (M5), 09e1c61 (M9a), c2ab752 (M9b). The record lists (rescued cases, samples, M9 answers)
are in `records/` beside them. Every figure below is copied from those files. Intervals are 95%
paired-bootstrap intervals over cases (10,000 resamples, seed 0); all figures are descriptive.

## 1. Why learned fusion beats P3, and prompted fusion does not (question 1)

- **The differences** (M2). P6.1.4 is 6.5 points of agreement above P3 (+5.2 to +7.8) and 4.84
  points above it in resampled CSMF accuracy (+4.32 to +5.32). P6.2.1 is 2.5 points below P3
  (−4.0 to −0.9) and 2.71 points above it in resampled CSMF accuracy (+1.69 to +3.57).
- **P6.1.4's gain is information, not recalibration** (M3). Of the +6.5 points of agreement, the
  narrative inputs bring +6.8 (+5.6 to +8.1); recalibrating P3 alone (P6.1.0-trained) brings −0.3
  (−1.1 to +0.5). In resampled CSMF accuracy, recalibration brings +1.40 and the narrative inputs
  +3.44. In calibration, recalibration does most of the work: ECE improves by 4.79 points through
  recalibration and by 1.28 (−0.26 to +2.59) through the narrative inputs, which matches H4's
  inconclusive result.
- **Which causes** (M2). P6.1.4's largest contributions: Other non-communicable diseases (+1.95
  points), Renal failure (+1.31), Other infectious diseases (+0.64), Colorectal cancer (+0.46).
  13 causes have a contribution above zero; two have one below zero, Diabetes (−0.69; sensitivity
  0.55 against P3's 0.68) and Fires.
- **Flips** (M2). P6.1.4 rescues 589 cases P3 got wrong and loses 294 P3 got right (net 295). In
  the rescued cases its answer came from P6.2.1 alone in 157, from P4.2 alone in 104, from several
  inputs in 268, and from none in 60.
- **When it helps** (M6). The gain grows with the length of the narrative: +1.8 points in the
  shortest fifth, +16.0 in the longest. It is largest where P3 is least sure (+15.4 in P3's least
  confident fifth, +0.8 in its most confident). By site it ranges from +1.6 (Dar) to +17.9
  (Bohol). By cause group it is largest for non-communicable causes (+8.9) and other infections
  (+7.7), and near zero for HIV and TB (+0.5) and maternal causes (−1.1).
- **P6.2.1 loses where P3 is sure and the narrative is short** (M6): −9.8 points in the shortest
  fifth, −7.1 to −8.4 in P3's two most confident fifths. Its largest losses by cause are Diabetes
  (−2.72 points; sensitivity 0.17 against P3's 0.68), Pneumonia (−0.93) and Falls (−0.80).

## 2. What each component depends on (question 2)

- **P3** (M7). 13 questions are in the top 20 of all five folds. The five with the largest fall
  in agreement when shuffled are diagnoses reported before the final illness: AIDS (4.2 points),
  diabetes (3.2), cancer (3.2), heart disease (2.7), and a road traffic injury (2.6). The rest:
  TB, paralysis, age, falls, burns, drowning, sex and yellow eyes.
- **P6.2.1 Gemma 4** (M9a, 200 cases). Deleting the narrative sentences its rationale cites
  changes the top cause in 61% of cases (54 to 68); deleting the same number of other sentences in
  11% (6 to 16); asking the unchanged prompt again in 13% (8 to 18). Cited minus random: +49
  points (+40 to +58). Deleting the "yes" answers it cites changes the top cause in 31%, against
  20% for other answers (+11, +2 to +19).
- **P3.2 Claude** (M9b, 200 cases). Deleting the "yes" answers its rationale cites changes the top
  cause in 70% (64 to 76); other answers 21% (15 to 27); asking again 6% (3 to 10). Cited minus
  random: +47 points (+37 to +57). The true cause's probability falls by 0.15 (0.11 to 0.19).
- **A linear description of Claude's answers** (M10). A ridge surrogate on the coded answers picks
  Claude's cause on 74.9% of held-out cases (73.7 to 76.2).
- **In both tests the rationale points to what the answer depends on**: narrative sentences for
  Gemma, questionnaire answers for Claude.

## 3. How P6.1.4's combiner uses its inputs (question 3)

- **The combiners** (M1, M5). Logistic in outer folds 0, 2, 3 and 4, XGBoost in fold 1; all five
  refits reproduce the stored probabilities exactly. In the logistic folds the inputs carry
  similar shares of the coefficients (P3 about 37%, P6.2.1 36%, P4.2 27%); in the XGBoost fold P3
  carries 49% of the gain. Every input's own-cause coefficient is positive for all 34 causes in
  all four logistic folds.
- **When the inputs disagree** (M4). When two inputs agree against the third, the fusion follows
  the two in 79% to 89% of cases. When all three differ (1,359 cases), it follows P3 in 37%,
  P6.2.1 in 24% and P4.2 in 19%, and none of them in 20%.

## 4. What the narrative input relied on in the rescued cases (question 4)

- **M9a, rescued half** (100 cases P6.1.4 got right and P3 wrong, where P6.2.1 gave the fusion's
  answer). Deleting the cited narrative sentences (a median of 2 of 8) changes the top cause in 71%
  (61 to 80) and lowers the true cause's probability by 0.49 (0.43 to 0.55): almost as much as
  deleting the whole narrative (81%; 0.54). Other sentences: 11% and 0.04. Deleting the cited
  "yes" answers changes the answer no more often than asking again (16% and 12%; cited minus
  random +0, −10 to +10).
- **Answer:** in the rescued cases, P6.2.1's answer rested on the few narrative sentences its
  rationale names, not on the questionnaire.
- **The words** (M8, descriptive). In the rescued cases' narratives, words over-represented against
  all cases of the same cause include "doctor", "told" (acute myocardial infarction), "liver"
  (cirrhosis), "kidney", "dialysis" (renal failure), "pneumonia", "cough" (pneumonia) and
  "leukemia" (leukemia/lymphomas). Several name a diagnosis the family heard during care; the
  paper's caution about the `word_*` columns applies.

## 5. Where a fusion is no better than its parts (question 5)

- **What P6.1.4 drops** (M12). In 14.2% of cases (13.2 to 15.3) at least one input was right and
  the fusion was wrong; in 1.3% no input was right and the fusion was. The oracle rate (at least
  one input right) is 68.1% (66.8 to 69.5), 12.9 points above the fusion. The inputs are wrong
  together in 38.0% to 42.2% of cases, pair by pair, and exactly one of a pair is right in 28.9% to
  33.7%.
- **Recalibration alone** (M3). P6.1.0-trained is 0.3 points below P3 in agreement, but 1.40
  points above it in resampled CSMF accuracy: it reshapes P3's cause shares without picking
  better causes.
- **Why prompted fusion falls below P3** (M13). Gemma reading the questionnaire alone (P3.2) is
  18.8 points below P3 (−20.3 to −17.3); adding the narrative inside the language model gives
  +16.3 (+14.8 to +17.8). In the 713 cases P3 gets right and P6.2.1 gets wrong, Gemma reading the
  questionnaire alone was right in 25.1% (22.0 to 28.3).
- **The clean version** (M9a condition 5, random half, P6.2.1's own prompt with the narrative
  deleted). Agreement 0.56 with the narrative, 0.34 without, P3 0.47: reading the questionnaire
  −13 points (−23 to −3), the narrative +22 (+12 to +33). Both signs match the split above.

## 6. When a prediction can be trusted (question 6)

- **Referral curves** (M11). Sending the least confident 20% to a physician raises agreement on
  the rest from 0.487 to 0.555 for P3, from 0.552 to 0.631 for P6.1.4, and from 0.462 to 0.539 for
  P6.2.1.
- **The 0.4 abstention rule** refers 62% of P3's cases (agreement on the rest 0.742), 39% of
  P6.1.4's (0.713) and 9% of P6.2.1's (0.502).
- **Pseudo-R²** (M1): P6.1.4 0.500, P3 0.434, P4.2 0.312. The prompted pipelines score below zero
  (P6.2.1 −0.077), because they give the true cause a probability of zero in many cases (1,202 of
  4,519 for P6.2.1).

## 7. Fold values for the holdout comparison (plan §7.3)

The holdout figures are compared with these. "Same sign" refers to the estimate.

| Method | Fold value |
|---|---|
| M2, P6.1.4 | Agreement +6.5 (+5.2 to +7.8); resampled CSMF accuracy +4.84 (+4.32 to +5.32). Five largest contributions by size: Other NCDs +1.95, Renal failure +1.31, Diabetes −0.69, Other infectious +0.64, Colorectal cancer +0.46 |
| M2, P6.2.1 | Agreement −2.5 (−4.0 to −0.9); resampled CSMF accuracy +2.71 (+1.69 to +3.57). Five largest: Diabetes −2.72, Renal failure +1.35, Other infectious +1.04, Pneumonia −0.93, Falls −0.80 |
| M3 | Narrative part of agreement +6.8 (+5.6 to +8.1); recalibration part −0.3 (sign negative) |
| M4 | Followed most often: all differ → P3; P3 alone → P4.2 and P6.2.1; P4.2 alone → P3 and P6.2.1; P6.2.1 alone → P3 and P4.2 |
| M7 | Fold-stable questions: a1_01_14, a1_01_7, a1_01_3, a1_01_9, a5_01_1, a1_01_13, a2_85, age, a5_01_2, a5_01_6, a5_01_3, g1_05, a2_21 |
| M9a | Random half: cited minus random sentences +37 points (+23 to +52); condition 5 lowers agreement (0.56 to 0.34) |
| M10 | Fidelity 74.9% (73.7 to 76.2) |
| M11 | Agreement kept at 10/20/30% referred: P3 0.517/0.555/0.587; P6.1.4 0.592/0.631/0.672; P6.2.1 0.506/0.539/0.587 (bands in M11.json) |
| M12 | Selected 53.9%, dropped 14.2%, created 1.3%, none 30.6%; oracle 68.1% |
| M13 | Questionnaire reading −18.8; narrative added +16.3 |

## 8. Notes and limits

- **Asking again changes answers.** At the run's own settings, the unchanged prompt changes the
  top cause in 13% of Gemma's cases and 6% of Claude's; every deletion effect is read against
  that.
- **The M9a sample is half rescued cases by design.** The random half is the representative one.
- **The matching rule misses paraphrase**, so a cited set can be incomplete; that would understate
  the cited-sentence effect, not inflate it.
- **CSMF accuracy on the cases' own cause mix** is not interpreted: it saturates on stratified
  folds, and its bootstrap is biased (for P6.2.1 the point estimate falls outside its interval).
  The resampled figure is the one used.
- **Costs.** M9a: 1,043 calls on one A100 SXM (vLLM 0.30.0, the original run's server
  fingerprint), about 10 minutes of wall time. M9b: 590 calls to Claude Opus 5.5 in batch mode, at
  most about $10.70 including the pilot (the token count at full input price).
- **Plan changes after the fold results** are in the plan's deviation log (§11): the M9 condition
  2 wording. M14, coding the cited sentences, was added and removed before it ran (no coders
  available).

## 9. The freeze

To freeze, the decision `interpretability-plan-frozen` is added to docs/decisions.md with the
commit that holds the plan, the code, this summary and the outer-fold outputs. After it, the
holdout is opened once, with the H1–H5 holdout validation, and every method of plan §7.2 runs on
it unchanged.
