# Interpretability analysis: holdout results and replication

**Status:** 2026-11-21. The holdout stage of docs/interpretability-plan.md (§7), run once after
the decision `interpretability-plan-frozen` (plan, code and outer-fold results frozen at
`32540ba`). Aggregates only: no record id and no narrative text. The outer-fold results are in
docs/interpretability-fold-summary.md, which this file does not change.

**What it covers.** Every method on the holdout's 1,131 cases, scored by the final models trained
on all 4,519 development cases, with the same code and settings as the outer folds. Outputs in
`runs/2026-09-27/interp/holdout/`, stamped with commit `0dfdd81`; the replication table is
`REPLICATION.json`. Intervals are 95% paired-bootstrap intervals over cases, as on the folds.

**Refits.** M1, M5 and M7 need fitted models the store did not keep. P3's final model and the
final combiners of P6.1.4 (XGBoost) and P6.1.0-trained (small neural network) were refitted exactly
as the run fitted them; all three reproduce the stored holdout predictions with a largest
difference of 0.0, so the holdout figures come from the run's own final models.

## 1. Replication table

22 of 26 criteria are consistent with the outer folds; 4 are not. No criterion rests on fewer than
30 holdout cases.

| Method | Criterion | Folds | Holdout | Verdict |
|---|---|---|---|---|
| M2 | P6.1.4 − P3, agreement | +6.5 (+5.2 to +7.8) | +4.3 (+1.9 to +6.7) | consistent |
| M2 | P6.1.4 − P3, resampled CSMF accuracy | +4.84 (+4.32 to +5.32) | +3.47 (+2.58 to +4.31) | **not consistent** |
| M2 | P6.1.4, five largest cause contributions, same sign | – | 5 of 5 | consistent |
| M2 | P6.2.1 − P3, agreement | −2.5 (−4.0 to −0.9) | −5.9 (−9.0 to −2.9) | **not consistent** |
| M2 | P6.2.1 − P3, resampled CSMF accuracy | +2.71 (+1.69 to +3.57) | +1.18 (−1.33 to +3.13) | consistent |
| M2 | P6.2.1, five largest cause contributions, same sign | – | 5 of 5 | consistent |
| M3 | Narrative part of the agreement gain above zero | +6.8 (+5.6 to +8.1) | +4.0 (+1.6 to +6.5) | consistent |
| M3 | Recalibration part, same sign | −0.3 (−1.1 to +0.5) | +0.4 (−1.4 to +2.0) | **not consistent** |
| M4 | Input followed most often, in each of the four disagreement patterns | – | same in all four | consistent (4 rows) |
| M7 | Fold-stable questions in the final model's holdout top 20 | 13 | 12 | consistent |
| M9a | Cited minus random sentences, top cause changed | +37 (+23 to +52) | +24 (+10 to +37) | consistent |
| M9a | Deleting the narrative lowers agreement | 0.56 to 0.34 | 0.40 to 0.24 | consistent |
| M10 | Surrogate fidelity, intervals overlap | 74.9% (73.7 to 76.2) | 75.3% (72.8 to 77.8) | consistent |
| M11 | P3 curve inside the fold band at 10/20/30% | – | yes | consistent |
| M11 | P6.1.4 curve inside the fold band | – | yes | consistent |
| M11 | P6.2.1 curve inside the fold band | – | no, below at all three | **not consistent** |
| M12 | Selected, dropped, created, none, oracle rate | 53.9 / 14.2 / 1.3 / 30.6 / 68.1% | 52.4 / 15.2 / 1.8 / 30.6 / 67.6% | consistent (5 rows) |
| M13 | Reading the questionnaire, same sign | −18.8 | −22.7 | consistent |
| M13 | Adding the narrative, same sign | +16.3 | +16.8 | consistent |

## 2. What holds

- **P6.1.4 beats P3 on the holdout,** by 4.3 points of agreement (the H1 confirmation figure, at
  97.5%, is +1.6 to +7.2), and the narrative inputs still carry the agreement gain (+4.0; +1.6 to
  +6.5). The five causes that contributed most on the folds keep their signs.
- **The gain sits in the same places.** It grows with narrative length (−3.5 points in the shortest
  fifth, +11.4 in the longest), is largest where P3 is least sure (+13.3 in P3's least confident
  fifth, 0.0 in its most confident) and, by cause group, is largest for non-communicable causes
  (+6.4).
- **The combiner behaves the same** (M4), carries similar input shares (M5: P3 49%, P6.2.1 30%, P4.2
  21% of the XGBoost gain), and keeps, drops and creates cases in the same proportions (M12).
- **P3 leans on the same questions** (M7): 12 of the 13 fold-stable questions are in the final
  model's holdout top 20, led again by prior diagnoses of AIDS, heart disease, cancer and diabetes.
- **The rationale test replicates** (M9a): deleting the narrative sentences P6.2.1's rationale cites
  changes its answer more often than deleting other sentences, and deleting the narrative lowers
  its agreement, as on the folds.
- **Prompted fusion's loss has the same cause** (M13): Gemma 4 reading the questionnaire alone is
  22.7 points below P3, and the narrative adds 16.8.

## 3. What does not hold, and what it means

1. **P6.1.4's CSMF gain is smaller,** +3.47 points against +4.84 on the folds, and its make-up
   differs: on the holdout, recalibration brings +3.09 and the narrative inputs +0.39 (−1.05 to
   +1.74), where on the folds the narrative brought +3.44. The H5 constraint is still met with
   room. The narrative's contribution to CSMF accuracy, beyond recalibration, is therefore not
   established; its contribution to agreement is.
2. **P6.2.1 falls further below P3,** −5.9 points against −2.5. H1 already ruled P6.2.1 out on
   the folds; the holdout makes the gap larger.
3. **The recalibration part of the agreement gain changed sign,** −0.3 to +0.4. Both values are
   near zero, with intervals spanning zero; this criterion was noted as fragile before the freeze.
4. **P6.2.1's referral curve lies below its fold band,** which follows from point 2.

Calibration on the holdout: P3's ECE is 0.105, P6.1.0-trained's 0.033 and P6.1.4's 0.042; the
narrative inputs do not improve calibration beyond recalibration (−0.89 points; −3.45 to +2.41),
as H4 found on the folds.

## 4. Notes

- **Diabetes** is no longer a clear loss for P6.1.4 on the holdout (−0.18 points; −0.71 to +0.35;
  sensitivity 0.51 against P3's 0.54), but it remains P6.2.1's largest loss (−2.39 points;
  sensitivity 0.10).
- **Asking again** changed 21% of Gemma's answers on the holdout sample, against 13% on the folds,
  at the same server version; with 100 cases this may be chance.
- **Per-cause holdout figures** are descriptive: many causes have fewer than 30 holdout cases.
- **The holdout describes the final models,** trained on all development cases; the folds describe
  the fold models.
- **Costs.** The refits and every stored-data method took about two minutes of CPU. M9a: 527 calls
  on one A100 SXM, about 10 minutes.
