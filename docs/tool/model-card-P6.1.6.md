# Model card: Two-model fusion, offline, P6.1.6 (package `P6.1.6-phmrc_adult_gs34`)

**Method.** Average of questionnaire XGBoost and narrative e5.

**What it is.** Two models combined by soft voting: the mean of their probabilities for each
cause, with nothing fitted. The P6.1 combiner search over these two inputs chose soft voting for
the final model (and in outer folds 1, 3 and 4; penalised multinomial regression in 0 and 2).

| Part | What it reads | Model |
|---|---|---|
| P3 | the coded questionnaire, sex, age band | XGBoost (`xgboost-15`) |
| P4.1 | the narrative | e5-large-v2 embeddings (frozen; revision `f169b11`), with a regression classifier (`logistic-04`) |

**Exploratory.** Outside H1–H5 and never a comparator: its inputs were chosen after the outer-fold
results were known (`p6-1-6-cpu-option` in `docs/decisions.md`). It is the option that runs on a
CPU with no data sent out, for on-premises use.

**Input.** One file: the PHMRC adult questionnaire as collected (169 columns). The tool builds the
coded questions P3 reads from it (openVA 1.2.0's PHMRC conversion); P4.1 reads the narrative.

**Output.** A probability for each of 34 causes; the top cause, or "Undetermined" below 0.4.

**Sends records out.** No. Everything runs on the user's computer. The first run downloads the e5
model (1.3 GB) once; after that it needs no internet.

**Training data.** As P3: 4,519 PHMRC adult training deaths, 6 sites, the PHMRC hospital gold
standard as the reference. P3 and P4.1 are the September runs' final models, refitted.

**Evaluation results, PHMRC dataset.**

| | Agreement | CSMF accuracy | Cohen's κ | Top-5 | ECE |
|---|---|---|---|---|---|
| Outer folds (4,519 deaths) | 0.516 | 0.652 | 0.488 | 0.840 | 0.118 |
| Holdout (1,131 deaths) | 0.545 | 0.649 | 0.519 | 0.856 | 0.200 |

No cut-off; CSMF accuracy over 500 random cause mixes. The holdout figures are reported only and
decide nothing (`confirmation-set-reported-only`). Against P3 on the outer folds: agreement +2.9
points, CSMF accuracy +0.2; no test was run (exploratory). Source: `p6-1-6-cpu-option`; the holdout
row from the stored run, scored as `va score` scores it.

**Subgroups.** Not analysed for this model (`docs/subgroups-sex-age.md` covers P3 and P6.1.3).

**Release check** (`va model export P6.1.6`):

1. The tool's conversion of the one file rebuilds the coded training file exactly: 0 of 1,020,448
   cells differ, for all 5,798 records.
2. P3 and P4.1, refitted as the final models were, reproduce their stored holdout predictions
   exactly (largest difference 0, no top cause changed); so does the soft vote.
3. End to end, the holdout deaths as a user's one file, through the input checks, the conversion
   and the live e5 model: 1,122 pass the checks (9 have a value no training death had, D11),
   largest probability difference 8.9e-7, no top cause changed. e5 gives slightly different last
   bits when batches differ, hence a tolerance here (1e-4, no top cause changed).
4. The narrative rule (at least 3 content words, R3) is the one that admitted the training
   narratives: each of the 4,519 meets it.

**Intended use.** Mortality surveillance and research on adult PHMRC-format verbal autopsies,
where records may not leave the site. Not for certifying an individual death.

**Limits.**

- As P3: PHMRC only; values not seen in training exclude a death; the 0.4 threshold should be
  chosen again on local data.
- A narrative with fewer than 3 content words (words beyond interviewer wording and remarks on
  the care) excludes the death, as it excluded it from training.
- Its probabilities are poorly calibrated (ECE 0.118; averaging two models flattens them), so
  more deaths fall below the 0.4 threshold and are "Undetermined" than with the other models.
- The explanation has no exact split by part: soft voting has no log-odds to split. Each part's
  own top cause, P3's questions and P4.1's sentences are shown.
- Not yet checked: inside the release image (Linux, CPU-only PyTorch).
