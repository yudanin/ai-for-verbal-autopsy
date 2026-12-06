# Model card: Questionnaire only, offline, P3 (package `P3-phmrc_adult_gs34`)

**Method.** XGBoost on the coded questionnaire.

**What it is.** A classifier on the coded verbal autopsy questionnaire: XGBoost (candidate
`xgboost-15`), chosen by random search among four families on the outer folds. It reads the 166
yes/no/don't-know questions (openVA's PHMRC conversion), sex and age band. It does not read the
narrative, the site or the year.

**Input.** One file: the PHMRC adult questionnaire as collected (169 columns). The tool builds
the coded questions from it with openVA 1.2.0's PHMRC conversion, as the training file was built.

**Output.** A probability for each of 34 causes (`phmrc_adult_gs34`); the top cause, or
"Undetermined" when the top probability is below 0.4. A death that answered no question gets the
training cause frequencies.

**Training data.** PHMRC adult deaths with a usable narrative and a matching record (the
analysis set), aged 15 or over: 4,519 training deaths (the non-holdout records of fold scheme
`009a14fe819a94a7`), 6 sites (Andhra Pradesh, Bohol, Dar es Salaam, Mexico City, Pemba, Uttar
Pradesh). The reference cause is the PHMRC gold standard: a hospital diagnosis under strict
clinical criteria, not physician review of the interview.

**Evaluation results, PHMRC dataset** (agreement = share of deaths whose top cause equals the reference cause).

| | Agreement | CSMF accuracy | Cohen's κ | Top-5 | ECE |
|---|---|---|---|---|---|
| Outer folds (4,519 deaths) | 0.487 | 0.650 | 0.459 | 0.817 | 0.093 |
| Holdout (1,131 deaths) | 0.499 | 0.664 | | | 0.105 |

CSMF accuracy over 500 random cause mixes. Source: the final report, Table 3.

**Subgroups** (outer folds, agreement points, 95% intervals). Women minus men at one cause mix
(28 causes, 89% of deaths): −4.4 (−7.3 to −1.4). Ages 15–29 minus 50+ at one cause mix (18
causes): +6.7 (+1.5 to +12.0). Older deaths are referred more often. Source:
`docs/subgroups-sex-age.md`.

**Release check** (`va model export P3`).

1. The tool's conversion of the one file rebuilds the training file exactly: 0 of 1,020,448 cells
   differ, for all 5,798 records.
2. The package's model is the stored run's final model, refitted exactly: it reproduces the stored
   holdout predictions with largest difference 0 and the same top cause for all 1,131 holdout
   deaths.

**Intended use.** Mortality surveillance and research on adult verbal autopsies in the PHMRC
format. Not for certifying an individual death, clinical decisions, or legal purposes.

**Limits.**

- Trained and checked on PHMRC only. Other populations, questionnaires (WHO 2012, 2016, 2022) and
  reference standards need their own training and validation; the fields do not transfer.
- A value the model never saw in training excludes the death (for example, "don't know" on 40
  questions where training had none).
- Its probabilities are moderately calibrated (ECE about 0.1): treat the 0.4 threshold as a
  starting point and choose it again on local data.
- The question contributions explain the model's score, not the cause of the death.
