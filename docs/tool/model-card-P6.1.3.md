# Model card: Three-model fusion, online, P6.1.3 (package `P6.1.3-phmrc_adult_gs34`)

**Method.** Logistic regression combining questionnaire XGBoost, narrative e5 and Claude Opus 5.5.

**What it is.** Learned fusion of three models, combined by a penalised multinomial regression
(combiner `logistic-00`):

| Part | What it reads | Model |
|---|---|---|
| P3 | the coded questionnaire, sex, age band | XGBoost (`xgboost-15`) |
| P4.1 | the narrative | e5-large-v2 embeddings (frozen; revision `f169b11`), with a regression classifier (`logistic-04`) |
| P6.2.2 | the questionnaire as the family answered it, the narrative, age, sex, site | Claude Opus 5.5 (adaptive thinking, high effort), prompt `p6_2_v2`, verbalisation rule R3 |

**Input.** One file: the PHMRC adult questionnaire as collected (169 columns). The tool builds
both files the parts were trained on from it: the coded questions (openVA 1.2.0's PHMRC
conversion) for P3, and the raw answers for P6.2.2.

**Output.** A probability for each of 34 causes; the top cause, or "Undetermined" below 0.4. A
death whose Claude call failed gets no result and the service's error (no fallback).

**Sends records out.** Each death's raw questionnaire answers, narrative, age, sex and site go to
Anthropic, with the user's own key, after the user confirms. Use only for data whose owner allows
it. PHMRC is public.

**Training data.** As P3: 4,519 PHMRC adult training deaths, 6 sites, the PHMRC hospital gold
standard as the reference. The combiner was trained on its inputs' out-of-fold predictions.

**Evaluation results, PHMRC dataset.**

| | Agreement | CSMF accuracy | Cohen's κ | Top-5 | ECE |
|---|---|---|---|---|---|
| Outer folds (4,519 deaths) | 0.588 | 0.717 | 0.566 | 0.869 | 0.026 |
| Holdout (1,131 deaths) | 0.593 | 0.720 | | | 0.030 |

Against P3 on the outer folds: agreement +10.2 points (+8.6 to +11.7), CSMF accuracy +6.6
(+6.0 to +7.2). Source: the final report, Tables 3 and 4 (the hosted-model test, apart from H1).

**Subgroups** (outer folds, agreement points). Women minus men at one cause mix: −5.2 (−8.3 to
−2.1). Ages 15–29 minus 50+ at one cause mix: +5.3 (−0.1 to +10.6). Source:
`docs/subgroups-sex-age.md`.

**Release check** (`va model export P6.1.3`):

1. The tool's conversion of the one file rebuilds both training files exactly: 0 of 1,020,448
   cells (coded file) and 0 of 945,074 (raw answers) differ, for all 5,798 records.
2. P3, P4.1 and the combiner, refitted as the final models were, reproduce their stored holdout
   predictions exactly (largest difference 0, no top cause changed). P6.2.2's prompt, schema and
   rule are the run's (hashes rebuilt from the package's files).
3. End to end, the holdout deaths as a user's one file, through the input checks, the conversion,
   the live e5 model and Claude's stored answers (no call made): 1,122 pass the checks (9 have a
   value no training death had, D11), largest probability difference 9.2e-7, no top cause
   changed. e5 gives slightly different last bits when batches differ, hence a tolerance here
   (1e-4, no top cause changed).
4. The narrative rule (at least 3 content words, R3) is the one that admitted the training
   narratives: each of the 4,519 meets it.

**Intended use.** Mortality surveillance and research on adult PHMRC-format verbal autopsies whose
owner allows sending records to Anthropic. Not for certifying an individual death.

**Limits.**

- As P3: PHMRC only; values not seen in training exclude a death; the 0.4 threshold should be
  chosen again on local data.
- A narrative with fewer than 3 content words (words beyond interviewer wording and remarks on
  the care) excludes the death, as it excluded it from training.
- Claude's answer to the same death can differ between calls (in a repeat check of P5 on Claude,
  the top cause was the same 86–90% of the time). Each answer is kept with the results.
- If Anthropic retires the model, the package can no longer run: the combiner learned from that
  model's answers.
- Claude's stated reason is what the model said, not evidence of how it decided.
- Live smoke test (2026-11-28): two live runs on the same 10 holdout deaths, no failed call,
  about $0.30 each. Against Claude's stored answers, the same top cause for 9 of 10 deaths in
  each run (P6.2.2) and 8 and 9 of 10 (the combined model); between the two runs, 10 and 9 of 10.
- Not yet checked: inside the release image (Linux, CPU-only PyTorch).
