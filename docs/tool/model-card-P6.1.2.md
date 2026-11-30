# Model card: Two-model fusion, online, P6.1.2 (package `P6.1.2-phmrc_adult_gs34`)

**Method.** Logistic regression combining questionnaire XGBoost and Claude Opus 5.5.

**What it is.** Learned fusion of two models, combined by a penalised multinomial regression
(combiner `logistic-07`):

| Part | What it reads | Model |
|---|---|---|
| P3 | the coded questionnaire, sex, age band | XGBoost (`xgboost-15`) |
| P6.2.2 | the questionnaire as the family answered it, the narrative, age, sex, site | Claude Opus 5.5 (adaptive thinking, high effort), prompt `p6_2_v2`, verbalisation rule R3 |

It is P6.1.3 without the narrative model (P4.1): no e5 download, and faster.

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
| Outer folds (4,519 deaths) | 0.584 | 0.720 | 0.561 | 0.866 | 0.012 |
| Holdout (1,131 deaths) | 0.592 | 0.732 | 0.570 | 0.874 | 0.027 |

No cut-off; CSMF accuracy over 500 random cause mixes. The holdout figures are reported only and
decide nothing (`confirmation-set-reported-only`). Against P3 on the outer folds: agreement +9.7
points (97.5% interval +8.1 to +11.2), CSMF accuracy +7.0 (+6.3 to +7.6). Source: the Claude test
(`h1-claude-result` in `docs/decisions.md`, apart from H1); the holdout row from the stored
run, scored as `va score` scores it.

**Subgroups.** Not analysed for this model (`docs/subgroups-sex-age.md` covers P3 and P6.1.3).

**Release check** (`va model export P6.1.2`):

1. The tool's conversion of the one file rebuilds both training files exactly: 0 of 1,020,448
   cells (coded file) and 0 of 945,074 (raw answers) differ, for all 5,798 records.
2. P3 and the combiner, refitted as the final models were, reproduce their stored holdout
   predictions exactly (largest difference 0, no top cause changed). P6.2.2's prompt, schema and
   rule are the run's (hashes rebuilt from the package's files).
3. End to end, the holdout deaths as a user's one file, through the input checks, the conversion
   and Claude's stored answers (no call made): 1,122 pass the checks (9 have a value no training
   death had, D11), largest probability difference 0, no top cause changed.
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
- Live runs (2026-11-28): on the same 10 holdout deaths, once on the Mac and once in the release
  image (Linux, CPU-only PyTorch); no failed call, about $0.30 a run. The same top cause as the
  stored answers for all 10 deaths in both runs, for Claude alone and for the combined model.
