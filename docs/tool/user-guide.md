# Verbal Autopsy Analyzer: user guide

The Verbal Autopsy Analyzer estimates the likely cause of death of adults from a verbal autopsy
questionnaire, or says "Undetermined" when the model is not sure enough. It explains each result. It is for mortality surveillance and research,
not for certifying an individual death.

Start it as the install guide says; it opens at http://127.0.0.1:3000/tool.

## The two analyses

| | Standard (P3) | Enhanced (P6.1.3) |
|---|---|---|
| What it is | A classifier (XGBoost) on the coded questionnaire | Three models combined: P3, a classifier on the narrative (P4.1), and Claude reading the questionnaire and the narrative (P6.2.2) |
| Agreement with the reference cause (PHMRC, held-out cases) | 0.499 | 0.593 |
| Needs | nothing: offline, free | the internet, your own Anthropic key, and your confirmation that the records may be sent to Anthropic |
| Cost | none | about 2 cents a death in batch mode, about 4 cents live |
| File | the questionnaire file | the same questionnaire file |

Agreement is the share of deaths where the tool's cause matched the reference cause recorded by
the hospital in the PHMRC study. Enhanced sends each record to Anthropic: use it only for data
whose owner allows that.

## A run, step by step

**1. Choose the analysis.** The page lists the analyses (model packages) the tool has: Standard
and Enhanced, and any you added.

**2. Download the template.** "Download the template" gives the file to fill in (the header
only). "Download data dictionary (codebook)" gives one row per column: the question, what to
enter, whether it may be blank, whether the model reads it. "How to fill it in" opens a short
page. Both analyses take the same file: the PHMRC adult questionnaire as collected (169 columns:
`sid`, site, sex, year of death, the two ages, the 162 answers of sections a1-a5 in the PHMRC
file's order, and the narrative). From it, the tool builds the files the models were trained on.

**3. Fill it in.**

- One row per death, below the header. Do not add, remove, rename or move columns.
- Enter values as the questionnaire records them and as the dictionary lists them, for example
  `Yes`, `No` or `Don't Know`, or a number of days. A value the model never saw in training
  (`yes ` with a space, `Maybe`) excludes that death, with the reason.
- Only adults: age (`g5_04a`) 15 or over.
- Every death has its own id in `sid`.
- Save as CSV in UTF-8 with commas. In Excel: File, Save As, "CSV UTF-8 (Comma delimited)".

PHMRC data from GHDx is already in this layout: keep these columns, in this order, and add the
narrative.

**4. Upload and estimate the cause of death.** Choose the file. For Enhanced, also:

- choose the mode: live (answers as they come) or batch (half the price; answers can take up to a
  day, usually under an hour); automatic uses batch from 100 deaths;
- enter your Anthropic key. It is used for this run only and is never saved;
- tick the box confirming that the records may be sent to Anthropic.

Then press **Run evaluation**. The tool checks the file first:

- **A refused file** (wrong layout, wrong encoding, duplicate ids): nothing runs. The check report
  says what to fix.
- **Excluded deaths** (a value not seen in training, age under 15 or unknown): listed with their
  reasons; the other deaths go on.

If any death passes, the run starts and its page opens.

## Reading the results

The Results page lists every run, newest first, including earlier ones. Open a run to see:

- **Summary:** how many deaths got a cause, were undetermined, got no result, or were excluded.
- **Each death:** the assigned cause, or **Undetermined** (the top probability is below 0.4), or
  **No result** (with the reason; for Enhanced this is the error Anthropic's service returned).
  Click a death to see its explanation.
- **Downloads:** `predictions.csv` (every death, its top three causes and all 34 probabilities),
  `interpretation.csv`, `report.html` (one page to read or print), `manifest.json` (what ran, on
  which files, and whether records were sent out), `check_report.json`.

**The explanation of a death**

- **The top three causes** and their probabilities.
- **Each part's own top cause** (Enhanced): where Questionnaire XGBoost, Narrative e5 + logistic
  regression and Claude Opus 5.5 prompt agree or differ.
- **How much each part favoured this cause** over the second (Enhanced): an exact split of the
  final model's score. Positive numbers favour the assigned cause.
- **Questions that raised this cause's score most** (Questionnaire XGBoost): from the model's own
  calculation. They describe the model, not the death.
- **Narrative sentences whose removal lowers this cause's probability most** (Narrative e5 +
  logistic regression, Enhanced).
- **Claude Opus 5.5 prompt's stated reason** (Enhanced): what the model said, not evidence of
  how it decided.

## Adding a model package

On the Models page, choose a package folder (the one with `package.yaml`). The tool checks every
file, the cause list, the input layout and the library versions, and keeps the package only if
every check passes. Use packages from a trusted source only: the checks detect damage, not
deliberate tampering.

## Good to know

- The tool answers on your own computer only. Your files and results stay in your `va-tool`
  folder; only Enhanced sends records out, to Anthropic, after you confirm.
- The models were trained and checked on PHMRC adult deaths (six sites, hospital reference
  causes). On other populations, check the results against physician review before relying on
  them.
- The first Enhanced run downloads the narrative model (1.3 GB) once.
