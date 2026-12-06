# Verbal Autopsy Analyzer: user guide

The Verbal Autopsy Analyzer estimates the likely cause of death of adults from a verbal autopsy
questionnaire, or says "Undetermined" when the model is not sure enough. It explains each result.
It is for mortality surveillance and research, not for certifying an individual death.

Start it as the install guide says; it opens at http://127.0.0.1:3000/tool.

## The models

| Model | What it does | Correctness | CSMF accuracy | Needs | Cost |
|---|---|---|---|---|---|
| Questionnaire only, offline (P3) | XGBoost on the coded questionnaire answers; does not read the narrative | 48.7% | 65.0% | nothing: offline | free |
| Two-model fusion, online (P6.1.2) | Logistic regression combines XGBoost on the coded questionnaire answers and Claude Opus 5.5, which gets the questionnaire answers and the narrative in one prompt | 58.4% | 72.0% | the internet, your Anthropic key, your confirmation | about 2 cents a death in batch mode, 4 cents live |
| Three-model fusion, online (P6.1.3) | Logistic regression combines XGBoost on the coded questionnaire answers, logistic regression on e5-large-v2 embeddings of the narrative, and Claude Opus 5.5 | 58.8% | 71.7% | as Two-model fusion, online; the first run downloads the e5 model (1.3 GB) once | as Two-model fusion, online |
| Two-model fusion, offline (P6.1.6) | The average of the cause probabilities of XGBoost on the coded questionnaire answers and logistic regression on e5-large-v2 embeddings of the narrative | 51.6% | 65.2% | nothing: offline; the first run downloads the e5 model (1.3 GB) once | free |

**Correctness** is the share of deaths whose top cause matched the reference cause recorded by the
hospital in the PHMRC study. **CSMF accuracy** says how close the predicted share of each cause is
to the true share over all the deaths (1 is perfect). Both come from cross-validation on 4,519
PHMRC adult deaths, with every death given a cause. The two online models ask Claude and send each
record to Anthropic: use them only for data whose owner allows that. All four take the same file.

## A run, step by step

The New run page has three steps.

**Step 1. Select a model.** The page lists the models the tool has, in the order of the table
above. Each card has a blue title area with the radio button, the model's title and an **(i)**
button. Below it: what the model does and needs, then "Evaluation results, PHMRC dataset:" with
its correctness and CSMF accuracy. The selected card turns off-white. Point at **(i)** to see the
model card (click it to keep the card open; Close or Escape closes it): what the model does, its
parts and how they are combined, the PHMRC evaluation data, the evaluation results, what it needs,
and its intended use and limits. **About the data** opens a page on the deaths the models learned from: the PHMRC study,
its six sites, the two public files (questionnaires and narratives) and how they were joined,
with links to the sources.

**Step 2. Fill in the data template.** Skip this step if your data is already in the template's
layout (PHMRC data from GHDx is: keep its columns in this order and add the narrative).

- **Download the template** gives the file to fill in (the header only).
- **Download data dictionary (codebook) here** gives one row per column: the question, what to
  enter, whether it may be blank, whether the model reads it.
- **How to fill it in** opens a short page.

Every model takes the same file: the PHMRC adult questionnaire as collected (169 columns: `sid`,
site, sex, year of death, the two ages, the 162 answers of sections a1-a5 in the PHMRC file's
order, and the narrative). From it, the tool builds the files the models were trained on.

- One row per death, below the header. Do not add, remove, rename or move columns.
- Enter values as the questionnaire records them and as the dictionary lists them, for example
  `Yes`, `No` or `Don't Know`, or a number of days. A value the model never saw in training
  (`yes ` with a space, `Maybe`) excludes that death, with the reason.
- Only adults: age (`g5_04a`) 15 or over.
- Every death has its own id in `sid`.
- Save as CSV in UTF-8 with commas. In Excel: File, Save As, "CSV UTF-8 (Comma delimited)".

**Step 3. Upload the data file and estimate the cause of death.** Select the file. For a model
that asks Claude, also:

- select the mode: live (answers as they come) or batch (half the price; answers can take up to
  a day, usually under an hour); automatic uses batch from 100 deaths;
- enter your Anthropic key (it starts with `sk-ant-`; the page refuses anything else). It is used
  for this run only and is never saved. If Anthropic does not accept the key, nothing is sent
  and every death says so;
- tick the box confirming that the records may be sent to Anthropic.

Then press **Run evaluation**. The tool checks the file first:

- **A refused file** (wrong layout, wrong encoding, duplicate ids): nothing runs. The check report
  says what to fix.
- **Excluded deaths** (a value not seen in training, age under 15 or unknown, and for a model that
  reads the narrative, a narrative with fewer than 3 content words): listed with their reasons;
  the other deaths go on.

If any death passes, the run starts and its page opens.

## Reading the results

The Results page lists every run, newest first, including earlier ones. Open a run to see:

- **Summary:** how many deaths got a cause, were undetermined, got no result, or were excluded.
  **Open report** opens the run's report page.
- **Each death:** the assigned cause, or **Undetermined** (the top probability is below 0.4), or
  **No result** (with the reason; for a model that asks Claude, the error Anthropic's service returned).
  Click a death to see its explanation.
- **Downloads:** `predictions.csv` (every death, its top three causes and all 34 probabilities),
  `interpretation.csv`, `report.html` (one page to read or print), `manifest.json` (what ran, on
  which files, and whether records were sent out), `check_report.json`.

**The explanation of a death**

- **The top three causes** and their probabilities.
- **Each part's own top cause** (combined models): where Questionnaire XGBoost, Narrative e5 +
  logistic regression and Claude Opus 5.5 prompt agree or differ.
- **How much each part favoured this cause** over the second (logistic regression combiners): an
  exact split of the final model's score. Positive numbers favour the assigned cause.
- **Questions that raised this cause's score most** (Questionnaire XGBoost): from the model's own
  calculation. They describe the model, not the death.
- **Narrative sentences whose removal lowers this cause's probability most** (Narrative e5 +
  logistic regression).
- **Claude Opus 5.5 prompt's stated reason**: what the model said, not evidence of
  how it decided.

## The Models page

One section per model: its title, its evaluation results on the PHMRC dataset (correctness and
CSMF accuracy), the causes it can assign
(**34 causes** opens the list), the file it takes (**169 columns** opens the codebook), when it
says Undetermined, what it needs, and its intended use.

Adding a model package from this page is switched off for now.

## Good to know

- The tool answers on your own computer only. Your files and results stay in your `va-tool`
  folder; only the models that ask Claude send records out, to Anthropic, after you confirm.
- The models were trained and checked on PHMRC adult deaths (six sites, hospital reference
  causes). On other populations, check the results against physician review before relying on
  them.
- The first run of a model with narrative e5 (Three-model fusion, online, or Two-model fusion,
  offline) downloads it (1.3 GB) once.
