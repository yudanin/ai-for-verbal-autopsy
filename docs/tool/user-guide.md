# VA cause-of-death tool: user guide

The tool assigns a cause of death to adult verbal autopsies, or says "Undetermined" when the
model is not sure enough. It explains each result. It is for mortality surveillance and research,
not for certifying an individual death.

Start it as the install guide says; it opens at http://127.0.0.1:3000/tool.

## The two pipelines

| | P3 | P6.1.3 |
|---|---|---|
| What it is | A classifier (XGBoost) on the coded questionnaire | Three models combined: P3, a classifier on the narrative (P4.1), and Claude reading the questionnaire and the narrative (P6.2.2) |
| Agreement with the reference cause (PHMRC, held-out cases) | 0.499 | 0.593 |
| Needs | nothing: offline, free | the internet, your own Anthropic key, and your confirmation that the records may be sent to Anthropic |
| Cost | none | about 2 cents a death in batch mode, about 4 cents live |
| Files | the main file | the main file and the raw-answers file |

Agreement is the share of deaths where the tool's cause matched the reference cause recorded by
the hospital in the PHMRC study. P6.1.3 sends each record to Anthropic: use it only for data whose
owner allows that.

## A run, step by step

**1. Choose a pipeline.** The New run page lists the pipelines (model packages) the tool has.

**2. Download the template.** Each file the pipeline needs has a template (the header only) and a
dictionary (one row per column: the question, what to enter, whether it may be blank, whether the
model reads it), plus "How to fill it in". The layout is exactly that of the files the model was
trained on.

**3. Fill it in.**

- One row per death, below the header. Do not add, remove, rename or move columns.
- Enter values exactly as the dictionary says, for example `yes`, `no` or `dk`. A value the model
  never saw in training (`Yes` with a capital, `maybe`) excludes that death, with the reason.
- Only adults: age 15 or over.
- Every death has its own id, the same in both files for P6.1.3.
- Save as CSV in UTF-8 with commas. In Excel: File, Save As, "CSV UTF-8 (Comma delimited)".

**4. Upload and check.** The tool checks the files before anything runs and shows the report:

- **A refused file** (wrong layout, wrong encoding, duplicate ids): nothing runs. The report says
  what to fix.
- **Excluded deaths** (a value not seen in training, age under 15 or unknown): listed with their
  reasons; the other deaths go on.

**5. Run.** For P3, press Run. For P6.1.3, also:

- choose the mode: live (answers as they come) or batch (half the price; answers can take up to a
  day, usually under an hour); automatic uses batch from 100 deaths;
- enter your Anthropic key. It is used for this run only and is never saved;
- tick the box confirming that the records may be sent to Anthropic.

## Reading the results

The Results page lists every run, newest first, including earlier ones. Open a run to see:

- **Summary:** how many deaths got a cause, were undetermined, got no result, or were excluded.
- **Each death:** the assigned cause, or **Undetermined** (the top probability is below 0.4), or
  **No result** (with the reason; for P6.1.3 this is the error Anthropic's service returned).
  Click a death to see its explanation.
- **Downloads:** `predictions.csv` (every death, its top three causes and all 34 probabilities),
  `interpretation.csv`, `report.html` (one page to read or print), `manifest.json` (what ran, on
  which files, and whether records were sent out), `check_report.json`.

**The explanation of a death**

- **The top three causes** and their probabilities.
- **Each part's own top cause** (P6.1.3): where P3, P4.1 and Claude agree or differ.
- **How much each part favoured this cause** over the second (P6.1.3): an exact split of the
  final model's score. Positive numbers favour the assigned cause.
- **Questions that raised P3's score most:** from the model's own calculation. They describe the
  model, not the death.
- **Narrative sentences whose removal lowers P4.1's probability most** (P6.1.3).
- **Claude's stated reason** (P6.1.3): what the model said, not evidence of how it decided.

## Adding a model package

On the Models page, choose a package folder (the one with `package.yaml`). The tool checks every
file, the cause list, the input layout and the library versions, and keeps the package only if
every check passes. Use packages from a trusted source only: the checks detect damage, not
deliberate tampering.

## Good to know

- The tool answers on your own computer only. Your files and results stay in your `va-tool`
  folder; only P6.1.3 sends records out, to Anthropic, after you confirm.
- The models were trained and checked on PHMRC adult deaths (six sites, hospital reference
  causes). On other populations, check the results against physician review before relying on
  them.
- The first P6.1.3 run downloads the narrative model (1.3 GB) once.
