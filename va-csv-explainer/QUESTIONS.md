# Open questions for Michael, Ben and the professor

Already answered: web chat UI in React/Next.js; users are the 3 devs, the professor and other users; assume WHO 2012; the data is public PHMRC.

## Data format
1. **WHO 2012 vs PHMRC:** the raw PHMRC files (`gs_text34`, `g1_05`, `a2_01`…) use a different layout from WHO 2012 / InterVA-4 input (about 245 Y/blank indicators). Which will we actually upload: raw PHMRC, PHMRC converted to WHO 2012 indicators (e.g. with openVA), or both?
2. Which PHMRC files: the adult, child or neonate module, or all three?
3. Can someone add the official WHO 2012 / InterVA-4 indicator list and the PHMRC codebook to `data/dictionary.csv`? I couldn't download them from this environment.

## What the tool should do
4. Is explaining the file enough for now, or should a later version **predict a cause of death** (InterVA-4, InSilicoVA, Tariff, our own ML model, or an LLM) and compare it with the gold-standard cause?
5. Which explanations matter most to the professor: data quality, cause distribution, symptom frequency by cause, or the train/test split?
6. Do we need exports (PDF or CSV report), or is on-screen enough?

## Setup
7. Should open-ended questions use Claude (needs an API key, sends the file profile plus 10 sample rows), or stay rules-only and offline?
8. Where should this live in Michael's repo, e.g. a `web/` folder? Will the repo's Python/R model code need to be called from this app?
9. Deadline and demo date? Is a working local demo enough, or do we need hosting, tests and documentation?
