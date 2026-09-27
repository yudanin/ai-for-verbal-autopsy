# Data

What data this study is about, what we use in its place until the real data arrives, and the
rules every stand-in follows. Figures here are aggregates only; see DATA_POLICY.md for what
may be committed.

## Study population: adults aged 15 and over

The study covers **adult deaths only, aged 15 and over**. Children and neonates are out of
scope. Every document of record says so:

| Document | Wording |
|---|---|
| Concept note (VA_AI_Concept_Revised) | "Apply the pipeline to the 1,564 adult VA records collected at Rakai (n = 1,037) and Kyamulibwa (n = 527) between 2013 and 2021" |
| Delivery Outline, Rev. 5 | "Adult (15+) VA records"; out of scope: "Pediatric/neonatal VA … (future work)" |
| Anchor study (Nabukalu et al. 2026) | "all data on adult deaths (15 years and above) were used" |

Three consequences:

- **Age bands are the anchor study's: 15–29, 30–49 and 50+.** The concept note makes age group
  a pre-specified reporting subgroup, so every result is also reported in these bands.
- **Unknown age is out of scope.** A record with no usable age cannot be placed in a band. It is
  excluded and counted, never silently kept.
- **Narratives are in English.** Rev. 5 of the Delivery Outline accepted the "English-only
  narratives" edit.

The rule is enforced in code, not only here: `va/population.py` defines `ADULT_MIN_AGE`,
`AGE_BANDS`, `in_scope()` and `age_band()`, and every stand-in uses them.

## What the real data will look like

From the anchor study's published tables (transcribed in `src/va/synth/study_shape.yaml`):

| | Rakai | Kyamulibwa |
|---|---|---|
| Adult VAs, 2013–2021 | 1,037 | 527 |
| With a physician-review cause | 876 | 0 |
| Men / women | 551 / 486 | 285 / 242 |
| Instrument | WHO 2012 | WHO 2012 |

- **The 876 are the reviewed deaths.** Table 1's yearly physician-review counts and Table 2's
  reviewed men and women (457 + 419) both sum to 876.
- **The 236 physician-undetermined deaths (S2 Table) are at least partly inside the 876.** Only
  1,037 − 876 = 161 Rakai VAs have no review, so at least 75 of the 236 must be reviewed deaths.
  If all 236 are, about 640 deaths carry a determinate label. The paper does not say; this stays
  a question for RHSP.
- **The cause list has 35 entries:** Table 3's 34 specific causes plus "Undetermined". The
  study label space, `rakai_study34`, holds the 34 causes. Undetermined deaths are not labels
  (HARNESS.md §8).
- **The paper's own tables disagree in two places:** Rakai deaths by year sum to 1,244 against a
  header of 1,243, and the male external-cause rows of Table 3 sum to 21.46% against a broad
  total of 18.57%.

## Stand-in datasets

No public dataset has WHO 2012 structured answers, free-text narratives and physician causes
together, so each stand-in does a different job.

**Since 2026-09-26 the working dataset is the joined PHMRC file** (section 2 below): coded
answers and the free-text narrative for the same 5,798 adult deaths, with IHME's gold-standard
cause. The format twin stays what it always was, a plumbing stand-in that CI builds fresh; its
numbers are never reported.

### 1. IHME PHMRC + IMMCMC gold-standard file — in hand

- **Where:** the Capstone Google Drive folder, `Data/Gold Standard Verbal Autopsy Data
  2011-2014 from GHDx/IHME_NHMRC_GS_VA_DB_2011_2014_Y2020M11D30.CSV`, outside this repository.
  Two identical copies exist elsewhere in `Data/` (same SHA-256, prefix `6e6cd44907da55fd`);
  use this one.
- **Size:** 16,024 records, of which 10,322 are in the adult module.
- **Adults-only filter:** PHMRC's adult module starts at age 12. Using `gen_5_4a` (age in
  years), **162 records are under 15** and **134 have no usable age**; both are excluded,
  leaving 10,026.
- **Instrument:** the PHMRC questionnaire, not WHO 2012. pyCrossVA maps it to WHO 2016
  indicators (InterVA-5) but not to WHO 2012 indicators (InterVA-4).
- **Narratives:** `adult_7_c` holds processed keyword lists, not prose — no stopwords, no
  negation words and no punctuation in any record. PHMRC adults have about 6 words (73%
  present); IMMCMC adults about 30 words (99.7% present).
- **Label space, corrected and verified (2026-09-27):** `phmrc_adult_gs34` v0.1.0 listed
  `Other Cancers`, which no adult record carries at the 34-cause level, and lacked
  `Other Injuries` (140 records here, 103 in the 2013 release). `Other Cancers` is real but only
  in the finer lists, `gs_text46` and `gs_text55`; the list had been transcribed from the
  literature across two levels of PHMRC's hierarchy. v0.2.0 is read off the data, `verified:
  true`, hash `d6348b9055a37c4d`. The same check settles the old note about `AIDS with TB`: it
  too exists only at 46 and 53 causes.
- **Good for:** structured-arm plumbing on real signal. **Not for:** narrative arms, or anything
  that depends on the WHO 2012 layout.

### 2. The joined PHMRC file — in hand, and what the arms now read

The structured release and the narrative release are the same cases, and they link on `newid`.
Both halves in one file, one row per adult death: the coded questionnaire answers, the English
narrative, site, sex, age, year and IHME's gold-standard cause.

- **The two sources.** IHME's 2013 structured release, adult module,
  `IHME_PHMRC_VA_DATA_ADULT_Y2013M09D11_0.csv`, 7,841 records; and Flaxman et al. (2018),
  *A de-identified database of 11,979 verbal autopsy open-ended responses*, CC0, on OSF
  (`osf.io/xuk5q`, `PHMRC_VAI_redacted_free_text.xlsx`), translated into English with names
  replaced by tags such as `[PATIENT]`.
- **The link is `newid`, corroborated on site, sex, age and cause.** 7,580 of 7,841 structured
  records match a narrative row, and 7,545 agree on all four fields. The evidence, including
  what the join cannot establish, is written up in the Drive pack's `join_justification.md`.
- **The file:** `harness_export/out/phmrc_harness.csv` in the Drive pack, 5,798 rows, 176
  columns. The harness reads 5,648 of them: 150 are outside the study population (112 under 15,
  38 with no usable age) and are dropped at load and counted. Every record read is labelled,
  has a narrative, and carries 166 questions; all 34 causes survive the age filter.
- **Regenerate it** with the three commands in the pack's `RUN_JOIN.md`. It is record-level data
  and never enters this repository (DATA_POLICY.md); pass its path with `--data`.
- **Which arm reads what.** P3 and P4.1 read this file and nothing else. P1 and P2 read it for the
  labels and the folds, but the engine is given **IHME's own adult questionnaire file**
  (`data/raw/IHME_PHMRC_VA_DATA_ADULT_Y2013M09D11_0.csv`, `--phmrc-questionnaire`), because
  openVA's PHMRC converter looks for PHMRC's own column names. The gold-standard columns and the
  679 `word_*` narrative stems are dropped as that file is read, so nothing the engine sees carries
  a cause. The two files agree on ids: this file's `sid` is that file's `newid`.
- **The fold file** is `data/folds/phmrc_adult_gs34_v1.csv`, committed because
  `phmrc_adult_gs34` is a public label space (DATA_POLICY.md).
- **What it is not.** The instrument is the PHMRC questionnaire, not WHO 2012, so it exercises
  the structured and narrative arms on real signal but says nothing about the WHO 2012 layout.
  InterVA-5's knowledge base was partly trained on half of PHMRC, so P1 is not a clean
  out-of-sample test here.

### 3. The format twin — synthetic, built

A synthetic dataset with the layout, size and structure of the RHSP data, shaped by the anchor
study's published tables. For each of 1,564 adult deaths it has the raw WHO 2012 questionnaire
answers, an English narrative and a physician cause, in one file laid out like IHME's
gold-standard file, with a codebook. It also has the InterVA-4 indicators converted from those
answers with pyCrossVA's rules. It exists so every arm can run end to end before real data
arrives. **Its performance numbers mean nothing and are never reported.**

- **Build it:** `uv run --extra synth va synth format-twin --out <folder outside the repository>`.
- **Exactly how it is built**, every assumption, and its 22 checks:
  [stand-ins/format-twin.md](stand-ins/format-twin.md).
- **Each copy** carries a `manifest.yaml` with its seed, parameters, input and output checksums and
  check results.

### 4. A real "signal twin" — to request

Real deaths with real narratives and physician causes, recorded on WHO 2016 and convertible to
the WHO 2012 layout with pyCrossVA: HEAL-SL (Sierra Leone, via openmortality.org on reasonable
request) or SANCOD (South Africa, via the OSU advisors).

## Rules for every stand-in

1. **Adults aged 15+ only**, filtered with `va/population.py`, with excluded records counted.
2. **No record-level stand-in data in git**, synthetic included, beyond small test fixtures
   (DATA_POLICY.md). Generated datasets live outside the repository and are reproduced from
   code, a seed and a manifest.
3. **No stand-in result is a finding.** Stand-ins test the pipeline, not the hypotheses.
