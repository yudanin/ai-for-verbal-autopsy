# The format twin

A synthetic stand-in for the partner's verbal autopsy data. This document records exactly how it is
built. Every generated copy also carries a machine-written `manifest.yaml` with its seed, its
parameters, the SHA-256 of every input and output, and the result of every check. Where this
document and a manifest disagree, the manifest describes that copy.

## What it is for, and what it is not for

**For:** running every arm, P1 through P7, end to end before real data exists. It has the
layout, size and structure of the data the partner will send, so it exercises adapters, format
conversion, folds, abstention, out-of-fold matrices, fusion wiring and reports on the same
shape of input.

**Not for:** any performance number. Never compare arms on it, and never report a result from
it, for three reasons built into how it is made:

1. **P1 and P2 are favoured.** The structured answers are drawn from InterVA-4's own
   probability table, and InSilicoVA starts from the same table.
2. **Every symptom depends only on the cause.** Real symptoms are correlated with each other;
   these are not. One visible result: a woman who died of obstetric haemorrhage can be recorded
   with heavy bleeding early in pregnancy, late in pregnancy and after delivery all at once.
   Learned arms can learn the generator instead of the task.
3. **Narratives add no information beyond the structured answers.** They are written from the
   answers. Fusion should therefore show about zero gain, which makes the twin a null test for
   the fusion wiring — and nothing more.

## Status

Version 2.1.0 — all five stages built and tested.

| Stage | Produces | Code |
|---|---|---|
| 1. Record skeleton | Site, year, sex, age, physician-review status, physician cause | `src/va/synth/skeleton.py` |
| 2. WHO 2012 indicators | The 245 InterVA-4 indicators for each record, as drawn | `src/va/synth/indicators.py` |
| 3. Narratives | One English narrative per record, or none | `src/va/synth/narratives.py` |
| 4. WHO 2012 questionnaire | The answers to 248 WHO 2012 questions, and the indicators pyCrossVA converts them to | `src/va/synth/questionnaire.py` |
| 5. Build | One data file laid out like IHME's gold-standard file, its codebook, 22 checks, `manifest.yaml` | `src/va/synth/build.py` |

### What changed in 2.1.0

Two review findings on the generator, both in stage 3. Nothing else moved, and that was checked
against a 2.0.0 copy: `who2012_indicators.csv`, `generator_indicators.csv`, `generator_truth.csv`
and the codebook are byte-identical, and in the data file every column except `narrative` is
identical row for row. The narratives themselves change, so a copy built with 2.0.0 must be
rebuilt rather than kept beside one built with 2.1.0.

- **Which absences a narrative states is now drawn at random.** Only three are stated, and the
  candidates were walked in a fixed order, so the first names took nearly every slot: over the
  2.0.0 build, chest pain was denied 642 times and weight loss 143, ranked by the alphabet. The
  candidates are now shuffled first, and the ten counts lie between 288 and 479, ordered by how
  often each symptom is coded absent.
- **The number of records without a narrative is now exact.** It was a coin per record, so the
  realised share moved with the seed and check 13 had to allow a 3-sigma tolerance — a sound build
  failed about three times in a thousand seeds and exited 1. The count is now
  `round(narrative_missing_rate x records)`, and which records they are is still random.

### What changed in 2.0.0

Version 1.0.0 wrote the 245 InterVA-4 indicators as the structured data. The partner will most likely
send the raw WHO 2012 questionnaire answers instead, one column per question. Version 2.0.0
writes those:

- **One data file laid out like IHME's gold-standard file, plus a codebook**, replaces
  `records.csv`, `narratives.csv` and the drawn indicators.
- **`who2012_indicators.csv` is now converted from the data file** with pyCrossVA's rules. It
  holds what a pipeline gets from the raw answers. The indicators as drawn move to
  `generator_indicators.csv`, which no pipeline reads.
- **Stages 1–3 are unchanged.** With the same seed, the records, drawn indicators and narratives
  are identical to 1.0.0.

## How to build it

```bash
uv run --extra synth va synth format-twin --out "<folder outside the repository>"
```

- **The first run downloads three pinned files** into `~/.cache/va/inputs` (or `VA_CACHE_DIR`) and
  refuses them unless their SHA-256 matches. `--no-download` uses the cache only.
- **It refuses to write inside the repository** (DATA_POLICY.md) or into a folder that already
  has files in it (`--overwrite` replaces them).
- **It exits non-zero if any check fails**, and the output folder's `README.md` then says not to
  use it.
- It takes about two seconds.

## Inputs

| Input | Source | Version | SHA-256 | Licence |
|---|---|---|---|---|
| Study shape | Nabukalu et al. 2026, Tables 1–3 and S2, transcribed into `src/va/synth/study_shape.yaml` | doi:10.1371/journal.pgph.0006223 | recorded per build | Published figures |
| Cause crosswalk | `src/va/synth/crosswalk_interva4.yaml` | this repository | recorded per build | MIT |
| InterVA-4.03 probability table | `data/probbase3.rda`, `verbal-autopsy-software/InterVA4` | commit `4de267ace80eb2a8abd99b29fd2b7f72ef6bc741` | `4f77666e9c71007c8c95048cb2b4007844260e3ba55fe068c3598999d6829beb` | GPL-3 |
| WHO 2012 indicator list and conversion rules | `2012WHO_to_InterVA4.csv`, `verbal-autopsy-software/pyCrossVA` | commit `63f5afcd918a0ddc7defde88f66bdb2e8a81a150` | `ca4cd2d578bbb0f58b3a642ad9510739d716c1442bb892b882da36a86b0fcc88` | GPL-3.0 |
| WHO 2012 questionnaire columns (header only) | `2012WHO_mock_data_1.csv`, `verbal-autopsy-software/pyCrossVA` | commit `63f5afcd918a0ddc7defde88f66bdb2e8a81a150` | `9fc3c42b2082b68e0f0c55969c000e2313202ceb21e23fa180e6179cbf0de45b` | GPL-3.0 |

The three GPL files are never copied into this MIT-licensed repository; they are fetched at build
time. The study shape was transcribed from `pdftotext -layout` output of the published PDF and is
checked against every total the tables print; it has not yet been re-read against the PDF by a
person (`checked_against_pdf_by_a_person: false`).

## Parameters

| Parameter | Default | What it controls | Basis |
|---|---|---|---|
| `seed` | 20260913 | Every random choice, in all stages | — |
| `undetermined` | 236 | Reviewed deaths labelled Undetermined | S2 Table; see stage 1 |
| `max_age` | 90 | Upper age of the open 50+ band | Assumption |
| `indicator_missing_rate` | 0.02 | Share of absent indicators coded missing | **Placeholder** until the partner's rate is known |
| `max_redraws` | 20 | Redraws allowed for a record with no symptom | — |
| `narrative_missing_rate` | 0.10 | Share of records with no narrative, applied as an exact count | **Placeholder** until the partner's rate is known |
| `max_symptoms` | 10 | Most symptom sentences in one narrative | Assumption |
| `negation_rate` | 0.5 | Chance each common absent symptom is stated as absent | Assumption |
| crosswalk `hiv`, `malaria` | `h`, `h` | InterVA-4 prior settings used to split combined causes | High HIV and malaria prevalence, as for Uganda |

## Stage 1: the record skeleton

### Target shape

| | Site A | Site B | Source |
|---|---|---|---|
| Records | 1,037 | 527 | Table 1 |
| Physician-reviewed | 876 | 0 | Tables 1 and 2 |
| Undetermined, among reviewed | 236 (default) | — | S2 Table |
| Years | 2013–2021 by year | 2014–2017 and 2019–2021 by year | Table 1 |
| Sex × age band | 6 cells | 6 cells | Table 2 |
| Cause mix | Physician-review CSMF by sex, 34 causes | Site A's (assumption) | Table 3 |

### Algorithm

1. **Split each site into parts whose two marginals are both published.**
   - Site A reviewed (876): years from Table 1's PCVA column; sex × age band from Table 2's
     "VA and a physician review CoD" columns.
   - Site A unreviewed (161): Table 1's VA column minus its PCVA column; Table 2's VA columns minus
     its reviewed columns. Every difference is checked to be non-negative.
   - Site B (527): the VA columns.
2. **Pair years with sex × age cells.** Expand both into lists, shuffle each independently, pair
   in order. Both published marginals are exact; their joint distribution is independent.
3. **Split the undetermined deaths between the sexes** in proportion to reviewed deaths, by
   largest remainder: 123 men, 113 women.
4. **Assign latent causes.** For each part and sex, shuffle the members. In the reviewed part the
   first *k* (from step 3) form the undetermined group; elsewhere there is one group. For each
   group of size *m*, apportion *m* across the 34 causes by largest remainder, expand and shuffle.
5. **Give maternal causes to women aged 15–49 only.** Within each group, maternal causes are paired
   with women in the 15–29 and 30–49 bands before any other cause is placed. No count changes.
   Without this step about two in three maternal deaths would land on women aged 50 or over,
   whose pregnancy indicators InterVA-4's own rules clear.
6. **Set the physician cause.** Unreviewed: none. Reviewed undetermined: `Undetermined`. Reviewed
   determinate: the latent cause.
7. **Draw ages** uniformly within each band; the 50+ band runs to `max_age`.
8. **Assign record ids** after shuffling each site: `SA-00001…`, `SB-00001…`.

### Cause fractions

For each sex, Table 3's percentages are **rescaled within each broad group** to its published
broad total, then **normalised** to sum to 1. This matters in one place: Table 3's nine male
external-cause rows sum to 21.46%, while its broad row says 18.57% and the broad rows sum to
exactly 100%. The broad totals are kept.

## Stage 2: WHO 2012 indicators

### How InterVA-4.03's table is read

Following InterVA4's R code at the pinned commit (`R/InterVA.R`):

- **A 246 × 81 character matrix.** Row 0 holds cause priors. Rows 1–245 are the 245 indicators
  in input order, matching the WHO 2012 indicator list name for name. The one spelling that
  differs, `sk_les` versus `SKIN_LES`, is checked explicitly.
- **Columns 0–12 describe each indicator:** code, name, description, eight "don't ask"
  indicators, one "ask if" indicator, an occurrence grade.
- **Columns 13–15 are pregnancy states, 16–75 the 60 causes, 76–80 circumstances of death.**
- **Letter grades convert** as I = 1, A+ = 0.8, A = 0.5, A− = 0.2, B+ = 0.1, B = 0.05,
  B− = 0.02, C+ = 0.01, C = 0.005, C− = 0.002, D+ = 0.001, D = 0.0005, D− = 0.0001,
  E = 0.00001, N = 0.
- **The HIV and malaria settings replace three priors:** `B_HIVAIDS`, `B_MALAR` and `B_SICKLE`.

### The cause crosswalk

`crosswalk_interva4.yaml` links each study cause to InterVA-4.03 causes. **It is marked
`verified: false`:** written by hand by matching names to the table's cause codes. The anchor
study's S1 table is the authority and has not been obtained.

- **28 study causes link to one InterVA-4 cause each.**
- **Six link to several**, and a death gets one of them in proportion to InterVA-4's prior:
  - HIV/AIDS/TB → `B_HIVAIDS`, `B_TB_PUL`
  - Cardiac disease → `B_CARD_AC`, `B_STROKE`, `B_CARD_OU` (the study list has no stroke row)
  - Other and unspecified NCD → `B_NCD_OU`, `B_COPD`, `B_ASTHM` (no chronic respiratory row)
  - Other and unspecified maternal CoD → `B_MAT_OU` and the six named maternal causes the study list
    does not show separately
  - Transport accident → `B_ACC_TRF`, `B_ACC_TRO`
  - Other and unspecified external CoD → `B_EXT_OU`, `B_FORCE`
- **13 InterVA-4 causes are not used:** five with no study row that are rare in adults (measles,
  tetanus, pertussis, haemorrhagic fever, sickle cell), and eight perinatal, congenital or
  stillbirth causes. Each has its reason in the file.

The loader refuses the crosswalk unless every study cause and every one of the 60 InterVA-4
causes is accounted for exactly once.

### Algorithm, per record

1. **Pick an InterVA-4 cause** for the latent study cause, weighted by prior.
2. **Set the demographic indicators from the skeleton:** ADULT (15–49), MIDAGE (50–64) or ELDER
   (65+); MALE or FEMALE; for women aged 15–49, the maternal age group.
3. **Draw every other indicator independently**, Bernoulli with P(indicator | cause).
4. **Apply InterVA-4's skip rules to a fixed point.** A present indicator with any present "don't
   ask" indicator is cleared; a present indicator whose "ask if" indicator is absent sets it.
   This also clears every neonatal and birth indicator for adults.
5. **Redraw if no symptom is present** (positions 22–222, which InterVA-4 requires), up to
   `max_redraws` times.
6. **Code the values as openVA's WHO 2012 input:** `Y` present, empty absent, `.` missing. Missing
   replaces absent values only, never present ones or demographics — InterVA reads missing and
   absent alike, so no InterVA result can change.

## Stage 3: narratives

**No local language model was available, so narratives come from templates.** They are
deterministic given the seed. A language-model rewrite can replace `render_narrative()` later
without changing anything around it.

### What goes into a narrative

In this order:

1. an opening with age and sex — "A 45-year-old man died.";
2. illness duration or sudden death, history items, and alcohol, smoking or marriage;
3. up to `max_symptoms` present symptoms, in random order, with an occasional "Later," "Then" or
   "After that," — the order carries no information;
4. up to three common symptoms coded absent (never missing), each stated with probability
   `negation_rate` — "He did not have a fever." The ten candidates are shuffled before the cut,
   so the three do not always come from the same end of the list;
5. injuries, then care-seeking, then treatment.

When a specific indicator is present, its general parent is not repeated: "She had a fever for
less than 2 weeks" replaces "She had a fever."

### Sentences

About 120 indicators have a hand-written sentence. The rest follow one rule: "History of X"
becomes "had a history of X", "Mother …" becomes "She …", symbols are spelled out, otherwise
"had X". A test renders every indicator's sentence for both sexes and fails on broken English,
unexpanded abbreviations, stray capitals, or a child sentence that assumes its parent was
mentioned.

### The leakage check

The narrative is never given the cause. The build fails if any narrative:

- contains wording that states a cause of death — "died of", "died from", "cause of death",
  "diagnos…", "physician", "verbal autopsy"; or
- contains a word from a study cause name — generic words such as "other" or "disease" excluded —
  that none of that record's own indicator sentences contains.

"She had a history of liver disease" is allowed: it comes from an indicator and is equally visible
in the structured data.

A record has no narrative with probability `narrative_missing_rate`.

## Stage 4: the WHO 2012 questionnaire

### Why

The partner collected its data with the WHO 2012 questionnaire. The most likely delivery is the
questionnaire's answers, one column per question, not InterVA-4's 245 indicators. A pipeline that
needs indicators must then convert the answers first. This stage writes the answers, so the twin
exercises that conversion too.

### Column set and coding

The partner's export header is not known yet. Until it is, the column set is **the header of pyCrossVA's
mock WHO 2012 export**, and the conversion rules are **pyCrossVA's WHO 2012 to InterVA-4
mapping**. Both are pinned.

- **Question columns are named by question id**, such as `3B310` ("Did (s)he vomit?"), in the mock
  export's order.
- **Answers are `yes`, `no` or `dk`** (don't know). The coding also allows `ref` (refused); the twin
  never writes it.
- **An empty cell means the question was not asked.**
- **Two header cells are not written:** `Not Found`, which is not a question, and the second of two
  `3D460` columns. pandas, and so pyCrossVA, reads only the first of a repeated column. This leaves
  **248 questions**.

### How pyCrossVA converts answers to indicators

From `configuration.py` (`CrossVA.process`) and `mappings.py` at the pinned commit:

- **Each of the 245 mapping rows sets one indicator.** The indicator is present when the answer
  equals the row's condition exactly (`Yes` is not `yes`) and the row's prerequisite indicator is
  present.
- **Every condition is `yes`**, except for `MTTV`, which is present when `3D460` is `no`.
- **An empty answer is NA**, and InterVA-4 output counts NA as absent. `dk` and `ref` are absent
  too.

`to_indicators()` does exactly this. A check confirms that `who2012_indicators.csv` equals this
conversion of the data file, read back from disk.

### Algorithm, per record

1. **Answer each question the mapping reads, from the drawn indicators:**
   - present indicator: the condition (`yes`, or `no` for `3D460`);
   - absent indicator coded missing: `dk`;
   - absent indicator: the opposite answer.
2. **Leave a question empty when it would be skipped** and its indicator is absent. It is skipped
   when pyCrossVA's prerequisite is absent, or when InterVA-4's rules skip it: a "don't ask"
   indicator is present, or the "ask if" indicator is absent. Demographic questions are never
   skipped, because a form computes them from age and sex. A present indicator is always answered.
3. **Answer the five questions the mapping does not read:**

| Question | Answer |
|---|---|
| `1A110B` Was the deceased female? | Same as `1A110` |
| `3B320` Vomit coffee grounds or bright red blood? | The drawn `BL_VOMIT`; empty when there was no vomiting |
| `3B370A` Protruding abdomen for less than 2 weeks? | The drawn `AC_SWAB`; empty when there was no abdominal distension |
| `3E600` Injured by a fire arm? | `no` after any injury, else empty — carries no information |
| `3E610` Injured from a stab, cut or pierce? | `no` after any injury, else empty — carries no information |

### Where the round trip loses information

Converting the answers back does not give the drawn indicators in every record. The cause is
pyCrossVA's mapping, not the twin, so real data converted the same way has the same losses:

- **`BL_VOMIT` is read from `3B310`, the vomiting question.** After conversion it always equals
  `VOMITING`. The blood-in-vomit question `3B320` is not read.
- **`AC_SWAB` is read from `3B360`, the abdominal distension question.** After conversion it always
  equals `SWE_ABD`. The duration question `3B370A` is not read. When the record also has
  `CH_SWAB`, the converted record has both, and InterVA-4's own cleaning then clears `AC_SWAB`.
- **`PEND_6W` requires `DEL_6WKS`**, but InterVA-4's rules do not ask `PEND_6W` when `DEL_6WKS` is
  present. After conversion `PEND_6W` is never present.

`lossy_indicators()` finds such indicators from the mapping itself: an indicator read from another
indicator's question, or one whose pyCrossVA prerequisite is not InterVA-4's "ask if" indicator.
It finds 11. The other eight did not differ in this build: `MAGEGP1`–`3` and `DIED_D1`, `DIED_D23`,
`DIED_D36`, `DIED_W1` agree for every adult by construction, and `MEASRASH` was never drawn. A
check fails the build if any indicator outside the 11 changes.

## Stage 5: outputs

Written to the chosen folder. CSV files are UTF-8 with Unix (LF) line endings.

| File | Contents | Pipelines may read |
|---|---|---|
| `format_twin_who2012.csv` | One row per death: 9 context columns, 248 WHO 2012 answers, the narrative | Yes |
| `format_twin_who2012_codebook.csv` | One row per column of the data file | Yes |
| `who2012_indicators.csv` | `ID` and the 245 InterVA-4 indicators, converted from the data file with pyCrossVA's rules | Yes |
| `manifest.yaml` | Seed, parameters, inputs, outputs, checks, environment | Yes |
| `generator_truth.csv` | `record_id`, `latent_cause`, `interva4_cause`, `indicator_redraws` | **No** |
| `generator_indicators.csv` | `ID` and the 245 indicators as stage 2 drew them | **No** |
| `README.md` | What the folder is, and whether its checks passed | — |

### The data file

Laid out like IHME's gold-standard file: one row per death, context and label columns first, one
column per question, and the open narrative last.

| Column | Contents |
|---|---|
| `sid` | Record id: `SA-00001…` or `SB-00001…` |
| `study` | Always `format-twin` |
| `site` | `site_a` or `site_b` |
| `module` | Always `adult` |
| `physician_reviewed` | 1 if a physician reviewed the death, else 0 |
| `physician_cause` | One of the 34 causes or `Undetermined`; empty when not reviewed |
| `year` | Year of death |
| `sex` | `male` or `female` |
| `age_years` | Age at death in years |
| `3E100` … `3G110` | The 248 WHO 2012 answers, in the mock export's order |
| `narrative` | English narrative; empty when there is none |

**The context column names are this generator's.** The partner's names are not known yet. The mock export
has only age-group questions (15–49, 50–64, 65+), so `age_years` is needed for the anchor study's
15–29 and 30–49 bands.

### The codebook

Its first five columns follow IHME's codebook: `variable`, `question`, `module`, `type`,
`coding`. IHME's `full`, `short`, `hce` and `default` columns describe PHMRC's own instrument
versions and are left out. Two columns are added: `interva4_indicators`, the indicators pyCrossVA
reads from that question, and `note`.

### Files no pipeline reads

`generator_truth.csv` is kept apart because, for undetermined and unreviewed records, the latent
cause is exactly the label the real study does not have. `generator_indicators.csv` is kept apart
because it holds the values the narratives were written from, including the three indicators the
conversion loses. A check confirms that no truth column appears in a file a pipeline reads.

## The 22 checks

Every build runs these on what it wrote. The manifest records each result. Checks 14–22 read the
files back from disk.

**Stage 1 — shape**

1. Records match the published totals.
2. Records per year match Table 1.
3. Records per sex and age band match Table 2.
4. Undetermined deaths match the parameter and are all reviewed.
5. Every record is an adult in its age band.
6. Maternal causes only for women aged 15–49.

**Stage 2 — indicators as drawn**

7. Drawn indicator values use WHO 2012 coding (`Y`, empty, `.`).
8. Demographic indicators agree with age and sex.
9. Drawn indicators already satisfy InterVA-4's skip rules.
10. No neonatal or birth indicator is present for any adult.
11. Every record has at least one symptom InterVA-4 will accept.

**Stage 3 — narratives**

12. No narrative gives the cause away.
13. The records without a narrative are the parameter's share exactly.

**Stage 4 — questionnaire**

14. The data file's columns are the codebook's variables: context, the WHO 2012 questions in the
    mock export's order, then the narrative.
15. Answers use WHO 2012 export coding (`yes`, `no`, `dk`, or empty when not asked).
16. Converted sex and age-group indicators agree with the sex and age columns.
17. Converted indicators differ from the drawn ones only where pyCrossVA's mapping cannot carry
    them.
18. `who2012_indicators.csv` is exactly pyCrossVA's conversion of the data file.
19. Every record still has a symptom InterVA-4 will accept after conversion.

**Stage 5 — files**

20. Record ids are unique and agree across files.
21. Each narrative in the data file is the one stage 3 wrote for that record.
22. Generator truth is absent from every file a pipeline reads.

## Every assumption in one place

| Assumption | Why | Effect |
|---|---|---|
| All 236 undetermined deaths are among the 876 reviewed | The paper does not say; at least 75 must be | About 640 determinate labels; `undetermined=` generates the other reading |
| Undetermined deaths split by sex in proportion to reviewed deaths | Not published | 123 men, 113 women |
| Year independent of sex and age band | Only marginals published | No year–age pattern |
| Age uniform within band; 50+ capped at 90 | Only bands published | Too many very old deaths |
| Site B uses site A's cause mix | No physician review there | Site B looks like site A |
| Maternal causes only for women 15–49 | Pregnancy indicators are cleared outside that age | Consistent maternal deaths |
| Undetermined deaths draw from the same cause mix | Symptoms need a cause | Undetermined deaths are as informative as others |
| Crosswalk written by hand, unverified | S1 table not obtained | Some study causes may draw symptoms from the wrong InterVA-4 cause |
| Combined causes split by InterVA-4 prior (HIV `h`, malaria `h`) | No study-specific split | e.g. HIV/AIDS/TB is 71% `B_HIVAIDS`, 29% `B_TB_PUL` |
| Indicators independent given cause | InterVA-4's own model | Unrealistic symptom combinations |
| Missing indicators and missing narratives at placeholder rates | The partner's rates unknown | Replace when the partner reports them |
| Template narratives from the record's own indicators | No local language model | Stiff English; no information beyond the indicators |
| The partner sends raw WHO 2012 answers, with the columns and coding of pyCrossVA's mock export | The partner's export header not obtained | Names, order or coding may differ; only the adapter should need to change |
| Answers are `yes`, `no`, `dk` or empty; never `ref` | Refusal rate unknown | Refusals are not exercised |
| A skipped question is empty; an asked question never is | WHO 2012 skip logic, as InterVA-4 and pyCrossVA encode it | About two in three cells are empty |
| `3E600` and `3E610` are `no` after any injury | No InterVA-4 indicator to draw them from | They carry no information |
| Context column names (`sid`, `physician_cause`, `age_years`, …) | The partner's names not known | Rename in the adapter once known |

## The v2.1.0 build

Seed 20260913, all defaults. **All 22 checks passed.**

| | Value |
|---|---|
| Records | 1,564 (site A 1,037, site B 527) |
| Physician-reviewed | 876, of which 236 Undetermined |
| Symptom redraws | 2 records needed one; every record ends with at least one symptom |
| Records with a narrative | 1,408 (156 without, the parameter's share exactly) |
| Narrative length | median 64 words; 10% under 40, 10% over 88; longest 129 |
| Data file | 258 columns: 9 context, 248 questions, 1 narrative |
| Answers over all records and questions | 64.6% empty, 29.4% `no`, 5.5% `yes`, 0.5% `dk` |
| Per record | median 86 questions answered, 14 of them `yes` |
| Round-trip differences | `BL_VOMIT` in 211 records, `AC_SWAB` in 74, `PEND_6W` in 9; no other indicator |
| Converted records InterVA-4's cleaning will change | 55, each by clearing `AC_SWAB` because `CH_SWAB` is present |

Its exact file checksums are in the copy's `manifest.yaml`.

## Regenerating

The same generator commit, seed, parameters, input checksums and numpy version reproduce
identical files; a test builds twice and compares them. numpy does not promise identical random
streams across releases, so the manifest records the numpy version used.
