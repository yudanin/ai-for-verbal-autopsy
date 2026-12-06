# WHO 2012 → WHO 2016 conversion

P1 (InterVA-5) and P2 (InSilicoVA) read WHO 2016 indicators. Our data file holds WHO 2012
questionnaire answers, and `codeVA` refuses WHO 2012 input for InterVA-5. `va convert who2016`
writes the indicators both engines read, from the data file.

Code: `src/va/convert/who2016.py`. Tests: `tests/test_convert_who2016.py`.

The same reader also takes pyCrossVA's **PHMRC short-form** mapping
(`--source phmrc-short`), verified cell for cell against pyCrossVA itself. **Do not use that path
for a result:** on PHMRC's published data the mapping is defective, and P1 over it scores 0.135
agreement. The measurements are at the end of this page, and P1 and P2 read PHMRC data through
openVA's own PHMRC mode instead (docs/decisions.md, `phmrc-conventional-arms-train`).

## How to run it

```bash
uv sync --extra dev --extra openva
uv run va convert who2016 --data <data file> --label-space study34
```

PowerShell:

```powershell
uv sync --extra dev --extra openva
uv run va convert who2016 --data <data file> --label-space study34
```

| Option | Effect |
|---|---|
| `--out <file>` | Where to write. Default: `who2016_indicators.csv` beside the data file. Must be outside the repository |
| `--codebook <file>` | Check the data file's columns against its codebook |
| `--overwrite` | Replace an existing indicator file. Without it, the command refuses |
| `--no-download` | Use only the cached pinned inputs |

The first run downloads two pinned files into `~/.cache/va/inputs` (or `VA_CACHE_DIR`). If a
download fails on a network with a TLS proxy, download the file from the URL in the error and put
it in the cache folder under the name the error gives; its SHA-256 is still checked.

## Output

| File | Contents |
|---|---|
| `who2016_indicators.csv` | `ID`, then InterVA-5's 353 indicators in InterVA-5's order. One row per record in the study population. Codes: `y` present, `n` absent, `.` missing. UTF-8, LF line endings. Record-level data: never in git |
| `who2016_indicators.meta.yaml` | Converter version, SHA-256 of the data file and of the output, the pinned inputs, aggregate counts, the 107 indicators with no source. No record ids |

## Inputs

Both inputs are GPL-licensed. They are downloaded into the cache and never copied into this
repository.

| Input | Source | Pinned to | Used for |
|---|---|---|---|
| `2012WHO_to_InterVA5.csv` | `verbal-autopsy-software/pyCrossVA` | commit `63f5afc`, SHA-256 `24ec93aa…` | The conversion rules |
| `RandomVA5.rda` | `verbal-autopsy-software/InterVA5` | commit `d984367`, SHA-256 `62e3ab03…` | InterVA-5's column order |

The full hashes are in `WHO2012_TO_INTERVA5` and `INTERVA5_SAMPLE` in the code. The format twin
already uses pyCrossVA at the same commit.

## Rules

The conversion follows pyCrossVA's `CrossVA.process` at the pinned commit:

1. `dk`, `ref` and an empty answer (question not asked) are NA.
2. A rule `eq yes` gives 1 for `yes`, 0 for any other answer, NA for NA.
3. A prerequisite is the value of an earlier indicator. The rule gives 0 if the answer or the
   prerequisite is 0, NA if either is NA, else 1. The mapping has seven prerequisites: the four
   neonatal age groups (`i022h`–`i022k`) need `i022g` (died under 28 days), and the three female
   age groups (`i022l`–`i022n`) need `i019b` (female).
4. Several rules for one indicator combine as "any": 1 if one gives 1, else 0 if one gives 0,
   else NA.
5. An indicator with no WHO 2012 source stays NA.

Three choices go beyond pyCrossVA's defaults. Each one is checked by a test.

| Choice | Why |
|---|---|
| NA is written as `.` (missing), never `n` (absent) | InSilicoVA treats missing and absent differently. Writing `n` would tell it that 107 symptoms were asked about and denied. InterVA-5 reads both the same way, so one file serves both engines |
| Columns in InterVA-5's order, read from `RandomVA5` | `InterVA5()` checks columns by position. On a mismatch it only warns and renames the column, so a wrong order would silently read one symptom as another |
| `i183o` is written as `i183a` | pyCrossVA and InterVA-5 name this indicator differently. InterVA-5 and InSilicoVA apply the same rename themselves |

The converter refuses:
- a data file that lacks a question the rules read;
- an answer that is not `yes`, `no`, `dk`, `ref` or empty;
- a rule other than `eq yes`;
- a prerequisite that is not an earlier indicator;
- any difference between the mapping's indicators and InterVA-5's.

## What the conversion loses

| Item | Count |
|---|---|
| WHO 2016 indicators InterVA-5 reads | 353 |
| Set from a WHO 2012 question | 246 (from 237 questions) |
| No WHO 2012 source, always missing | 107 |

The mapping has 111 rows with no source (some indicators have more than one). 85 say "not found in
2012 questionnaire". 23 name a close WHO 2012 question but do not map it (for example, paralysis
of one side of the body). We do not add rules of our own: a hand-made rule would make P1/P2
differ from what other pyCrossVA users, and possibly the anchor study, ran.

InSilicoVA removes an indicator that is missing in every record. The meta file lists the sourced
indicators that are missing in every record of a given data file.

## Verification

| Check | Status |
|---|---|
| Output identical to pyCrossVA's own `transform` with the same mapping, cell by cell | Done on the format twin (2.0.0): no cell differs. pyCrossVA was run in a separate environment, not added to this project |
| InterVA-5 and InSilicoVA accept the file through `codeVA(data.type = "WHO2016")` | Not yet done. Needs the openVA container (P1/P2 engine work) |
| The anchor study used the same conversion | **Unknown.** Ask the data partner. Until confirmed, every output carries `verified: false` |

## The PHMRC short-form path, and why it is not used for a result

pyCrossVA ships `PHMRCShort_to_InterVA5.csv` at the commit this repository already pins, so the same
reader can convert the PHMRC questionnaire to WHO 2016 indicators and keep P1 and P2 untrained. It
was built, measured, and rejected on 2026-09-27.

**Our conversion is exactly pyCrossVA's.** pycrossva installed from the pinned commit, run on the
same 5,647 records, agrees on **all 1,987,744 cells** — every indicator, including the cells that
hold several codes at once and every blank. Two things to know if you repeat that check: pyCrossVA
returns the record ids in an `ID` **column**, not the index, and it aligns positionally, so the
input frame needs `reset_index(drop=True)` or the rows silently mismatch.

**The mapping is defective on this data, in three ways.**

| What | Why | Effect |
|---|---|---|
| Duration rules fire on `0` | "No symptom" is written as duration `0`, and every `lt`/`le` rule is satisfied by it. The companion yes/no columns cannot gate them: they are constant (`4` for every record) | "Born before the eighth month" is yes for **98.7%** of adult deaths, "stiff neck under a week" 97.3%, "abdominal mass under 2 weeks" 96.2%, "pregnant under 6 months" 98.4%, "protruding abdomen under 2 weeks" 90.3%, "severe abdominal pain under 2 weeks" 89.1% |
| A missing code read as an answer | `i199a` "pain in the upper abdomen" comes from `adult_2_63 eq 9`, and 9 is the not-applicable code: 5,493 of the 5,681 records with no abdominal pain carry it | yes for 72.1% |
| `i098o` duplicates `i077o` | both come from `adult_5_1`, so every injury is called accidental | 2,230 records answer yes to the injury question and only 38% of them died of an injury |

This is not a mismatch with IHME's release: pyCrossVA's own sample PHMRC data writes `0` in those
duration columns too.

**What it does to P1.** Whole-file diagnostics, no folds:

| `i098o` | top-1 agreement | CSMF accuracy | Road Traffic on top |
|---|---:|---:|---:|
| as pyCrossVA writes it | 13.5% | 0.328 | 1,767 of 5,638, median probability 0.999 |
| never claimed | 15.7% | 0.329 | under 104 |
| derived from the self-inflicted question | 13.1% | 0.347 | 1,317 |

Of the 1,767 Road Traffic records, 1,020 had no injury type recorded at all and 599 had the
road-traffic indicator explicitly `n`. Fixing `i098o` alone does not rescue it: with that indicator
blank the engine puts Other Non-communicable Diseases on 48% of the file instead.

For comparison, the published InterVA-4 run on the same PHMRC adults gives road traffic **1.51%**
(Byass 2014, BMC Medicine 12:23, Table 4), using that paper's own WHO 2012 correspondence rather
than pyCrossVA's mapping.

**Why we did not repair it.** The point of P1 and P2 is the standard tooling faithfully applied.
Repairing three defects — and auditing the remaining 240 rules — would have made the baseline our
own work, and a baseline nobody would defend is not worth beating. openVA's PHMRC mode needs no
cross-instrument mapping and scores 0.277 agreement and 0.653 CSMF accuracy on the same data.
