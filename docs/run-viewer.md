# Run viewer

The run viewer is a web page for the team. It opens on a table of the pipelines, one row per
pipeline (a prompted pipeline has one row per language model), with the newest run's records,
agreement, coverage, CSMF accuracy, CCCSMF and ECE. Click a row and the run's metadata and
results load under the table; the Run dropdown under the table lists that pipeline's other runs.

It is a static site on GitHub Pages. Since 2026-12-16 (`viewer-open-summaries`) the run
summaries are open: the site is built with `--open`, and anyone with the link can read the page
without a code. The per-record tables of the prompted runs stay encrypted with an access code;
the page asks for the code when one is loaded and decrypts it in the browser. A site built
without `--open` encrypts the summaries too, and the page asks for the code first. The page asks
search engines not to list it (`noindex, nofollow`).

## What the page shows

The pipelines table:

- **Rows.** The newest run of each pipeline under each prompt version: a prompted pipeline
  has a row per model and, for each model, a row per prompt it ran with. The Method/Model cell names the engine, the
  language model, or the classifier family that selection kept (for a run whose fits kept
  different families: the holdout model's family and how many fits kept it).
- **Prompt.** For a prompted pipeline, the prompt file's version as a link. It opens a window
  with the system message as sent, the cause list filled in, and the user message template.
  The window names the file and the hash the run recorded.
- **Figures.** One scoring rule on one record set, chosen above the table: answer-always on the
  pooled outer folds at first; anchor-0.4 and the holdout are the other choices. A third switch
  picks the CSMF formula: resampled over 500 random cause mixes (ours, the default, the figure H5
  is decided on) or the test records' natural cause mix (Chu 2025, also LA-VA's), for comparison
  with published figures. Both use Murray's formula on the averaged probability vectors and
  Flaxman's 0.632 chance constant; the natural one saturates on stratified folds.
- **Order.** Best agreement first, and that row is selected when the page opens. A click on a
  column heading sorts by it; a second click reverses the order. A pipeline with no figure for
  the record set goes last.
- **Stand-in data.** The stand-in banner is above the table as well as in the run's details.

**Confusion matrices.** A chart dot's tip ends with a "Confusion matrix" link. It opens a window
with that run's matrix: rows are the true (physician) cause, columns the cause assigned, the run's
top cause under "answer always", so every death has one and the diagonal over the deaths is the
run's agreement. Switches pick the record set (pooled outer folds; the confirmation set while the
page shows it), the level (34 causes, 11 WHO 2022 groups, 5 Chu 2025 Level 3 groups) and the cells
(% of the row, the default, or counts). Cells are shaded green by their share of the row, the
diagonal is outlined, and at 34 causes the causes are ordered by WHO group with a line between
groups. A grouped level adds up the probabilities in each group before the top group is taken, as
the scores do, so it is not the 34-cause matrix added up. Below "How to read this" in the
hypothesis tests, a link downloads every dot's matrices as one Excel file
(`va-confusion-matrices.xlsx`): an About tab, then one tab per run with each set and level as
counts, row totals, deaths assigned correctly and their share. The page writes the file in the
browser from the summary; nothing else is downloaded.

For each run:

| Section | Content |
|---|---|
| Stand-in banner | Only for a run on stand-in data, such as the format twin. Its numbers are not results and must never be reported. |
| Metadata | Model, version, config hash, fold scheme, label space, data file, labelled and holdout counts, folds, and the arm's configuration (for P4.1: the embedder, the search, and what a record with no narrative gets). |
| Results against the physician cause | Agreement, coverage, agreement on answered records, CSMF accuracy and CCCSMF (on 500 resampled cause compositions, the H5 figure), the same two on the records' natural composition (descriptive only: any calibrated model scores near 1 there on a stratified fold), CCC and ECE. One row per policy (answer always, anchor cutoff 0.4), for the pooled outer folds and the holdout. |
| Classifier families | For an arm that selects a classifier (P4.1): the best agreement of each family in each fit, with a mark on the family that was chosen, and a chart of the mean. |
| Prompted model (P5, P6.2.1, P6.2.2, each per model: `-ministral3-14b`, `-medgemma-27b`, `-gemma4-26b-a4b`) | For a fusion arm also the verbalisation rules with their hashes, a sample user message per rule filled from a fabricated record, and a table of the A6 selection in each fit (agreement and resampled CSMF accuracy per rule, the comparator and its CSMF accuracy, the rule chosen). The prompt version and hash, the model and its revision, the server's fingerprint, the pinned decoding, the answer rule, the prompt text itself (it holds no data), and per fit how many records were asked, answered from the cache, retried, failed or had no narrative, with tokens and backend minutes; the repeatability check's result when it has been run. |
| Records (P5, P6.2.1, P6.2.2; public data only) | Loaded on demand from `records/<config hash>.enc` — one file per run, so only the arm on screen is downloaded — when the site was built with `--records`: one row per labelled record the run scored — record id, fold and word count, sex, age and site; the narrative; the model's top cause with its probability and every cause it listed; the physician's cause; whether the top or a listed cause matches; how the answer went (answered, cut off at the token budget, abstained with every probability 0, no narrative, not in the cache) and whether it was retried; the model's one-sentence rationale, with its reasoning folded under it. Filters by physician cause, match and answer status; a text search over narrative and rationale; ordering by record id, confidence or narrative length; 50 rows a page, with the top-cause match rate of the rows selected. |
| Engine fits (P1, P2) | The engine's per-fit record: sampler settings, minutes inside the engine, and per fit the training and scored counts, the chain length as it ended, how often openVA extended it, the convergence verdict, any cause accepted as imprecise by name, and whether the fit was read back from an earlier run. When an allowance was used, a note says what it means and which fits it covered. |
| Selection in each fit | The chosen candidate, its agreement, the minutes the fit took (selection plus refit; a dash for runs made before this was recorded), and any failures or warnings. |
| Candidates | Every candidate with its agreement in each fit and the mean. |
| What each fit leaned on | For an arm whose features have names (P3): each fold's pseudo-R² and baseline agreement, the smoothing the pseudo-R² used and what it covered, then one row per question with its drop in each fold, the mean and how many folds listed it. Coefficients follow when the chosen family is penalised regression. |

Each pipeline is named and described from the table in [pipelines.md](pipelines.md). The `i`
marks explain a field or a column: hover over one, or move to it with the keyboard. Escape
closes the box.

The importance numbers are measured on each outer fold's **test** records, so they say what a
fit leaned on rather than what it memorised. A question's columns are shuffled as one block. Two
questions carrying the same information will both look unimportant, because shuffling one leaves
the other — the page says so beside the table, together with two more limits: agreement over a
fold's records moves in steps of about one point, so the order is readable and small differences
are not; and the shuffle breaks the questionnaire's skip logic.

The family and candidate scores are **selection scores**: the agreement on the selection folds
inside each fit. Only the chosen candidate goes on to the outer folds and the holdout, so only
it has scores in the results table.

A P4.1 run stored before 2026-09-15 kept only its best five candidates, not the score of each
family. For such a run the page says that its selection log predates per-family scores, and
shows no family or candidate table.

## What the site holds

Aggregates only, as [DATA_POLICY.md](../DATA_POLICY.md) requires for anything that leaves the
machine. `va/report.py` writes the summary:

- provenance: model, version, config hash, fold scheme hash, label space;
- the data file's name and record counts;
- scores for both policies, pooled over the outer folds and on the holdout;
- the arm's configuration and selection log, without per-record values;
- confusion matrices (`va/metrics/confusion.py`): counts of deaths by true and assigned cause, for
  the pooled outer folds and the holdout at each cause level;
- what each fit leaned on (`importance.json`): question names, their drop in agreement, the
  pseudo-R² and the smoothing behind it. Group names and counts only — no record takes part in it.

A summary holds no record id, no narrative and no per-record prediction. A test checks that no
record id appears in it.

**The `records/` folder is the one exception**, for public data only (DATA_POLICY.md; decision
`viewer-phmrc-records`). `va/records.py` builds one row per scored record of each prompted arm —
the narrative, the physician's cause, the model's answer and its words from the local answer
cache — and `va site build --records` encrypts each run's table under the same code into
`records/<config hash>.enc` (about 20 MB a run). The build refuses any label space outside
`PUBLIC_LABEL_SPACES`. The page keeps the code in memory after sign-in so it can open a run's
file when the "Load the records table" button is pressed; the code is never written into the
page or stored. Every build removes the tables of earlier builds first.

## Build the site

The site is built outside the repository. Node.js 18 or newer is needed; it encrypts with the
same WebCrypto calls the page uses, so no Python package is added.

```bash
uv run va site build --data <data file> --label-space study34 --folds <fold file> \
    --results <result store> --out ~/work/va-site
```

`--open` writes the summaries unencrypted as `data.json` instead of `data.enc`. The live site
is built this way. Without `--records`, an open build needs no code.

`--records` adds the per-record tables of the prompted arms' answers (`records/<config
hash>.enc`), read from the answer cache (`--cache`, default `~/.cache/va/llm`). Public label
spaces only. They are always encrypted with the code.

`--data-url <link>` makes the data file's name on the page a link. Give one only for a file
that everyone with the access code may open, such as a Drive file that Drive itself protects.
Never link record-level study data.

The command asks for the code twice, or once when the code opens the last build (its
`data.enc`, or in an open build one of its record tables). It does not print the code or write it
anywhere. In a
script, pass the code in the `VA_SITE_CODE` environment variable instead. Do not put the code
in a command line, a file, a commit, an issue or a pull request.

The command:

1. reads the data file and the fold file, and checks that they match;
2. summarizes every run stored under that fold scheme;
3. encrypts the summary (PBKDF2-SHA256 with 600,000 iterations, then AES-256-GCM, with a new
   salt and IV each build), and the record tables the same way; with `--open` the summary is not
   encrypted;
4. decrypts what it encrypted and checks that it matches;
5. writes `index.html`, `data.enc` (or `data.json` with `--open`) and `.nojekyll`, and the
   `records/` folder when asked. The other form of the summary is removed.

To look at the site before it is published:

```bash
python -m http.server --directory ~/work/va-site
```

Then open http://localhost:8000. The page cannot load `data.json` or `data.enc` when it is
opened as a file.

## Publish the site

The site is published from its own `gh-pages` branch, which holds only the three site files.
It never goes on `main`.

1. In the repository settings, open **Pages**. Set the source to **Deploy from a branch**,
   branch `gh-pages`, folder `/ (root)`. A private repository needs a paid GitHub plan for
   Pages. On the free plan GitHub refused this repository with "Your current plan does not
   support GitHub Pages for this repository"; with GitHub Pro (taken on 2026-09-16) it works.
   The site is at https://yudanin.github.io/ai-for-verbal-autopsy/.
2. Publish the built folder from the repository, as a single fresh commit that replaces the
   branch (not a commit on top of the old ones):

   ```bash
   scripts/publish_viewer.sh ~/work/va-site --dry-run   # builds the commit, pushes nothing
   scripts/publish_viewer.sh ~/work/va-site
   ```

   The script stages the site folder into a temporary index and commits it with git's
   plumbing, so no second working folder for `gh-pages` is needed (until 2026-10-09 one was
   kept at `~/work/va-pages`). The dry run says whether the files differ from what is live.

   **If the push keeps breaking** (`error: RPC failed; curl 55 Send failure: Broken pipe`, or a
   TLS error or a reset connection, as on 2026-11-14 with a 270 MB site), publish in parts:

   ```bash
   scripts/publish_viewer.sh ~/work/va-site --batched
   ```

   The files go up in pushes of at most about 25 MB, each tried up to 6 times, as commits on a
   temporary branch, `gh-pages-upload`. If the script stops, run it again: it carries on from
   what that branch holds and does not send those files again. It then makes the same single
   fresh commit on GitHub through the API, using the files already there, moves `gh-pages` to
   it, and deletes the temporary branch. This step needs the GitHub CLI (`gh`), signed in. A
   local commit cannot be pushed for it: git would send every file once more, since it does
   not count files the remote has only through an unrelated commit. `PUBLISH_BATCH_KB` and
   `PUBLISH_TRIES` change the push size and the number of tries.

   Every build encrypts the per-record tables afresh (about 20 MB a run), so a commit per
   build would add that much to the repository's history each time, and the history lives in
   the Drive checkout. Old builds have no value: the store rebuilds any of them.
   `git gc --prune=now` drops the replaced objects.
3. Give the site address and the code to the team, outside the repository.

## Without Pages

The site also lives on the `gh-pages` branch, so anyone with rights to the repository can open
it without the Pages site — before a build finishes, or if Pages is turned off:

```bash
git clone --branch gh-pages --single-branch https://github.com/yudanin/ai-for-verbal-autopsy.git va-viewer
python -m http.server --directory va-viewer
```

Then open http://localhost:8000 and enter the code. The page cannot load `data.enc` when the
file is opened directly, so the small server is needed.

## Limits

- **The page address is public.** GitHub Pages does not limit a site to the people with rights
  to the repository on this plan. In an open build anyone with the link reads every summary, by
  design. Anyone can download the record tables (and `data.enc` in a locked build); the code is
  their only protection. A site visible only to people with repository access needs GitHub Enterprise
  Cloud and an organization account, at a much higher price.
- **A weak code can be guessed.** Someone with a record table or `data.enc` can try codes on
  their own computer.
  The 600,000 PBKDF2 iterations slow each try, but a short code or a word with digits can
  still be found. A random code of 16 or more characters cannot be found in practice.
- **Anyone with the code sees every record table in the site.** There is one code, not one per
  person.
- **Removing access means a new code.** Build with the new code and publish. Old encrypted files
  stay in the `gh-pages` history under the old code, so also replace that history
  with a single new commit (a force-push to `gh-pages`).
- **The stand-in banner is the only guard on twin numbers.** Do not copy numbers from a
  stand-in run into a report, a slide or a message.
