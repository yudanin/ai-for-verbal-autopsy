# VA CSV Explainer

A chat-style web page for the AI-for-Verbal-Autopsy team. Attach a verbal autopsy CSV, get a plain-language overview, then ask follow-up questions.

Built with Next.js (React). The API routes run on the same local Node.js server, so there's nothing else to host.

## Run it locally (Windows, macOS or Linux)

Requires Node.js 20 or newer.

```bash
npm install
npm run dev
```

Open http://localhost:3000, then click 📎 or drag a CSV onto the page. Try the files in `samples/` (synthetic data, not real deaths).

### Optional: Claude for open-ended questions

Without an API key the chat answers from built-in rules: column lookups, blank values, cause distribution, sample rows and column lists. To let it answer any question, copy `.env.example` to `.env.local` and set `ANTHROPIC_API_KEY`, then restart. Claude receives the file's statistical profile plus the first 10 rows (fine for public PHMRC data; don't enable this for confidential data).

## What it detects

| Format | How |
|---|---|
| WHO 2012 / InterVA-4 input | Mostly Y/blank indicator columns, age-band indicators (ELDER … NEONATE), MALE/FEMALE |
| PHMRC gold-standard data | `g1_`, `a2_`… columns, `gs_text34` / `va34` cause columns |
| WHO 2016 / 2022 | `Id10xxx` question codes (flagged as not WHO 2012) |

For every column it works out the type (Y/N indicator, yes/no, number, date, category, ID or free text), how many values are blank, the number of distinct values and the most common ones.

## Column dictionary

`data/dictionary.csv` (`column,label,description`) turns codes into plain-language questions. It ships with a starter set of PHMRC and WHO 2012 age/sex columns. **Add the full WHO 2012 / InterVA-4 indicator list and the PHMRC codebook here.** Restart the server after editing.

## Layout

```
app/page.tsx            chat UI
app/api/analyze/route.ts  POST a CSV -> profile + overview
app/api/chat/route.ts     POST a question -> answer (rules, or Claude if configured)
lib/profile.ts          CSV parsing, column profiling, format detection
lib/explain.ts          rule-based answers
lib/dictionary.ts       loads data/dictionary.csv
```

Uploaded files are held in server memory only and are gone when the server restarts.

## Run pipelines in the web UI

On the `feature/pipeline-runner-cli` branch, this app includes a pipeline workspace at
**http://127.0.0.1:3000/pipeline** alongside the original explainer. In PowerShell:

```powershell
# From the repository root
py -m uv sync --extra classifiers --extra deploy
cd .\va-csv-explainer
npm ci
npm run dev
```

Open the pipeline page and choose:

- **Predict new records**: upload the input CSV and enter the saved P3 model directory
  on this computer. Download predictions and their run manifest after completion.
- **Fit and save P3**: upload labelled input and the approved fold CSV plus its matching
  `.meta.yaml`. The UI returns the saved model folder; “Use this model for prediction”
  fills it into the prediction form and clears the old input selection.
- **Run evaluation**: choose P1/P2/P3/P4.1 and optionally upload the approved fold pair.
  Without supplied folds, the existing runner creates new exploratory folds. P1/P2 still
  require Docker/openVA; P4.1 still requires its embedding dependencies/model.

The UI shows running/completed/failed status, local log output, evaluation stage status,
prediction and abstention counts, and downloads. The input must match the existing pipeline
schema: this UI does not automatically convert a raw PHMRC or WHO-format CSV. See
[the workflow guide](../docs/workflow-cli.md) for schema and model limitations.

Python is detected at the repository's `.venv\Scripts\python.exe` on Windows (or
`.venv/bin/python` elsewhere). If needed, set an explicit interpreter before starting Node:

```powershell
$env:VA_PYTHON = "C:\path\to\python.exe"
npm run dev
```

Optional server settings: `VA_REPO_ROOT` for the Python repository root, `VA_RUNS_DIR` for
an external output workspace. Restart Node after changing them. Uploads, logs and outputs
persist under `~/va-workspace/ui-runs` by default; the UI displays each folder's full path.
These are record-level files: delete or retain them according to the project's data policy.
Bad input can leave a partial upload folder; remove it through normal file management after
checking it is no longer used. A server restart does not cancel an already running Python
process. A prior job still marked running is treated as unconfirmed; inspect the process/logs
before removing that job folder or resetting its status. Do not start duplicate work blindly.

This is a local, single-operator UI, not a hosted multi-user service. The development/start
scripts bind to loopback and the pipeline routes reject non-loopback hosts and cross-origin
mutations. Do not expose it through a public port or proxy. Pipeline buttons do not invoke
Claude or send uploaded data to a hosted model; the original explainer's optional Claude chat
has its separate behavior described above. The original Node-only Dockerfile runs the CSV
explainer; it does not include the Python environment required by the pipeline workspace.
Use the host setup above for the integrated UI. The CLI runner's separate Dockerfile remains
in `engines/runner/`.

Developer checks (Node 22+ for the built-in type-stripping test runner):

```bash
npm run test:pipeline
npm run typecheck
npm run build
```
