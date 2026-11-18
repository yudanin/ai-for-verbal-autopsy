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
