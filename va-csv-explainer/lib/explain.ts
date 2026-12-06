import type { ColumnProfile, Dataset } from "./profile";

// Rule-based explanations. These work without any API key; the chat route
// uses them directly when Claude isn't configured.

const TYPE_TEXT: Record<string, string> = {
  empty: "always blank",
  indicator: "Y/N indicator",
  boolean: "yes/no",
  numeric: "number",
  date: "date",
  identifier: "identifier",
  categorical: "category",
  "free text": "free text (narrative)",
};

export function causeDistribution(dataset: Dataset, column: string, limit = 10) {
  const counts = new Map<string, number>();
  for (const row of dataset.rows) {
    const v = (row[column] ?? "").trim();
    if (v) counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, limit);
}

export function overview(dataset: Dataset): string {
  const p = dataset.profile;
  const byType = new Map<string, number>();
  for (const c of p.columns) byType.set(c.type, (byType.get(c.type) ?? 0) + 1);
  const documented = p.columns.filter((c) => c.dictionary).length;
  const highMissing = p.columns.filter((c) => c.missingPct >= 50 && c.type !== "indicator");

  const lines = [
    `## ${p.fileName}`,
    "",
    `**${p.rowCount.toLocaleString()} records** (one death per row) × **${p.columnCount} columns**.`,
    "",
    `**Likely format:** ${p.format.name} — *${p.format.confidence} confidence*`,
    ...p.format.reasons.map((r) => `- ${r}`),
    "",
    "**Column types**",
    ...[...byType.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([t, n]) => `- ${n} × ${TYPE_TEXT[t] ?? t}`),
  ];

  if (p.idColumn) lines.push("", `**Record ID column:** \`${p.idColumn}\``);

  if (p.causeColumns.length) {
    const main = p.causeColumns.find((c) => /text/i.test(c)) ?? p.causeColumns[0];
    lines.push(
      "",
      `**Cause-of-death columns:** ${p.causeColumns.map((c) => `\`${c}\``).join(", ")}`,
      "",
      `Top causes in \`${main}\`:`,
      "",
      "| Cause | Deaths | % |",
      "|---|---:|---:|",
      ...causeDistribution(dataset, main).map(
        ([cause, n]) => `| ${cause} | ${n} | ${((n / p.rowCount) * 100).toFixed(1)}% |`,
      ),
    );
  } else {
    lines.push("", "**No cause-of-death column found**, so this file looks like model *input*, not labelled training data.");
  }

  if (p.ageSexSummary) {
    lines.push(
      "",
      "**Age / sex breakdown (WHO 2012 indicators)**",
      "",
      "| Indicator | Records |",
      "|---|---:|",
      ...Object.entries(p.ageSexSummary).map(([k, v]) => `| ${k} | ${v} |`),
    );
  }

  lines.push(
    "",
    `**Data quality:** ${highMissing.length} columns are at least half empty` +
      (p.parseWarnings.length ? `; ${p.parseWarnings.length} parse warnings` : "") +
      ".",
    `**Dictionary coverage:** ${documented} of ${p.columnCount} columns have a plain-language description.`,
    "",
    `Try asking: *what does ${exampleColumn(p)} mean?*, *which columns are mostly empty?*, *list columns*, or *show 5 rows*.`,
  );
  return lines.join("\n");
}

export function describeColumn(c: ColumnProfile, rowCount: number): string {
  const lines = [`### \`${c.name}\``];
  if (c.dictionary) {
    lines.push(`**${c.dictionary.label}**` + (c.dictionary.description ? ` — ${c.dictionary.description}` : ""));
  } else {
    lines.push("_Not in the data dictionary yet (add it to `data/dictionary.csv`)._");
  }
  lines.push(
    "",
    `- Type: ${TYPE_TEXT[c.type] ?? c.type}`,
    `- Filled in ${c.filled} of ${rowCount} records (${c.missingPct}% blank)`,
    `- ${c.unique} distinct value${c.unique === 1 ? "" : "s"}`,
  );
  if (c.indicatorYesPct !== undefined) lines.push(`- "Yes" in ${c.indicatorYesPct}% of records`);
  if (c.numeric) lines.push(`- Range ${c.numeric.min} – ${c.numeric.max}, mean ${c.numeric.mean}`);
  if (c.dateRange) lines.push(`- From ${c.dateRange.min} to ${c.dateRange.max}`);
  if (c.topValues?.length) {
    lines.push(`- Most common: ${c.topValues.map((t) => `\`${t.value}\` (${t.count})`).join(", ")}`);
  }
  return lines.join("\n");
}

export function answerLocally(dataset: Dataset, question: string): string {
  const q = question.toLowerCase();
  const p = dataset.profile;

  const mentioned = p.columns.filter((c) => new RegExp(`\\b${escape(c.name.toLowerCase())}\\b`).test(q));
  if (mentioned.length) return mentioned.slice(0, 5).map((c) => describeColumn(c, p.rowCount)).join("\n\n");

  if (/missing|empty|blank|null/.test(q)) {
    const worst = [...p.columns].sort((a, b) => b.missingPct - a.missingPct).slice(0, 20);
    return [
      "Columns with the most blank values (for Y/N indicators, blank usually means \"no\"):",
      "",
      "| Column | Type | Blank % |",
      "|---|---|---:|",
      ...worst.map((c) => `| \`${c.name}\` | ${TYPE_TEXT[c.type]} | ${c.missingPct}% |`),
    ].join("\n");
  }

  if (/cause|diagnos|label/.test(q) && p.causeColumns.length) {
    return p.causeColumns.map((c) => describeColumn(p.columns.find((x) => x.name === c)!, p.rowCount)).join("\n\n");
  }

  const rowMatch = q.match(/(?:show|first|head|sample)\D*(\d+)?\s*rows?/);
  if (rowMatch) return sampleRows(dataset, Math.min(Number(rowMatch[1] ?? 5), 20));

  if (/columns|fields|variables|list/.test(q)) {
    return [
      "| # | Column | Type | Meaning |",
      "|---:|---|---|---|",
      ...p.columns.map(
        (c, i) => `| ${i + 1} | \`${c.name}\` | ${TYPE_TEXT[c.type]} | ${c.dictionary?.label ?? "—"} |`,
      ),
    ].join("\n");
  }

  // Only treat code-like words (gs_text34, FEVER) as column names, not "what is verbal autopsy".
  const asked = question.match(/(?:what is|what does|what's|meaning of|explain)\s+`?([A-Za-z0-9_.\-]+)`?/i);
  if (asked && /[_0-9]|^[A-Z]{3,}$/.test(asked[1])) {
    return `There's no column called \`${asked[1]}\` in this file. Type *list columns* to see them all.`;
  }

  if (/summary|overview|explain|what is|describe/.test(q)) return overview(dataset);

  return [
    "I can answer these without an AI model:",
    "- a column name, e.g. *what is gs_text34*",
    "- *which columns are mostly empty*",
    "- *what are the causes of death*",
    "- *list columns*, *show 5 rows*, *summary*",
    "",
    "For open-ended questions, start the server with an `ANTHROPIC_API_KEY` (see README).",
  ].join("\n");
}

export function sampleRows(dataset: Dataset, n: number, maxCols = 12): string {
  const cols = dataset.profile.columns
    .filter((c) => c.type !== "empty")
    .slice(0, maxCols)
    .map((c) => c.name);
  const rows = dataset.rows.slice(0, n);
  return [
    `First ${rows.length} rows, first ${cols.length} non-empty columns:`,
    "",
    `| ${cols.join(" | ")} |`,
    `|${cols.map(() => "---").join("|")}|`,
    ...rows.map((r) => `| ${cols.map((c) => (r[c] ?? "").replace(/\|/g, "\\|").slice(0, 40)).join(" | ")} |`),
  ].join("\n");
}

function exampleColumn(p: Dataset["profile"]) {
  return p.causeColumns[0] ?? p.columns.find((c) => c.dictionary && c.type !== "identifier")?.name ?? p.columns[0].name;
}

function escape(s: string) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}
