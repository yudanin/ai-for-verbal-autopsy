import Papa from "papaparse";
import { lookupColumn, type DictionaryEntry } from "./dictionary";

export type ColumnType =
  | "empty"
  | "indicator" // Y/N style symptom flags (WHO 2012 / InterVA-4 input)
  | "boolean"
  | "numeric"
  | "date"
  | "identifier"
  | "categorical"
  | "free text";

export interface ColumnProfile {
  name: string;
  type: ColumnType;
  filled: number;
  missing: number;
  missingPct: number;
  unique: number;
  topValues?: { value: string; count: number }[];
  numeric?: { min: number; max: number; mean: number };
  dateRange?: { min: string; max: string };
  indicatorYesPct?: number;
  dictionary?: DictionaryEntry;
}

export interface FormatGuess {
  name: string;
  confidence: "high" | "medium" | "low";
  reasons: string[];
}

export interface DatasetProfile {
  fileName: string;
  rowCount: number;
  columnCount: number;
  parseWarnings: string[];
  format: FormatGuess;
  idColumn?: string;
  causeColumns: string[];
  ageSexSummary?: Record<string, number>;
  columns: ColumnProfile[];
}

export interface Dataset {
  id: string;
  profile: DatasetProfile;
  rows: Record<string, string>[];
}

// Blank, ".", "-" and "NA" all mean "no answer" in VA exports.
const MISSING = new Set(["", ".", "-", "na", "n/a", "null", "dk_missing"]);
const YES = new Set(["y", "yes", "1", "true"]);
const NO = new Set(["n", "no", "0", "false"]);

// InterVA-4 age-band and sex indicators, used to sanity-check the WHO 2012 guess.
export const WHO2012_AGE_SEX = [
  "ELDER",
  "MIDAGE",
  "ADULT",
  "CHILD",
  "UNDER5",
  "INFANT",
  "NEONATE",
  "MALE",
  "FEMALE",
];

const CAUSE_PATTERN = /(^|_)(cause|cod|gs_text\d*|va\d+|icd\d*|cause1|physician)($|_)/i;

const isMissing = (v: string) => MISSING.has(v.trim().toLowerCase());

export function parseCsv(text: string) {
  const result = Papa.parse<Record<string, string>>(text, {
    header: true,
    skipEmptyLines: "greedy",
    transformHeader: (h) => h.trim(),
  });
  const warnings = result.errors.slice(0, 5).map((e) => `Row ${e.row ?? "?"}: ${e.message}`);
  if (result.errors.length > 5) warnings.push(`…and ${result.errors.length - 5} more parse warnings`);
  return { rows: result.data, columns: result.meta.fields ?? [], warnings };
}

function profileColumn(name: string, rows: Record<string, string>[]): ColumnProfile {
  const values = rows.map((r) => (r[name] ?? "").trim()).filter((v) => !isMissing(v));
  const filled = values.length;
  const missing = rows.length - filled;
  const counts = new Map<string, number>();
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
  const unique = counts.size;
  const base = {
    name,
    filled,
    missing,
    missingPct: rows.length ? round((missing / rows.length) * 100) : 0,
    unique,
    dictionary: lookupColumn(name),
  };

  if (filled === 0) return { ...base, type: "empty" };

  const top = [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5)
    .map(([value, count]) => ({ value, count }));
  const lower = [...counts.keys()].map((k) => k.toLowerCase());

  if (lower.every((k) => YES.has(k) || NO.has(k))) {
    const yes = values.filter((v) => YES.has(v.toLowerCase())).length;
    // A column of only "Y" (no "N") is the InterVA-4 convention: blank = no.
    const indicatorStyle = lower.every((k) => k === "y" || k === "n");
    return {
      ...base,
      type: indicatorStyle ? "indicator" : "boolean",
      topValues: top,
      indicatorYesPct: round((yes / rows.length) * 100),
    };
  }

  const nums = values.map(Number);
  if (nums.every((n) => Number.isFinite(n))) {
    if (unique === filled && unique > 20 && nums.every(Number.isInteger) && /id|key|uuid/i.test(name)) {
      return { ...base, type: "identifier" };
    }
    const sum = nums.reduce((a, b) => a + b, 0);
    return {
      ...base,
      type: "numeric",
      topValues: unique <= 15 ? top : undefined,
      numeric: { min: Math.min(...nums), max: Math.max(...nums), mean: round(sum / filled) },
    };
  }

  const dates = values.map(parseDate);
  if (dates.every((d) => d !== null)) {
    const sorted = (dates as Date[]).map((d) => d.getTime()).sort((a, b) => a - b);
    return {
      ...base,
      type: "date",
      dateRange: {
        min: new Date(sorted[0]).toISOString().slice(0, 10),
        max: new Date(sorted[sorted.length - 1]).toISOString().slice(0, 10),
      },
    };
  }

  // Nearly every value distinct: an ID or a narrative. Don't list values -
  // they may be names or personal details.
  if (unique / filled > 0.9 && filled > 10) {
    const avgLen = values.reduce((a, v) => a + v.length, 0) / filled;
    return { ...base, type: avgLen > 30 ? "free text" : "identifier" };
  }

  return { ...base, type: "categorical", topValues: top };
}

function parseDate(v: string): Date | null {
  if (!/^\d{4}-\d{2}-\d{2}|^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$/.test(v)) return null;
  const d = new Date(v);
  return Number.isNaN(d.getTime()) ? null : d;
}

function guessFormat(columns: ColumnProfile[]): FormatGuess {
  const names = columns.map((c) => c.name);
  const upper = new Set(names.map((n) => n.toUpperCase()));
  const nonId = columns.filter((c) => c.type !== "identifier" && c.type !== "empty");
  const indicatorShare = nonId.length
    ? nonId.filter((c) => c.type === "indicator" || c.type === "boolean").length / nonId.length
    : 0;
  const ageSexHits = WHO2012_AGE_SEX.filter((k) => upper.has(k));
  const who2016Hits = names.filter((n) => /id10\d{3}/i.test(n)).length;
  const phmrcHits = names.filter((n) => /^(g\d|a\d|c\d|n\d)_\d/i.test(n) || /^gs_text/i.test(n)).length;

  if (ageSexHits.length >= 4 || (indicatorShare > 0.7 && columns.length > 50)) {
    const reasons = [`${round(indicatorShare * 100)}% of columns are Y/N symptom indicators`];
    if (ageSexHits.length) reasons.push(`Found InterVA-4 age/sex indicators: ${ageSexHits.join(", ")}`);
    if (columns.length >= 240 && columns.length <= 250) reasons.push(`${columns.length} columns ≈ the 245 WHO 2012 indicators + ID`);
    return {
      name: "WHO 2012 VA (InterVA-4 indicator input)",
      confidence: ageSexHits.length >= 4 ? "high" : "medium",
      reasons,
    };
  }
  if (who2016Hits > 20) {
    return {
      name: "WHO 2016 / 2022 VA questionnaire export (not WHO 2012)",
      confidence: "high",
      reasons: [`${who2016Hits} columns use the Id10xxx question codes`],
    };
  }
  const hasGoldStandard = names.some((n) => /^(gs_text\d+|va34|va46)$/i.test(n));
  if (phmrcHits > 20 || (hasGoldStandard && phmrcHits >= 3)) {
    return {
      name: "PHMRC gold-standard VA data",
      confidence: hasGoldStandard ? "high" : "medium",
      reasons: [
        `${phmrcHits} columns follow PHMRC naming (g1_, a2_, gs_text…)`,
        ...(hasGoldStandard ? ["Has gold-standard cause columns (gs_text34 / va34)"] : []),
      ],
    };
  }
  return {
    name: "Unrecognised format (assuming WHO 2012)",
    confidence: "low",
    reasons: ["Column names don't match WHO 2012, WHO 2016 or PHMRC conventions"],
  };
}

export function profileDataset(fileName: string, text: string): Omit<Dataset, "id"> {
  const { rows, columns, warnings } = parseCsv(text);
  const profiles = columns.map((c) => profileColumn(c, rows));
  const idColumn =
    profiles.find((c) => /^(id|newid|uuid|key|instanceid|meta-instanceid)$/i.test(c.name))?.name ??
    profiles.find((c) => c.type === "identifier")?.name;
  const causeColumns = profiles.filter((c) => CAUSE_PATTERN.test(c.name)).map((c) => c.name);

  const ageSexSummary: Record<string, number> = {};
  for (const key of WHO2012_AGE_SEX) {
    const col = profiles.find((c) => c.name.toUpperCase() === key);
    if (col?.indicatorYesPct !== undefined) {
      ageSexSummary[key] = Math.round((col.indicatorYesPct / 100) * rows.length);
    }
  }

  return {
    rows,
    profile: {
      fileName,
      rowCount: rows.length,
      columnCount: columns.length,
      parseWarnings: warnings,
      format: guessFormat(profiles),
      idColumn,
      causeColumns,
      ageSexSummary: Object.keys(ageSexSummary).length ? ageSexSummary : undefined,
      columns: profiles,
    },
  };
}

function round(n: number) {
  return Math.round(n * 10) / 10;
}
