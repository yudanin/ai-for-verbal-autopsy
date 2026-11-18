import fs from "fs";
import path from "path";
import Papa from "papaparse";

export interface DictionaryEntry {
  column: string;
  label: string;
  description?: string;
}

// data/dictionary.csv (columns: column,label,description) maps codes such as
// FEVER or Id10019 to plain-language questions. Replace the starter file with
// the official WHO 2012 / InterVA-4 indicator list.
const DICTIONARY_PATH = path.join(process.cwd(), "data", "dictionary.csv");

let cache: Map<string, DictionaryEntry> | null = null;

function load(): Map<string, DictionaryEntry> {
  if (cache) return cache;
  cache = new Map();
  if (!fs.existsSync(DICTIONARY_PATH)) return cache;
  const parsed = Papa.parse<Record<string, string>>(fs.readFileSync(DICTIONARY_PATH, "utf8"), {
    header: true,
    skipEmptyLines: true,
  });
  for (const row of parsed.data) {
    if (!row.column) continue;
    cache.set(normalise(row.column), {
      column: row.column,
      label: row.label ?? "",
      description: row.description || undefined,
    });
  }
  return cache;
}

// ODK exports prefix question codes with their group path
// ("respondent-backgr-Id10019"), so fall back to the last path segment.
function normalise(name: string) {
  return name.trim().toUpperCase();
}

export function lookupColumn(name: string): DictionaryEntry | undefined {
  const dict = load();
  return dict.get(normalise(name)) ?? dict.get(normalise(name.split(/[-/.]/).pop() ?? name));
}

export function dictionarySize() {
  return load().size;
}
