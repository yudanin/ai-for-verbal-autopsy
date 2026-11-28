// The inference tool's server side: model packages, input checks, prediction runs and results.
// Every action runs a `va` command (`python -m va.cli ...`) with fixed arguments and no shell.
// The work folder (VA_WORK_DIR, default ~/va-tool) holds models/, runs/, templates/ and cache/;
// it is record-level data and lives outside the repository. A hosted model's key is passed to
// the one `va predict` process that needs it, in its environment, and is never written anywhere.
import { spawn } from "node:child_process";
import { createWriteStream } from "node:fs";
import { mkdir, readdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { homedir } from "node:os";
import path from "node:path";
import Papa from "papaparse";

const repo = path.resolve(process.env.VA_REPO_ROOT || path.join(process.cwd(), ".."));
const python =
  process.env.VA_PYTHON ||
  path.join(repo, ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
export const work = path.resolve(process.env.VA_WORK_DIR || path.join(homedir(), "va-tool"));
const builtIn = process.env.VA_BUILTIN_MODELS ? path.resolve(process.env.VA_BUILTIN_MODELS) : null;
const dirs = {
  models: path.join(work, "models"),
  runs: path.join(work, "runs"),
  templates: path.join(work, "templates"),
  cache: path.join(work, "cache"),
};
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const safeName = /^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/;
export const RESULT_FILES = [
  "predictions.csv",
  "interpretation.csv",
  "report.html",
  "manifest.json",
  "check_report.json",
] as const;
const MAX_UPLOAD = 200 * 1024 * 1024;

export type PackageSummary = {
  ok: true; name: string; pipeline: string; label_space: string; causes: number; cause_list?: string[];
  inputs: { id: string; template: string; columns: number; description: string }[];
  components: { id: string; kind: string }[]; final: string;
  abstention: { rule: string; threshold: number };
  requirements: { internet: boolean; hosted_service?: string; gpu: boolean; memory_gb?: number };
  sends_records: boolean; card: Record<string, unknown>; checks: Record<string, unknown>;
  manifest_sha256: string; derive: string | null;
  folder: string; source: "built-in" | "added";
};
export type RunState = {
  id: string; package: string; pipeline: string; title?: string; partNames?: Record<string, string>;
  createdAt: string; finishedAt?: string;
  status: "refused" | "checked" | "running" | "succeeded" | "failed";
  files: Record<string, string>; sendsRecords: boolean; error?: string;
  mode?: "live" | "batch" | "auto";
};

export class ToolError extends Error {}

function env(extra: Record<string, string> = {}) {
  const base: Record<string, string | undefined> = { ...process.env };
  delete base.VA_HOSTED_KEY; // only the one predict process that needs it ever gets a key
  delete base.ANTHROPIC_API_KEY;
  return {
    ...base,
    PYTHONUNBUFFERED: "1",
    VA_MODEL_CACHE: process.env.VA_MODEL_CACHE || dirs.cache,
    PYTHONPATH: [path.join(repo, "src"), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
    ...extra,
  } as unknown as NodeJS.ProcessEnv;
}

function runVa(args: string[], timeoutMs = 120_000): Promise<{ code: number | null; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(python, ["-m", "va.cli", ...args], {
      cwd: repo, shell: false, windowsHide: true, env: env(),
    });
    let stdout = "", stderr = "";
    child.stdout.on("data", d => { stdout += d; });
    child.stderr.on("data", d => { stderr += d; });
    const timer = setTimeout(() => child.kill(), timeoutMs);
    child.on("error", () => { clearTimeout(timer); reject(new ToolError("Python could not start: check the tool's Python environment.")); });
    child.on("close", code => { clearTimeout(timer); resolve({ code, stdout, stderr }); });
  });
}

export function localRequest(request: Request, mutation = false) {
  const url = new URL(request.url);
  const host = new URL(`${url.protocol}//${request.headers.get("host") || url.host}`);
  if (!["localhost", "127.0.0.1", "[::1]"].includes(host.hostname)) {
    throw new ToolError("The tool answers on this computer only (localhost).");
  }
  const origin = request.headers.get("origin");
  if ((mutation && !origin) || (origin && origin !== host.origin)) {
    throw new ToolError("Open the tool on localhost; requests from other pages are refused.");
  }
}

async function ensureDirs() {
  for (const dir of Object.values(dirs)) await mkdir(dir, { recursive: true, mode: 0o700 });
}

// -- packages ------------------------------------------------------------------------------

const summaries = new Map<string, { mtime: number; value: PackageSummary | { ok: false; error: string } }>();

async function checkPackage(folder: string) {
  const manifest = path.join(folder, "package.yaml");
  const mtime = (await stat(manifest)).mtimeMs;
  const cached = summaries.get(folder);
  if (cached && cached.mtime === mtime) return cached.value;
  const result = await runVa(["package", "check", "--json", folder]);
  let value: PackageSummary | { ok: false; error: string };
  try { value = JSON.parse(result.stdout.trim().split("\n").pop() || "{}"); }
  catch { value = { ok: false, error: result.stderr.trim() || "the package could not be checked" }; }
  summaries.set(folder, { mtime, value });
  return value;
}

export async function listPackages() {
  await ensureDirs();
  const found: (PackageSummary | { ok: false; error: string; folder: string; source: string })[] = [];
  for (const [root, source] of [[builtIn, "built-in"], [dirs.models, "added"]] as const) {
    if (!root) continue;
    let names: string[] = [];
    try { names = await readdir(root); } catch { continue; }
    for (const name of names.sort()) {
      const folder = path.join(root, name);
      try { await stat(path.join(folder, "package.yaml")); } catch { continue; }
      const value = await checkPackage(folder);
      found.push({ ...value, folder, source } as never);
    }
  }
  return found;
}

export async function packageByName(name: string): Promise<PackageSummary> {
  const all = await listPackages();
  const match = all.find(p => p.ok && (p as PackageSummary).name === name) as PackageSummary | undefined;
  if (!match) throw new ToolError(`No usable package named ${name}.`);
  return match;
}

/** The model name a package's card gives ("XGBoost on the coded questionnaire"), else its pipeline id. */
export function displayName(summary: PackageSummary) {
  return typeof summary.card.title === "string" && summary.card.title ? summary.card.title : summary.pipeline;
}

/** The plain names a package's card gives its parts ({ p3: "Questionnaire XGBoost" }). */
export function partNames(summary: PackageSummary): Record<string, string> {
  const names = summary.card.part_names;
  if (!names || typeof names !== "object") return {};
  return Object.fromEntries(Object.entries(names).filter(([, v]) => typeof v === "string" && v));
}

export async function templateFile(name: string, file: string) {
  const summary = await packageByName(name);
  // One folder per manifest, so a re-exported package never serves its old templates.
  const folder = path.join(
    dirs.templates,
    `${summary.name.replace(/[^A-Za-z0-9._-]/g, "_")}-${summary.manifest_sha256.slice(0, 16)}`,
  );
  try { await stat(path.join(folder, "how_to_fill_in.md")); }
  catch {
    await rm(folder, { recursive: true, force: true });
    const result = await runVa(["package", "template", summary.folder, "--out", folder]);
    if (result.code !== 0) throw new ToolError(result.stderr.trim() || "the templates could not be written");
  }
  const allowed = new Set(await readdir(folder));
  if (!allowed.has(file)) throw new ToolError("No such template file.");
  return readFile(path.join(folder, file));
}

export async function addPackage(form: FormData) {
  await ensureDirs();
  const entries = form.getAll("files").filter((f): f is File => f instanceof File);
  const paths = form.getAll("paths").map(String);
  if (!entries.length || entries.length !== paths.length) throw new ToolError("Choose a package folder.");
  const incoming = path.join(dirs.models, `.incoming-${randomUUID()}`);
  await mkdir(incoming, { mode: 0o700 });
  try {
    let total = 0;
    const parts = paths.map(p => p.split(/[\\/]/).filter(Boolean));
    // A folder chosen in the browser arrives as <folder>/<files>: drop that first level.
    const top = parts.every(p => p.length > 1 && p[0] === parts[0][0]) ? 1 : 0;
    for (let i = 0; i < entries.length; i++) {
      const rel = parts[i].slice(top);
      if (!rel.length || rel.some(seg => seg === ".." || seg === "." || seg.includes(":"))) {
        throw new ToolError("The folder holds a file name the tool does not accept.");
      }
      if ([".DS_Store", "Thumbs.db"].includes(rel[rel.length - 1])) continue;
      total += entries[i].size;
      if (total > 2 * 1024 * 1024 * 1024) throw new ToolError("The package is larger than 2 GB.");
      const target = path.join(incoming, ...rel);
      if (!target.startsWith(incoming + path.sep)) throw new ToolError("Bad file name in the package.");
      await mkdir(path.dirname(target), { recursive: true, mode: 0o700 });
      await writeFile(target, Buffer.from(await entries[i].arrayBuffer()), { mode: 0o600 });
    }
    const value = await checkPackage(incoming);
    if (!value.ok) throw new ToolError(`The package was refused: ${(value as { error: string }).error}`);
    const name = (value as PackageSummary).name;
    if (!safeName.test(name)) throw new ToolError("The package's name cannot be a folder name.");
    const target = path.join(dirs.models, name);
    try { await stat(target); throw new ToolError(`A package named ${name} is already added.`); }
    catch (e) { if (e instanceof ToolError) throw e; }
    await rename(incoming, target);
    summaries.delete(incoming);
    return name;
  } catch (e) {
    await rm(incoming, { recursive: true, force: true });
    throw e;
  }
}

// -- runs ----------------------------------------------------------------------------------

function runDir(id: string) {
  if (!uuid.test(id)) throw new ToolError("Invalid run.");
  return path.join(dirs.runs, id);
}

async function readState(id: string): Promise<RunState> {
  return JSON.parse(await readFile(path.join(runDir(id), "run.json"), "utf8"));
}

async function writeState(state: RunState) {
  const folder = runDir(state.id);
  const tmp = path.join(folder, ".run.json.tmp");
  await writeFile(tmp, JSON.stringify(state, null, 2), { mode: 0o600 });
  await rename(tmp, path.join(folder, "run.json"));
}

export async function createRun(form: FormData) {
  await ensureDirs();
  const summary = await packageByName(String(form.get("package") || ""));
  const id = randomUUID();
  const folder = runDir(id);
  await mkdir(path.join(folder, "uploads"), { recursive: true, mode: 0o700 });
  const files: Record<string, string> = {};
  const args = ["package", "check-input", summary.folder];
  for (const input of summary.inputs) {
    const file = form.get(input.id);
    if (!(file instanceof File) || file.size === 0) {
      await rm(folder, { recursive: true, force: true });
      throw new ToolError(`Choose the ${input.id} file (${input.template}).`);
    }
    if (file.size > MAX_UPLOAD) {
      await rm(folder, { recursive: true, force: true });
      throw new ToolError(`The ${input.id} file is larger than 200 MB.`);
    }
    const target = path.join(folder, "uploads", `${input.id}.csv`);
    await writeFile(target, Buffer.from(await file.arrayBuffer()), { mode: 0o600, flag: "wx" });
    files[input.id] = file.name;
    args.push(`${input.id}=${target}`);
  }
  args.push("--report", path.join(folder, "check_report.json"));
  const state: RunState = {
    id, package: summary.name, pipeline: summary.pipeline, title: displayName(summary),
    partNames: partNames(summary),
    createdAt: new Date().toISOString(),
    status: "checked", files, sendsRecords: summary.sends_records,
  };
  const result = await runVa(args, 300_000);
  if (result.code === 2) {
    state.status = "refused";
    state.error = result.stderr.trim() || "the files could not be checked";
  } else if (result.code === 1) {
    state.status = "refused";
  }
  await writeFile(path.join(folder, "check_summary.txt"), result.stdout, { mode: 0o600 });
  await writeState(state);
  return state;
}

const running = new Set<string>();

export async function startRun(id: string, options: { confirm: boolean; key?: string; mode?: string }) {
  // The key as pasted, without spaces or quotation marks around it; an Anthropic key's form.
  const key = options.key?.trim().replace(/^["']+|["']+$/g, "").trim() || undefined;
  if (key && !/^sk-ant-\S+$/.test(key)) {
    throw new ToolError("This is not an Anthropic key: an Anthropic key starts with sk-ant-.");
  }
  options = { ...options, key };
  const state = await readState(id);
  if (state.status !== "checked") throw new ToolError("This run cannot start: check the files again.");
  if (running.size) throw new ToolError("Another run is still going; wait for it to finish.");
  const summary = await packageByName(state.package);
  if (summary.sends_records && !options.confirm) {
    throw new ToolError(`Confirm that the records may be sent to ${summary.requirements.hosted_service}.`);
  }
  if (summary.sends_records && !options.key) throw new ToolError("Enter the key for the hosted model.");
  const folder = runDir(id);
  const args = ["predict", "--package", summary.folder];
  for (const input of summary.inputs) args.push(`${input.id}=${path.join(folder, "uploads", `${input.id}.csv`)}`);
  args.push("--out", path.join(folder, "result"));
  if (summary.sends_records) args.push("--send-records-to-hosted-service");
  const mode = options.mode === "batch" || options.mode === "live" ? options.mode : "auto";
  if (mode !== "auto") args.push(`--${mode}`);
  state.status = "running"; state.mode = mode; state.error = undefined;
  await writeState(state);
  running.add(id);
  const log = createWriteStream(path.join(folder, "log.txt"), { flags: "w", mode: 0o600 });
  const child = spawn(python, ["-m", "va.cli", ...args], {
    cwd: repo, shell: false, windowsHide: true,
    env: env(summary.sends_records && options.key ? { VA_HOSTED_KEY: options.key } : {}),
  });
  child.stdout.pipe(log, { end: false });
  child.stderr.pipe(log, { end: false });
  let stderr = "";
  child.stderr.on("data", d => { stderr += d; });
  const finish = async (code: number | null, message?: string) => {
    running.delete(id);
    log.end();
    const next = await readState(id);
    next.status = code === 0 ? "succeeded" : "failed";
    next.finishedAt = new Date().toISOString();
    if (code !== 0) next.error = message || stderr.trim().split("\n").slice(-3).join(" ") || "the run failed";
    await writeState(next);
  };
  child.on("error", () => void finish(null, "Python could not start."));
  child.on("close", code => void finish(code));
  return state;
}

async function maybe(file: string) {
  try { return await readFile(file, "utf8"); } catch { return null; }
}

export async function runDetail(id: string) {
  const folder = runDir(id);
  const state = await readState(id);
  const result = path.join(folder, "result");
  const check = await maybe(path.join(folder, "check_report.json"));
  const manifest = await maybe(path.join(result, "manifest.json"));
  const predictions = await maybe(path.join(result, "predictions.csv"));
  const interpretation = await maybe(path.join(result, "interpretation.json"));
  const log = (await maybe(path.join(folder, "log.txt"))) || "";
  return {
    state,
    check: check ? JSON.parse(check) : null,
    checkSummary: (await maybe(path.join(folder, "check_summary.txt"))) || "",
    manifest: manifest ? JSON.parse(manifest) : null,
    predictions: predictions
      ? (Papa.parse(predictions, { header: true, skipEmptyLines: true }).data as Record<string, string>[])
      : [],
    interpretation: interpretation ? JSON.parse(interpretation) : {},
    log: log.split("\n").filter(l => l && !l.includes("Loading weights")).slice(-40).join("\n"),
    files: RESULT_FILES.filter(() => manifest !== null),
  };
}

export async function listRuns() {
  await ensureDirs();
  const runs: (RunState & { records?: Record<string, number> })[] = [];
  for (const id of await readdir(dirs.runs)) {
    if (!uuid.test(id)) continue;
    try {
      const state = await readState(id);
      const manifest = await maybe(path.join(runDir(id), "result", "manifest.json"));
      runs.push({ ...state, records: manifest ? JSON.parse(manifest).records : undefined });
    } catch { /* an incomplete folder */ }
  }
  return runs.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}

export async function resultFile(id: string, name: string) {
  if (!(RESULT_FILES as readonly string[]).includes(name)) throw new ToolError("No such file.");
  const where = name === "check_report.json" ? runDir(id) : path.join(runDir(id), "result");
  return readFile(path.join(where, name));
}

export async function deleteRun(id: string) {
  if (running.has(id)) throw new ToolError("This run is still going.");
  await rm(runDir(id), { recursive: true, force: true });
}
