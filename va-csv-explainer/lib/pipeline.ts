import { spawn, type ChildProcess } from "node:child_process";
import { createWriteStream } from "node:fs";
import { access, mkdir, open, readFile, readdir, realpath, rename, writeFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { homedir } from "node:os";
import path from "node:path";

export type Operation = "predict" | "evaluate" | "fit";
export type Job = {
  id: string; operation: Operation; status: "running" | "succeeded" | "failed";
  startedAt: string; finishedAt?: string; exitCode?: number | null; error?: string;
};
const globalJobs = globalThis as unknown as {
  __pipelineJobs?: Map<string, Job>; __pipelineChildren?: Map<string, ChildProcess>;
  __pipelineStarting?: boolean;
};
const jobs = (globalJobs.__pipelineJobs ??= new Map());
const children = (globalJobs.__pipelineChildren ??= new Map());
const repo = path.resolve(process.env.VA_REPO_ROOT || path.join(process.cwd(), ".."));
const root = path.resolve(/*turbopackIgnore: true*/ process.env.VA_RUNS_DIR || path.join(homedir(), "va-workspace", "ui-runs"));
const python = process.env.VA_PYTHON || path.join(repo, ".venv", process.platform === "win32" ? "Scripts/python.exe" : "bin/python");
const arms = new Set(["p1", "p2", "p3", "p4.1"]);
const spaces = new Set(["rakai_study34", "phmrc_adult_gs34"]);
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

export function localRequest(request: Request, mutation = false) {
  const url = new URL(request.url);
  const host = new URL(`${url.protocol}//${request.headers.get("host") || url.host}`);
  if (!["localhost", "127.0.0.1", "[::1]"].includes(host.hostname)) throw new Error("Pipeline routes are available on localhost only.");
  const origin = request.headers.get("origin");
  if ((mutation && !origin) || (origin && origin !== host.origin)) throw new Error("Open this app on localhost; cross-origin requests are refused.");
}
function outside(candidate: string, repository: string) {
  const relative = path.relative(repository, candidate);
  return relative === ".." || relative.startsWith(`..${path.sep}`) || path.isAbsolute(relative);
}
async function workspace() {
  if (!outside(root, repo)) throw new Error("VA_RUNS_DIR must be outside the repository.");
  await mkdir(root, { recursive: true, mode: 0o700 });
  const resolved = await realpath(/*turbopackIgnore: true*/ root);
  if (!outside(resolved, await realpath(repo))) throw new Error("Output directory resolves inside the repository.");
  return resolved;
}
async function directory(id: string) {
  if (!uuid.test(id)) throw new Error("Invalid run identifier.");
  return path.join(await workspace(), id);
}
async function persist(job: Job) {
  const folder = await directory(job.id);
  const tmp = path.join(folder, ".job.tmp");
  await writeFile(tmp, JSON.stringify(job, null, 2), { mode: 0o600 });
  await rename(tmp, path.join(folder, "job.json"));
}
export async function getJob(id: string): Promise<Job> {
  if (!uuid.test(id)) throw new Error("Invalid run identifier.");
  const cached = jobs.get(id);
  if (cached) return cached;
  const loaded = JSON.parse(await readFile(path.join(await directory(id), "job.json"), "utf8")) as Job;
  if (loaded.id !== id) throw new Error("Invalid run metadata.");
  return loaded;
}
export async function configuration() {
  let ready = true;
  try { await access(python); } catch { ready = false; }
  const folder = await workspace();
  const history: Job[] = [];
  for (const id of await readdir(folder)) {
    if (!uuid.test(id)) continue;
    try { history.push(await getJob(id)); } catch { /* Ignore incomplete folders. */ }
  }
  return { ready, python, workspace: folder, jobs: history.sort((a, b) => b.startedAt.localeCompare(a.startedAt)).slice(0, 30) };
}
async function upload(form: FormData, key: string, destination: string, required: boolean, max = 100 * 1024 * 1024) {
  const file = form.get(key);
  if (!(file instanceof File) || file.size === 0) {
    if (required) throw new Error(`Choose the ${key} file.`);
    return false;
  }
  if (file.size > max) throw new Error(`${key} exceeds the upload size limit.`);
  await writeFile(destination, Buffer.from(await file.arrayBuffer()), { mode: 0o600, flag: "wx" });
  return true;
}
export async function startJob(form: FormData): Promise<Job> {
  if (globalJobs.__pipelineStarting || [...jobs.values()].some(j => j.status === "running")) throw new Error("A pipeline is already running. Wait for it to finish.");
  globalJobs.__pipelineStarting = true;
  try {
    await access(python);
    if ((await configuration()).jobs.some(j => j.status === "running")) throw new Error("An earlier run is still marked running. Inspect its process and local status before starting another.");
    const operation = String(form.get("operation")) as Operation;
    if (!["predict", "evaluate", "fit"].includes(operation)) throw new Error("Choose a supported operation.");
    const labelSpace = String(form.get("labelSpace"));
    if (operation !== "predict" && !spaces.has(labelSpace)) throw new Error("Choose a supported label space.");
    const selected = form.getAll("arms").map(String);
    if (operation === "evaluate" && (!selected.length || selected.some(a => !arms.has(a)) || new Set(selected).size !== selected.length)) throw new Error("Select one or more supported arms.");
    const model = String(form.get("model") || "").trim();
    if (operation === "predict" && !model) throw new Error("Enter the saved model folder on this computer.");
    const id = randomUUID();
    const folder = await directory(id);
    await mkdir(folder, { mode: 0o700 });
    const data = path.join(folder, "input.csv");
    await upload(form, "CSV", data, true);
    const folds = path.join(folder, "folds_v1.csv");
    const hasFolds = await upload(form, "folds", folds, operation === "fit", 20 * 1024 * 1024);
    const hasMeta = await upload(form, "metadata", path.join(folder, "folds_v1.meta.yaml"), operation === "fit", 1024 * 1024);
    if (hasFolds !== hasMeta) throw new Error("Supply both the folds CSV and its metadata YAML, or neither.");
    const args = ["-m", "va.cli"];
    if (operation === "predict") {
      args.push("predict", "--model", path.resolve(model), "--data", data, "--out", path.join(folder, "result"), "--explain");
    } else if (operation === "fit") {
      args.push("model", "fit-p3", "--data", data, "--label-space", labelSpace, "--folds", folds, "--out", path.join(folder, "model"));
    } else {
      args.push("workflow", "run", "--data", data, "--label-space", labelSpace, "--out", path.join(folder, "result"), "--arms", ...selected);
      if (hasFolds) args.push("--folds", folds);
    }
    const job: Job = { id, operation, status: "running", startedAt: new Date().toISOString() };
    jobs.set(id, job);
    await persist(job);
    const log = createWriteStream(path.join(folder, "pipeline.log"), { flags: "wx", mode: 0o600 });
    const child = spawn(/*turbopackIgnore: true*/ python, args, {
      cwd: repo, shell: false, windowsHide: true,
      env: { ...process.env, PYTHONUNBUFFERED: "1", PYTHONPATH: [path.join(repo, "src"), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) },
      stdio: ["ignore", "pipe", "pipe"],
    });
    children.set(id, child);
    child.stdout?.pipe(log, { end: false });
    child.stderr?.pipe(log, { end: false });
    const finish = async (code: number | null, error?: string) => {
      if (job.status !== "running") return;
      job.status = code === 0 && !error ? "succeeded" : "failed";
      job.exitCode = code; job.finishedAt = new Date().toISOString(); job.error = error;
      children.delete(id); log.end();
      await persist(job);
    };
    log.on("error", () => { child.kill(); void finish(null, "Cannot write the local run log."); });
    child.on("error", () => { void finish(null, "Python could not start. Check the configured Python environment."); });
    child.on("close", code => { void finish(code); });
    return job;
  } finally { globalJobs.__pipelineStarting = false; }
}
async function resultFolder(job: Job) {
  const folder = await directory(job.id);
  if (job.operation !== "evaluate") return path.join(folder, "result");
  const base = path.join(folder, "result");
  const dirs = await readdir(base, { withFileTypes: true });
  const run = dirs.find(d => d.isDirectory());
  if (!run) throw new Error("No evaluation result is available yet.");
  return path.join(base, run.name);
}
export async function jobDetails(id: string) {
  const job = await getJob(id);
  const folder = await directory(id);
  let log = "";
  try {
    // Logs remain local and are only exposed through the loopback app.
    const handle = await open(path.join(folder, "pipeline.log"), "r");
    try {
      const size = (await handle.stat()).size;
      const buffer = Buffer.alloc(Math.min(size, 24000));
      await handle.read(buffer, 0, buffer.length, Math.max(0, size - buffer.length));
      log = buffer.toString("utf8");
    } finally { await handle.close(); }
  } catch { /* Log may not exist during process startup. */ }
  let result = null;
  if (job.operation !== "fit") {
    try { result = JSON.parse(await readFile(path.join(await resultFolder(job), "manifest.json"), "utf8")); } catch { /* Not complete yet. */ }
  }
  return { job, log, result, folder, model: job.operation === "fit" && job.status === "succeeded" ? path.join(folder, "model") : null,
    orphaned: job.status === "running" && !children.has(id) };
}
export async function artifact(id: string, kind: string) {
  const job = await getJob(id);
  if (job.status !== "succeeded") throw new Error("Wait for the run to finish successfully.");
  const files = { predictions: "predictions.csv", manifest: "manifest.json" };
  if (!Object.hasOwn(files, kind) || job.operation === "fit" || (kind === "predictions" && job.operation !== "predict")) throw new Error("This artifact is not available for this operation.");
  const name = files[kind as keyof typeof files];
  return { name, content: await readFile(path.join(/*turbopackIgnore: true*/ await resultFolder(job), name)) };
}
