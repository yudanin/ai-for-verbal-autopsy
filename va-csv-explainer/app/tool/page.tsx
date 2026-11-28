"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import type { PackageSummary, RunState } from "@/lib/tool";

type Listed = PackageSummary | { ok: false; error: string; folder: string };
type Check = {
  refused: boolean;
  files: { input_id: string; rows: number; refused: string[] }[];
  accepted: number; excluded: number; reasons: Record<string, number>;
};
const CENTS = { batch: 0.02, live: 0.04 }; // per death, estimated from the P6.2.2 run

export default function NewRun() {
  const router = useRouter();
  const [packages, setPackages] = useState<Listed[]>([]);
  const [chosen, setChosen] = useState<string>("");
  const [run, setRun] = useState<RunState | null>(null);
  const [check, setCheck] = useState<Check | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [key, setKey] = useState("");
  const [confirm, setConfirm] = useState(false);
  const [mode, setMode] = useState<"auto" | "live" | "batch">("auto");

  useEffect(() => {
    fetch("/api/tool/packages", { cache: "no-store" })
      .then(r => r.json())
      .then((value: Listed[] | { error: string }) => {
        if (!Array.isArray(value)) throw new Error(value.error);
        setPackages(value);
        const first = value.find(p => p.ok) as PackageSummary | undefined;
        if (first) setChosen(first.name);
      })
      .catch(e => setError(e.message));
  }, []);

  const pkg = packages.find(p => p.ok && (p as PackageSummary).name === chosen) as PackageSummary | undefined;

  function reset(next?: string) {
    if (next !== undefined) setChosen(next);
    setRun(null); setCheck(null); setError(""); setConfirm(false);
  }

  async function checkFiles(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true); setError(""); setCheck(null);
    try {
      const form = new FormData(event.currentTarget);
      form.set("package", chosen);
      const response = await fetch("/api/tool/runs", { method: "POST", body: form });
      const value = await response.json();
      if (!response.ok) throw new Error(value.error);
      setRun(value);
      const detail = await (await fetch(`/api/tool/runs/${value.id}`, { cache: "no-store" })).json();
      setCheck(detail.check);
      if (value.error) setError(value.error);
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  async function start() {
    if (!run) return;
    setBusy(true); setError("");
    try {
      const response = await fetch(`/api/tool/runs/${run.id}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm, key, mode }),
      });
      const value = await response.json();
      if (!response.ok) throw new Error(value.error);
      setKey("");
      router.push(`/tool/runs/${run.id}`);
    } catch (e) { setError((e as Error).message); setBusy(false); }
  }

  const records = check?.accepted ?? 0;
  const batch = mode === "batch" || (mode === "auto" && records >= 100);
  const cost = (records * (batch ? CENTS.batch : CENTS.live)).toFixed(2);

  return (
    <>
      <h1>New run</h1>
      <section className="tool-step">
        <h2>1. Choose a pipeline</h2>
        <div className="tool-cards">
          {packages.map(p => p.ok ? (
            <label key={p.name} className={`tool-card ${p.name === chosen ? "chosen" : ""}`}>
              <input type="radio" name="pipeline" checked={p.name === chosen} onChange={() => reset(p.name)} />
              <strong>{p.pipeline}</strong>
              <span>{String(p.card.description || p.name)}</span>
              <span className="muted">
                {p.sends_records
                  ? `Needs the internet and your key for ${p.requirements.hosted_service}`
                  : "Runs offline on this computer, free"}
              </span>
            </label>
          ) : (
            <div key={p.folder} className="tool-card refused">
              <strong>Refused package</strong><span className="muted">{p.error}</span>
            </div>
          ))}
          {!packages.length && !error && <p className="muted">Loading the packages…</p>}
        </div>
      </section>

      {pkg && (
        <section className="tool-step">
          <h2>2. Fill in the template</h2>
          <p>
            {pkg.inputs.length === 1 ? "This pipeline needs one file" : `This pipeline needs ${pkg.inputs.length} files`},
            {" "}in the exact layout of the files the model was trained on. Download the templates,
            fill one row per death, and save as CSV UTF-8 (comma delimited).
          </p>
          <ul className="tool-downloads">
            {pkg.inputs.map(input => (
              <li key={input.id}>
                <a href={`/api/tool/packages/${encodeURIComponent(pkg.name)}/template/${input.template}`}>{input.template}</a>
                {" "}({input.columns} columns) and{" "}
                <a href={`/api/tool/packages/${encodeURIComponent(pkg.name)}/template/${input.template.replace(".csv", "_dictionary.csv")}`}>its dictionary</a>
              </li>
            ))}
            <li><a href={`/api/tool/packages/${encodeURIComponent(pkg.name)}/template/how_to_fill_in.md`}>How to fill it in</a></li>
          </ul>
        </section>
      )}

      {pkg && (
        <form className="tool-step" onSubmit={checkFiles} onChange={() => { if (run) { setRun(null); setCheck(null); } }}>
          <h2>3. Upload and check</h2>
          {pkg.inputs.map(input => (
            <label key={input.id} className="tool-file">
              <span>{input.id === "main" ? "Main file" : "Raw-answers file"} ({input.template})</span>
              <input type="file" name={input.id} accept=".csv,text/csv" required />
            </label>
          ))}
          <button type="submit" disabled={busy}>{busy && !run ? "Checking…" : "Check the files"}</button>
          <p className="muted">Nothing is predicted or sent anywhere until you start the run below.</p>
        </form>
      )}

      {check && (
        <section className="tool-step">
          <h2>Check report</h2>
          {check.files.map(f => (
            <div key={f.input_id}>
              <p><strong>{f.input_id}</strong>: {f.rows} records, {f.refused.length ? "refused" : "read"}</p>
              {f.refused.length > 0 && <ul className="tool-bad">{f.refused.map(r => <li key={r}>{r}</li>)}</ul>}
            </div>
          ))}
          {!check.refused && (
            <>
              <p><strong>{check.accepted}</strong> records will be predicted, <strong>{check.excluded}</strong> excluded.</p>
              {Object.keys(check.reasons).length > 0 && (
                <table className="tool-table"><thead><tr><th>Reason</th><th>Records</th></tr></thead>
                  <tbody>{Object.entries(check.reasons).map(([r, n]) => <tr key={r}><td>{r}</td><td className="num">{n}</td></tr>)}</tbody>
                </table>
              )}
            </>
          )}
          {check.refused && <p className="tool-bad">Nothing will run. Fix the file and check again.</p>}
        </section>
      )}

      {run && check && !check.refused && run.status === "checked" && pkg && (
        <section className="tool-step">
          <h2>4. Run</h2>
          {pkg.sends_records && (
            <div className="tool-hosted">
              <p>
                This pipeline sends each of the {records} records (the questionnaire answers and the
                narrative) to <strong>{pkg.requirements.hosted_service}</strong>. Estimated cost about
                ${cost} ({batch ? "batch: half price, answers can take up to a day, usually within an hour" : "live: answers as they come"}).
              </p>
              <label className="tool-row">
                <span>Mode</span>
                <select value={mode} onChange={e => setMode(e.target.value as typeof mode)}>
                  <option value="auto">Automatic (batch from 100 records)</option>
                  <option value="live">Live</option>
                  <option value="batch">Batch</option>
                </select>
              </label>
              <label className="tool-row">
                <span>Your key</span>
                <input type="password" value={key} onChange={e => setKey(e.target.value)} autoComplete="off" placeholder="sk-ant-…" />
              </label>
              <p className="muted">The key is used for this run only and is never saved.</p>
              <label className="tool-confirm">
                <input type="checkbox" checked={confirm} onChange={e => setConfirm(e.target.checked)} />
                I confirm that these records may be sent to {pkg.requirements.hosted_service}.
              </label>
            </div>
          )}
          <button onClick={start} disabled={busy || (pkg.sends_records && (!confirm || !key))}>
            {busy ? "Starting…" : `Run ${pkg.pipeline} on ${records} records`}
          </button>
        </section>
      )}

      {error && <p className="tool-bad" role="alert">{error}</p>}
    </>
  );
}
