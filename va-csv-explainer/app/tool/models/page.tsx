"use client";

import { useEffect, useRef, useState } from "react";
import type { PackageSummary } from "@/lib/tool";

type Listed = PackageSummary | { ok: false; error: string; folder: string; source: string };

export default function Models() {
  const [packages, setPackages] = useState<Listed[]>([]);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const picker = useRef<HTMLInputElement>(null);

  async function load() {
    const value = await (await fetch("/api/tool/packages", { cache: "no-store" })).json();
    if (!Array.isArray(value)) throw new Error(value.error);
    setPackages(value);
  }
  useEffect(() => { load().catch(e => setError(e.message)); }, []);
  useEffect(() => { picker.current?.setAttribute("webkitdirectory", ""); }, []);

  async function add() {
    const files = Array.from(picker.current?.files || []);
    if (!files.length) return;
    setBusy(true); setError(""); setMessage("");
    try {
      const form = new FormData();
      for (const file of files) {
        form.append("files", file);
        form.append("paths", (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name);
      }
      const response = await fetch("/api/tool/packages", { method: "POST", body: form });
      const value = await response.json();
      if (!response.ok) throw new Error(value.error);
      setMessage(`Added ${value.name}: every check passed.`);
      await load();
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); if (picker.current) picker.current.value = ""; }
  }

  return (
    <>
      <h1>Models</h1>
      <p className="muted">Each pipeline is a model package: a folder the tool checks in full (every file's hash, the label space, the input layout, the library versions) before it lists it.</p>
      {packages.map(p => p.ok ? (
        <section key={p.folder} className="tool-step">
          <h2>{typeof p.card.title === "string" ? p.card.title : p.pipeline} <span className="muted">({p.pipeline}, {p.name}, {p.source})</span></h2>
          <p>{String(p.card.description || "")}</p>
          <table className="tool-table"><tbody>
            <tr><th>Label space</th><td>{p.label_space} ({p.causes} causes)</td></tr>
            <tr><th>Input files</th><td>{p.inputs.map(i => `${i.template} (${i.columns} columns)`).join(", ")}</td></tr>
            <tr><th>Abstention</th><td>Undetermined below a top probability of {p.abstention.threshold}</td></tr>
            <tr><th>Needs</th><td>{p.sends_records ? `the internet and a key for ${p.requirements.hosted_service}` : "nothing beyond this computer"}</td></tr>
            <tr><th>Release check</th><td>{describeChecks(p.checks)}</td></tr>
            {p.card.intended_use ? <tr><th>Intended use</th><td>{String(p.card.intended_use)}</td></tr> : null}
          </tbody></table>
        </section>
      ) : (
        <section key={p.folder} className="tool-step"><h2 className="tool-bad">Refused: {p.folder}</h2><p>{p.error}</p></section>
      ))}
      <section className="tool-step">
        <h2>Add a package</h2>
        <p>Choose the package folder (the one holding package.yaml). It is copied into your va-tool folder and kept only if every check passes.</p>
        <input ref={picker} type="file" multiple onChange={add} disabled={busy} />
        {busy && <p className="muted">Checking the package…</p>}
        {message && <p>{message}</p>}
      </section>
      {error && <p className="tool-bad" role="alert">{error}</p>}
    </>
  );
}

function describeChecks(checks: Record<string, unknown>) {
  const parts: string[] = [];
  const holdout = checks.holdout_check as Record<string, unknown> | undefined;
  if (holdout) {
    const each = "records" in holdout ? [holdout] : Object.values(holdout);
    const worst = Math.max(...each.map(c => Number((c as Record<string, unknown>).largest_difference || 0)));
    parts.push(`refit reproduces the evaluated model's holdout predictions (largest difference ${worst.toExponential(1)})`);
  }
  const e2e = checks.end_to_end_check as Record<string, unknown> | undefined;
  if (e2e) parts.push(`end to end: largest difference ${Number(e2e.largest_difference).toExponential(1)}, ${e2e.top_cause_changed} top causes changed`);
  return parts.join("; ") || "not recorded";
}
