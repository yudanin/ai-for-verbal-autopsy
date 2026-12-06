"use client";

import { useEffect, useRef, useState } from "react";
import type { PackageSummary } from "@/lib/tool";
import { Modal, metricsLine, modelTitle, parseCsv } from "../modal";

type Listed = PackageSummary | { ok: false; error: string; folder: string; source: string };
type Shown = { title: string; kind: "causes"; causes: string[] } | { title: string; kind: "codebook"; rows: string[][] | null; error?: string };

function dictionaryUrl(p: PackageSummary) {
  const template = p.inputs[0]?.template ?? "main_template.csv";
  return `/api/tool/packages/${encodeURIComponent(p.name)}/template/${template.replace(".csv", "_dictionary.csv")}`;
}

export default function Models() {
  const [packages, setPackages] = useState<Listed[]>([]);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [shown, setShown] = useState<Shown | null>(null);
  const picker = useRef<HTMLInputElement>(null);

  async function load() {
    const value = await (await fetch("/api/tool/packages", { cache: "no-store" })).json();
    if (!Array.isArray(value)) throw new Error(value.error);
    setPackages(value);
  }
  useEffect(() => { load().catch(e => setError(e.message)); }, []);
  useEffect(() => { picker.current?.setAttribute("webkitdirectory", ""); }, []);

  async function showCodebook(p: PackageSummary) {
    const title = `Codebook: ${modelTitle(p)}`;
    setShown({ title, kind: "codebook", rows: null });
    try {
      const response = await fetch(dictionaryUrl(p), { cache: "no-store" });
      if (!response.ok) throw new Error((await response.json()).error);
      setShown({ title, kind: "codebook", rows: parseCsv(await response.text()) });
    } catch (e) { setShown({ title, kind: "codebook", rows: [], error: (e as Error).message }); }
  }

  // Adding a package from the page is switched off for now (the section below is commented out);
  // the code stays so it can be switched on again.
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
  void add;

  return (
    <>
      <h1>Models</h1>
      {packages.map(p => p.ok ? (
        <section key={p.folder} className="tool-step">
          <h2>{modelTitle(p)}</h2>
          <table className="tool-table"><tbody>
            {metricsLine(p) && <tr><th>Evaluation results, PHMRC dataset</th><td>{metricsLine(p)}</td></tr>}
            <tr><th>Label space</th><td>
              <button type="button" className="tool-linkbutton"
                onClick={() => setShown({ title: `Causes: ${modelTitle(p)}`, kind: "causes", causes: p.cause_list ?? [] })}>
                {p.causes} causes
              </button>
            </td></tr>
            <tr><th>Input files</th><td>
              {p.inputs.map(i => (
                <button key={i.id} type="button" className="tool-linkbutton" onClick={() => showCodebook(p)}>
                  {i.columns} columns
                </button>
              ))}
            </td></tr>
            <tr><th>Abstention</th><td>Undetermined below a top probability of {p.abstention.threshold}</td></tr>
            <tr><th>Needs</th><td>{p.sends_records ? `the internet and a key for ${p.requirements.hosted_service}` : "nothing beyond this computer"}</td></tr>
            {p.card.intended_use ? <tr><th>Intended use</th><td>{String(p.card.intended_use)}</td></tr> : null}
          </tbody></table>
        </section>
      ) : (
        <section key={p.folder} className="tool-step"><h2 className="tool-bad">Refused: {p.folder}</h2><p>{p.error}</p></section>
      ))}
      {/*
      <section className="tool-step">
        <h2>Add a package</h2>
        <p>Choose the package folder (the one holding package.yaml). It is copied into your va-tool folder and kept only if every check passes.</p>
        <input ref={picker} type="file" multiple onChange={add} disabled={busy} />
        {busy && <p className="muted">Checking the package…</p>}
        {message && <p>{message}</p>}
      </section>
      */}
      {error && <p className="tool-bad" role="alert">{error}</p>}

      <Modal open={shown !== null} onClose={() => setShown(null)} title={shown?.title}>
        {shown?.kind === "causes" && (
          shown.causes.length
            ? <ol className="tool-causes">{shown.causes.map(c => <li key={c}>{c}</li>)}</ol>
            : <p className="muted">This package does not list its causes.</p>
        )}
        {shown?.kind === "codebook" && (
          shown.error ? <p className="tool-bad">{shown.error}</p>
            : !shown.rows ? <p className="muted">Loading…</p>
              : (
                <table className="tool-table tool-codebook">
                  <thead><tr>{shown.rows[0]?.map(h => <th key={h}>{h.replaceAll("_", " ")}</th>)}</tr></thead>
                  <tbody>{shown.rows.slice(1).filter(r => r.length > 1).map((r, i) => (
                    <tr key={i}>{r.map((cell, j) => <td key={j}>{cell}</td>)}</tr>
                  ))}</tbody>
                </table>
              )
        )}
      </Modal>
    </>
  );
}
