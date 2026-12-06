"use client";

import Link from "next/link";
import { use, useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import type { RunState } from "@/lib/tool";

type Row = Record<string, string>;
type Part = {
  top_cause?: string; probability?: number;
  questions?: { question: string; text: string; contribution: number }[];
  sentences?: { sentence: string; drop: number }[];
  stated_reason?: string;
  split?: { against?: string; parts: Record<string, number>; constant?: number; measure: string };
};
type Detail = {
  state: RunState; check: { reasons: Record<string, number>; excluded: number } | null;
  manifest: { records: Record<string, number>; sent_to_hosted_service: boolean; hosted_service?: string } | null;
  predictions: Row[]; interpretation: Record<string, Record<string, Part>>; log: string; files: string[];
};

export default function RunPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const router = useRouter();
  const [detail, setDetail] = useState<Detail | null>(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("all");
  const [open, setOpen] = useState<string | null>(null);

  useEffect(() => {
    let stop = false;
    async function load() {
      try {
        const response = await fetch(`/api/tool/runs/${id}`, { cache: "no-store" });
        const value = await response.json();
        if (!response.ok) throw new Error(value.error);
        if (!stop) setDetail(value);
        if (!stop && value.state.status === "running") setTimeout(load, 2000);
      } catch (e) { if (!stop) setError((e as Error).message); }
    }
    void load();
    return () => { stop = true; };
  }, [id]);

  const causes = useMemo(
    () => Array.from(new Set((detail?.predictions || []).map(r => r.assigned_cause).filter(Boolean))).sort(),
    [detail],
  );
  const rows = (detail?.predictions || []).filter(r =>
    filter === "all" ? true
      : filter === "undetermined" ? r.status === "undetermined"
      : filter === "no result" ? r.status === "no result"
      : r.assigned_cause === filter,
  );

  async function remove() {
    if (!window.confirm("Delete this run and all its results from your va-tool folder? This cannot be undone.")) return;
    const response = await fetch(`/api/tool/runs/${id}`, { method: "DELETE" });
    if (response.ok) router.push("/tool/runs");
    else setError((await response.json()).error);
  }

  if (error) return <p className="tool-bad">{error}</p>;
  if (!detail) return <p className="muted">Loading…</p>;
  const { state, manifest } = detail;
  const counts = manifest?.records;

  return (
    <>
      <p><Link href="/tool/runs">← All results</Link></p>
      <h1>{state.title ?? state.pipeline}: {state.files.main}</h1>
      <p className="muted">
        Started {new Date(state.createdAt).toLocaleString()}
        {state.finishedAt ? `, finished ${new Date(state.finishedAt).toLocaleString()}` : ""}.
        {" "}Status: <span className={`tool-status ${state.status}`}>{state.status}</span>
      </p>
      {state.error && <p className="tool-bad">{state.error}</p>}
      {state.status === "running" && <pre className="tool-log">{detail.log || "Starting…"}</pre>}

      {counts && (
        <section className="tool-step">
          <h2>Summary</h2>
          <div className="tool-summary">
            <div className="tool-stats">
              <div><span className="big">{counts.predicted}</span><span>cause assigned</span></div>
              <div><span className="big">{counts.undetermined}</span><span>undetermined</span></div>
              <div><span className="big">{counts.no_result}</span><span>no result</span></div>
              <div><span className="big">{counts.excluded}</span><span>excluded by the checks</span></div>
            </div>
            {detail.files.includes("report.html") && (
              <a className="tool-go" href={`/api/tool/runs/${id}/file/report.html?view`} target="_blank" rel="noreferrer">
                <span>Open</span><span>report</span>
              </a>
            )}
          </div>
          <p className="muted">
            {manifest?.sent_to_hosted_service ? `Records were sent to ${manifest.hosted_service}.` : "No record left this computer."}
          </p>
          <p>
            Downloads: {detail.files.map(f => (
              <a key={f} className="tool-chip" href={`/api/tool/runs/${id}/file/${f}`}>{f}</a>
            ))}
          </p>
        </section>
      )}

      {detail.predictions.length > 0 && (
        <section className="tool-step">
          <h2>Each death</h2>
          <label className="tool-row"><span>Show</span>
            <select value={filter} onChange={e => setFilter(e.target.value)}>
              <option value="all">All ({detail.predictions.length})</option>
              <option value="undetermined">Undetermined</option>
              <option value="no result">No result</option>
              {causes.filter(c => c !== "Undetermined").map(c => <option key={c} value={c}>{c}</option>)}
            </select>
          </label>
          <table className="tool-table">
            <thead><tr><th>Id</th><th>Assigned</th><th>Top cause</th><th className="num">Probability</th><th>Second</th></tr></thead>
            <tbody>{rows.map(r => (
              <FragmentRow key={r.sid} row={r} open={open === r.sid} toggle={() => setOpen(open === r.sid ? null : r.sid)}
                parts={detail.interpretation[r.sid] || {}} names={state.partNames ?? {}} />
            ))}</tbody>
          </table>
        </section>
      )}

      <p><button className="tool-danger" onClick={remove} disabled={state.status === "running"}>Delete this run</button></p>
    </>
  );
}

function FragmentRow({ row, open, toggle, parts, names }: { row: Row; open: boolean; toggle: () => void; parts: Record<string, Part>; names: Record<string, string> }) {
  const status = row.status === "assigned" ? row.assigned_cause : row.status === "undetermined" ? "Undetermined" : "No result";
  return (
    <>
      <tr className="tool-clickable" onClick={toggle}>
        <td>{row.sid}</td>
        <td><span className={`tool-status ${row.status.replace(" ", "-")}`}>{status}</span></td>
        <td>{row.cause_1}</td>
        <td className="num">{row.probability_1 ? Number(row.probability_1).toFixed(3) : ""}</td>
        <td>{row.cause_2}</td>
      </tr>
      {open && (
        <tr><td colSpan={5}><Explanation row={row} parts={parts} names={names} /></td></tr>
      )}
    </>
  );
}

function Explanation({ row, parts, names }: { row: Row; parts: Record<string, Part>; names: Record<string, string> }) {
  if (row.status === "no result") return <p className="tool-bad">{row.error}</p>;
  const name = (id: string) => names[id] ?? id;
  const entries = Object.entries(parts);
  return (
    <div className="tool-explain">
      <p><strong>Top causes:</strong> {[1, 2, 3].map(k => `${row[`cause_${k}`]} (${Number(row[`probability_${k}`]).toFixed(2)})`).join("; ")}</p>
      {entries.filter(([, p]) => p.top_cause).length > 1 && (
        <p><strong>Each part's own top cause:</strong> {entries.filter(([, p]) => p.top_cause && !p.split).map(([id, p]) => `${name(id)}: ${p.top_cause} (${p.probability?.toFixed(2)})`).join("; ")}</p>
      )}
      {entries.map(([id, p]) => (
        <div key={id}>
          {p.split?.constant !== undefined && (
            <>
              <p><strong>How much each part favoured {row.cause_1} over {p.split.against}</strong> (log-odds; positive favours it):</p>
              <ul>{Object.entries(p.split.parts).map(([part, v]) => <li key={part}>{name(part)}: {v >= 0 ? "+" : ""}{v.toFixed(2)}</li>)}</ul>
            </>
          )}
          {p.questions && p.questions.length > 0 && (
            <>
              <p><strong>Questions that raised this cause's score most</strong> ({name(id)}):</p>
              <ul>{p.questions.map(q => <li key={q.question}>{q.text} (+{q.contribution.toFixed(3)})</li>)}</ul>
            </>
          )}
          {p.sentences && p.sentences.length > 0 && (
            <>
              <p><strong>Narrative sentences whose removal lowers this cause's probability most</strong> ({name(id)}):</p>
              <ul>{p.sentences.map(s => <li key={s.sentence}>{s.sentence} (−{s.drop.toFixed(3)})</li>)}</ul>
            </>
          )}
          {p.stated_reason && (
            <p><strong>{name(id)}'s stated reason</strong> (what the model said, not how it decided): {p.stated_reason}</p>
          )}
        </div>
      ))}
    </div>
  );
}
