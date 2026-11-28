"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import type { RunState } from "@/lib/tool";

type Listed = RunState & { records?: Record<string, number> };

export default function Runs() {
  const [runs, setRuns] = useState<Listed[] | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    fetch("/api/tool/runs", { cache: "no-store" })
      .then(r => r.json())
      .then(value => { if (!Array.isArray(value)) throw new Error(value.error); setRuns(value); })
      .catch(e => setError(e.message));
  }, []);
  return (
    <>
      <h1>Results</h1>
      <p className="muted">Every run kept in your va-tool folder, newest first.</p>
      {error && <p className="tool-bad">{error}</p>}
      {runs && !runs.length && <p>No runs yet. <Link href="/tool">Start one.</Link></p>}
      {runs && runs.length > 0 && (
        <table className="tool-table">
          <thead><tr>
            <th>Started</th><th>Pipeline</th><th>File</th><th>Status</th>
            <th className="num">Assigned</th><th className="num">Undetermined</th>
            <th className="num">No result</th><th className="num">Excluded</th><th>Sent out</th>
          </tr></thead>
          <tbody>{runs.map(run => (
            <tr key={run.id}>
              <td><Link href={`/tool/runs/${run.id}`}>{new Date(run.createdAt).toLocaleString()}</Link></td>
              <td>{run.title ?? run.pipeline}</td>
              <td>{run.files.main}</td>
              <td><span className={`tool-status ${run.status}`}>{run.status}</span></td>
              <td className="num">{run.records?.predicted ?? ""}</td>
              <td className="num">{run.records?.undetermined ?? ""}</td>
              <td className="num">{run.records?.no_result ?? ""}</td>
              <td className="num">{run.records?.excluded ?? ""}</td>
              <td>{run.sendsRecords ? "yes" : "no"}</td>
            </tr>
          ))}</tbody>
        </table>
      )}
    </>
  );
}
