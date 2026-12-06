"use client";

import { useEffect, useRef, useState } from "react";

type Operation = "predict" | "evaluate" | "fit";
type Job = { id: string; operation: Operation; status: string; startedAt: string; finishedAt?: string; exitCode?: number | null; error?: string };
type Detail = {
  job: Job; log: string; folder: string; model: string | null; orphaned: boolean;
  result: { records?: number; abstained?: number; label_space_verified?: boolean; status?: string; steps?: { name: string; status: string; returncode: number | null }[] } | null;
};
type Config = { ready: boolean; python: string; workspace: string; jobs: Job[] };
const names = { predict: "Predict new records", evaluate: "Run evaluation", fit: "Fit and save P3" };

export default function PipelinePage() {
  const [operation, setOperation] = useState<Operation>("predict");
  const [model, setModel] = useState("");
  const [config, setConfig] = useState<Config | null>(null);
  const [active, setActive] = useState<string | null>(null);
  const [detail, setDetail] = useState<Detail | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const form = useRef<HTMLFormElement>(null);

  async function refreshConfig() {
    const response = await fetch("/api/pipeline", { cache: "no-store" });
    const value = await response.json();
    if (!response.ok) throw new Error(value.error);
    setConfig(value);
    return value as Config;
  }
  useEffect(() => { refreshConfig().catch(e => setError(e.message)); }, []);
  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    async function poll() {
      try {
        const response = await fetch(`/api/pipeline/${active}`, { cache: "no-store" });
        const value = await response.json();
        if (!response.ok) throw new Error(value.error);
        if (!cancelled) setDetail(value);
      } catch (e) { if (!cancelled) setError((e as Error).message); }
    }
    void poll();
    const timer = setInterval(poll, 2000);
    return () => { cancelled = true; clearInterval(timer); };
  }, [active]);
  useEffect(() => {
    if (detail && detail.job.status !== "running") refreshConfig().catch(() => {});
  }, [detail?.job.status]);

  const running = submitting || detail?.job.status === "running";
  function choose(next: Operation) {
    setOperation(next); setError("");
    const input = form.current?.querySelector<HTMLInputElement>('input[name="CSV"]');
    if (input) input.value = "";
  }
  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(""); setSubmitting(true);
    try {
      const payload = new FormData(event.currentTarget);
      payload.set("operation", operation); payload.set("model", model);
      const response = await fetch("/api/pipeline", { method: "POST", body: payload });
      const value = await response.json();
      if (!response.ok) throw new Error(value.error || "Run could not start.");
      setDetail(null); setActive(value.id);
    } catch (e) { setError((e as Error).message); }
    finally { setSubmitting(false); }
  }

  return <main className="pipeline-app">
    <header className="pipeline-header">
      <div><a href="/" className="back-link">← CSV explainer</a><h1>VA Pipeline Workspace</h1></div>
      <span className="local-badge">Local execution</span>
    </header>
    <div className="pipeline-intro"><p>Run your data through the pipeline and inspect its results here.</p>
      <p className="subtle">For surveillance and research. Pipeline files and logs stay on this computer; these actions do not call Claude.</p></div>
    {!config?.ready && config && <div className="pipeline-notice">Python environment not found. From the repository root, run <code>py -m uv sync --extra classifiers --extra deploy</code>, then restart this UI. Expected Python: <code>{config.python}</code></div>}
    {error && <div role="alert" className="pipeline-error">{error}</div>}
    <div className="pipeline-layout">
      <section className="pipeline-controls">
        <h2>Configure a run</h2>
        <div className="operation-tabs" aria-label="Operation">
          {(Object.keys(names) as Operation[]).map(mode => <button key={mode} type="button" className={operation === mode ? "selected" : ""} aria-pressed={operation === mode} disabled={!!running} onClick={() => choose(mode)}>{names[mode]}</button>)}
        </div>
        <form ref={form} onSubmit={submit}>
          <label className="field-label">Input VA CSV<input name="CSV" type="file" accept=".csv" required disabled={!!running} /></label>
          <p className="field-help">Use the pipeline input schema. Uploading does not convert PHMRC or WHO source formats automatically.</p>
          {operation === "predict" ? <>
            <label className="field-label">Saved P3 model folder<input value={model} onChange={e => setModel(e.target.value)} placeholder="C:\\Users\\you\\va-workspace\\p3-model" required disabled={!!running} /></label>
            <p className="field-help">A folder on the computer running this UI, containing model.json and the saved estimator. If you have no model yet, choose “Fit and save P3”. Prediction does not retrain it.</p>
          </> : <>
            <label className="field-label">Label space<select name="labelSpace" disabled={!!running}><option value="study34">Study list, 34 causes</option><option value="phmrc_adult_gs34">PHMRC adult GS34</option></select></label>
            <div className="fold-fields"><label className="field-label">Approved folds CSV{operation === "evaluate" && <span className="optional">optional</span>}<input name="folds" type="file" accept=".csv" required={operation === "fit"} disabled={!!running} /></label>
              <label className="field-label">Matching folds metadata YAML{operation === "evaluate" && <span className="optional">optional</span>}<input name="metadata" type="file" accept=".yaml,.yml" required={operation === "fit"} disabled={!!running} /></label></div>
            <p className="field-help">{operation === "fit" ? "Selection and fitting exclude the approved holdout records." : "Supply both approved fold files for comparable runs. Leaving both empty builds a new fold scheme; use this only for exploratory runs."}</p>
            {operation === "evaluate" && <fieldset disabled={!!running}><legend>Pipeline arms</legend>{["p1", "p2", "p3", "p4.1"].map(arm => <label className="arm-option" key={arm}><input type="checkbox" name="arms" value={arm} defaultChecked={arm === "p3"} />{arm.toUpperCase()}</label>)}<p className="field-help">P1/P2 need Docker and the openVA engine. P4.1 needs its embedding dependencies and model download. P3 is the simplest first run.</p></fieldset>}
          </>}
          <button className="run-button" type="submit" disabled={!!running || !config?.ready}>{submitting ? "Starting…" : running ? "Pipeline running…" : names[operation]}</button>
        </form>
        <p className="field-help">Output workspace: <code>{config?.workspace || "Checking configuration…"}</code></p>
      </section>
      <section className="pipeline-results" aria-live="polite">
        <h2>Run status and results</h2>
        {!detail && <div className="empty-run"><span className="empty-icon">▶</span><h3>{active ? "Starting your run" : "Ready when you are"}</h3><p>{active ? "Waiting for Python status…" : "Choose an operation and CSV, then start a run. Progress, logs and downloads will appear here."}</p></div>}
        {detail && <>
          <div className="run-status-line"><strong>{names[detail.job.operation]}</strong><span className={`status-pill ${detail.job.status}`}>{detail.job.status}</span></div>
          <p className="field-help">Started {new Date(detail.job.startedAt).toLocaleString()} · {detail.job.id.slice(0, 8)}</p>
          {detail.orphaned && <p className="pipeline-error">The server restarted during this run. Its status is unconfirmed; inspect the local process and logs before starting another.</p>}
          {detail.job.error && <p className="pipeline-error">{detail.job.error}</p>}
          {detail.job.status === "failed" && <p className="pipeline-error">The pipeline stopped with exit code {detail.job.exitCode ?? "unknown"}. Check the log below for the cause.</p>}
          {detail.result?.steps && <table className="stage-table"><thead><tr><th>Stage</th><th>Status</th><th>Exit</th></tr></thead><tbody>{detail.result.steps.map(step => <tr key={step.name}><td>{step.name}</td><td>{step.status}</td><td>{step.returncode ?? "—"}</td></tr>)}</tbody></table>}
          {detail.result?.records !== undefined && <div className="run-metrics"><div><strong>{detail.result.records}</strong><span>Records predicted</span></div><div><strong>{detail.result.abstained}</strong><span>Abstained</span></div></div>}
          {detail.result?.label_space_verified === false && <p className="pipeline-notice">The model’s label space is marked unverified. This run does not establish clinical or operational readiness.</p>}
          {detail.model && <div className="model-result"><p>Model saved at <code>{detail.model}</code></p><button onClick={() => { choose("predict"); setModel(detail.model!); }}>Use this model for prediction</button></div>}
          {detail.job.status === "succeeded" && detail.job.operation !== "fit" && <div className="artifact-links">{detail.job.operation === "predict" && <a href={`/api/pipeline/${active}?download=predictions`}>Download predictions CSV</a>}<a href={`/api/pipeline/${active}?download=manifest`}>Download run manifest</a></div>}
          <details className="log-panel" open><summary>Local execution log</summary><pre>{detail.log || "Python is starting. Fitting may take several minutes."}</pre></details>
          <p className="field-help">Files are saved in <code>{detail.folder}</code>. Logs and predictions may contain record-level data; retain or delete this folder under your project’s data policy.</p>
        </>}
      </section>
    </div>
    {config && config.jobs.length > 0 && <section className="recent-runs"><h2>Recent runs</h2>{config.jobs.map(job => <button key={job.id} onClick={() => { setDetail(null); setActive(job.id); }}><span>{names[job.operation]}</span><span>{new Date(job.startedAt).toLocaleString()}</span><span className={`status-pill ${job.status}`}>{job.status}</span></button>)}</section>}
  </main>;
}
