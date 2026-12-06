"use client";

import { Fragment, useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import type { PackageSummary, RunState } from "@/lib/tool";
import { AboutTheData, CENTS, Metrics, Modal, ModelCard, modelTitle } from "./modal";

type Listed = PackageSummary | { ok: false; error: string; folder: string };
type Check = {
  refused: boolean;
  files: { input_id: string; rows: number; refused: string[] }[];
  accepted: number; excluded: number; reasons: Record<string, number>;
};

/** The key as pasted, without spaces or quotation marks around it. */
function cleanKey(text: string) {
  return text.trim().replace(/^["']+|["']+$/g, "").trim();
}
const KEY_FORM = /^sk-ant-\S+$/;

function templateUrl(p: PackageSummary, file: string) {
  return `/api/tool/packages/${encodeURIComponent(p.name)}/template/${file}`;
}

/** **bold** and `code` inside one line of the how-to page. */
function inline(text: string) {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).map((part, i) =>
    part.startsWith("**") ? <strong key={i}>{part.slice(2, -2)}</strong>
      : part.startsWith("`") ? <code key={i}>{part.slice(1, -1)}</code>
        : <Fragment key={i}>{part}</Fragment>);
}

/** The few Markdown forms how_to_fill_in.md uses: headings, lists, paragraphs. */
function Markdown({ text }: { text: string }) {
  const blocks: React.ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (!list) return;
    const items = list.items.map((item, i) => <li key={i}>{inline(item)}</li>);
    blocks.push(list.ordered ? <ol key={blocks.length}>{items}</ol> : <ul key={blocks.length}>{items}</ul>);
    list = null;
  };
  for (const line of text.split("\n")) {
    const bullet = line.match(/^- (.*)/);
    const numbered = line.match(/^\d+\. (.*)/);
    if (bullet || numbered) {
      const ordered = Boolean(numbered);
      if (list && list.ordered !== ordered) flush();
      list = list ?? { ordered, items: [] };
      list.items.push((bullet ?? numbered)![1]);
      continue;
    }
    flush();
    if (line.startsWith("# ")) blocks.push(<h2 key={blocks.length}>{inline(line.slice(2))}</h2>);
    else if (line.startsWith("## ")) blocks.push(<h3 key={blocks.length}>{inline(line.slice(3))}</h3>);
    else if (line.trim()) blocks.push(<p key={blocks.length}>{inline(line)}</p>);
  }
  flush();
  return <>{blocks}</>;
}

export default function NewRun() {
  const router = useRouter();
  const [packages, setPackages] = useState<Listed[]>([]);
  const [chosen, setChosen] = useState<string>("");
  const [check, setCheck] = useState<Check | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [key, setKey] = useState("");
  const [confirm, setConfirm] = useState(false);
  const [mode, setMode] = useState<"auto" | "live" | "batch">("auto");
  const [howTo, setHowTo] = useState("");
  const [about, setAbout] = useState(false);
  // The model card of one package: open while the pointer is on its (i) or on the card; a click
  // or a tap pins it open until Close, Escape or a click outside.
  // It opens below its (i), or above when there is more room there, so it never covers the button.
  const [info, setInfo] = useState<{ name: string; pinned: boolean; place: React.CSSProperties } | null>(null);
  const closing = useRef<ReturnType<typeof setTimeout> | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);

  function showInfo(name: string, pin = false, button?: HTMLElement) {
    if (closing.current) clearTimeout(closing.current);
    let place: React.CSSProperties | undefined;
    if (button) {
      const r = button.getBoundingClientRect();
      const below = window.innerHeight - r.bottom - 16, above = r.top - 16;
      place = below >= 360 || below >= above
        ? { top: r.bottom + 8, maxHeight: below }
        : { bottom: window.innerHeight - r.top + 8, maxHeight: above };
    }
    setInfo(i => ({
      name,
      pinned: pin || (i?.name === name && i.pinned),
      place: place ?? (i?.name === name ? i.place : { top: 16, maxHeight: window.innerHeight - 32 }),
    }));
  }
  function leaveInfo() {
    if (closing.current) clearTimeout(closing.current);
    closing.current = setTimeout(() => setInfo(i => (i?.pinned ? i : null)), 300);
  }
  useEffect(() => {
    if (!info) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setInfo(null); };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [info]);
  const infoPkg = info ? packages.find(p => p.ok && (p as PackageSummary).name === info.name) as PackageSummary | undefined : undefined;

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
    setCheck(null); setError(""); setConfirm(false); setHowTo("");
  }

  async function openHowTo() {
    if (!pkg) return;
    dialog.current?.showModal();
    if (howTo) return;
    try {
      const response = await fetch(templateUrl(pkg, "how_to_fill_in.md"), { cache: "no-store" });
      if (!response.ok) throw new Error((await response.json()).error);
      setHowTo(await response.text());
    } catch (e) { setHowTo(`The page could not be loaded: ${(e as Error).message}`); }
  }

  // One button: the files are checked, and if any death passes, the run starts.
  async function evaluate(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!pkg) return;
    setBusy(true); setError(""); setCheck(null);
    try {
      const form = new FormData(event.currentTarget);
      form.set("package", chosen);
      const response = await fetch("/api/tool/runs", { method: "POST", body: form });
      const value: RunState & { error?: string } = await response.json();
      if (!response.ok) throw new Error(value.error);
      const detail = await (await fetch(`/api/tool/runs/${value.id}`, { cache: "no-store" })).json();
      setCheck(detail.check);
      if (value.status !== "checked" || !detail.check || detail.check.refused) {
        if (value.error) setError(value.error);
        setBusy(false);
        return;
      }
      if (!detail.check.accepted) {
        setError("No death passed the checks, so nothing was run.");
        setBusy(false);
        return;
      }
      const started = await fetch(`/api/tool/runs/${value.id}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirm, key: cleanKey(key), mode }),
      });
      const result = await started.json();
      if (!started.ok) throw new Error(result.error);
      setKey("");
      router.push(`/tool/runs/${value.id}`);
    } catch (e) { setError((e as Error).message); setBusy(false); }
  }

  const single = pkg?.inputs.length === 1;
  const keyLooksWrong = Boolean(key) && !KEY_FORM.test(cleanKey(key));
  const needsKey = Boolean(pkg?.sends_records && (!confirm || !key || keyLooksWrong));

  return (
    <>
      <section className="tool-step">
        <h2>Step 1. Select a model</h2>
        <p className="muted">
          All four models were trained on 4,519 adult deaths from the PHMRC study (six sites in India,
          Mexico, the Philippines and Tanzania). A hospital confirmed the cause of each death. The
          figures on each card come from cross-validation on these deaths.{" "}
          <button type="button" className="tool-linkbutton" onClick={() => setAbout(true)}>About the data</button>
        </p>
        <div className="tool-cards">
          {packages.map(p => p.ok ? (
            <label key={p.name} className={`tool-card ${p.name === chosen ? "chosen" : ""}`}>
              <span className="tool-card-title">
                <input type="radio" name="pipeline" checked={p.name === chosen} onChange={() => reset(p.name)} />
                <strong>{modelTitle(p)}</strong>
                <button type="button" className="tool-info" aria-label={`Model card: ${modelTitle(p)}`}
                  aria-expanded={info?.name === p.name}
                  onMouseEnter={e => showInfo(p.name, false, e.currentTarget)} onMouseLeave={leaveInfo}
                  onFocus={e => showInfo(p.name, false, e.currentTarget)} onBlur={leaveInfo}
                  onClick={e => { e.preventDefault(); e.stopPropagation(); showInfo(p.name, true, e.currentTarget); }}>i</button>
              </span>
              <span className="tool-card-body">
                <span>
                  {typeof p.card.subtitle === "string" ? p.card.subtitle
                    : p.sends_records ? `Needs the internet and your key for ${p.requirements.hosted_service}`
                      : "Runs offline on this computer, free"}
                </span>
                <Metrics p={p} />
              </span>
            </label>
          ) : (
            <div key={p.folder} className="tool-card refused">
              <strong>Refused package</strong><span className="muted">{p.error}</span>
            </div>
          ))}
          {!packages.length && !error && <p className="muted">Loading the analyses…</p>}
        </div>
      </section>

      {pkg && (
        <section className="tool-step">
          <h2>Step 2. Fill in the data template</h2>
          {single ? (
            <>
              <p>
                (Optional if you already have the data in the right format)
                <br/>
                <a href={templateUrl(pkg, pkg.inputs[0].template)}>Download the template</a>, fill one
                row per death, and save as CSV UTF-8 (comma delimited).
              </p>
              <p>
                Download data dictionary (codebook){" "}
                <a href={templateUrl(pkg, pkg.inputs[0].template.replace(".csv", "_dictionary.csv"))}>here</a>.
              </p>
            </>
          ) : (
            <>
              <p>Download the templates, fill one row per death, and save each as CSV UTF-8 (comma delimited).</p>
              <ul className="tool-downloads">
                {pkg.inputs.map(input => (
                  <li key={input.id}>
                    <a href={templateUrl(pkg, input.template)}>{input.template}</a> and its data
                    dictionary (codebook){" "}
                    <a href={templateUrl(pkg, input.template.replace(".csv", "_dictionary.csv"))}>here</a>
                  </li>
                ))}
              </ul>
            </>
          )}
          <p><button type="button" className="tool-linkbutton" onClick={openHowTo}>How to fill it in</button></p>
        </section>
      )}

      {pkg && (
        <form className="tool-step" onSubmit={evaluate} onChange={() => setCheck(null)}>
          <h2>Step 3. Upload the data file and estimate the cause of death</h2>
          <div className="tool-upload">
            <div className="tool-upload-fields">
              {pkg.inputs.map(input => (
                <label key={input.id} className="tool-file">
                  {!single && <span>{input.template}</span>}
                  <input type="file" name={input.id} accept=".csv,text/csv" required />
                </label>
              ))}
              {pkg.sends_records && (
                <div className="tool-hosted">
                  <p>
                    Each death (the questionnaire answers and the narrative) is sent to{" "}
                    <strong>{pkg.requirements.hosted_service}</strong>. About {CENTS.batch * 100} cents a
                    death in batch mode (half price; answers can take up to a day, usually within an
                    hour), {CENTS.live * 100} cents live.
                  </p>
                  <label className="tool-row">
                    <span>Mode</span>
                    <select value={mode} onChange={e => setMode(e.target.value as typeof mode)}>
                      <option value="auto">Automatic (batch from 100 deaths)</option>
                      <option value="live">Live</option>
                      <option value="batch">Batch</option>
                    </select>
                  </label>
                  <label className="tool-row">
                    <span>Your key</span>
                    <input type="password" value={key} onChange={e => setKey(e.target.value)} autoComplete="off" placeholder="sk-ant-…" />
                  </label>
                  {keyLooksWrong
                    ? <p className="tool-bad">This is not an Anthropic key: an Anthropic key starts with sk-ant-.</p>
                    : <p className="muted">The key is used for this run only and is never saved.</p>}
                  <label className="tool-confirm">
                    <input type="checkbox" checked={confirm} onChange={e => setConfirm(e.target.checked)} />
                    I confirm that these records may be sent to {pkg.requirements.hosted_service}.
                  </label>
                </div>
              )}
              <p className="muted">
                The file is checked first. If it is refused, nothing runs and the report below says
                what to fix.
              </p>
            </div>
            <button type="submit" className="tool-go" disabled={busy || needsKey}>
              {busy ? "Working…" : "Run evaluation"}
            </button>
          </div>
        </form>
      )}

      {check && (
        <section className="tool-step">
          <h2>Check report</h2>
          {check.files.map(f => (
            <div key={f.input_id}>
              <p>{f.rows} records, {f.refused.length ? "refused" : "read"}</p>
              {f.refused.length > 0 && <ul className="tool-bad">{f.refused.map(r => <li key={r}>{r}</li>)}</ul>}
            </div>
          ))}
          {!check.refused && (
            <>
              <p><strong>{check.accepted}</strong> deaths go on, <strong>{check.excluded}</strong> excluded.</p>
              {Object.keys(check.reasons).length > 0 && (
                <table className="tool-table"><thead><tr><th>Reason</th><th>Deaths</th></tr></thead>
                  <tbody>{Object.entries(check.reasons).map(([r, n]) => <tr key={r}><td>{r}</td><td className="num">{n}</td></tr>)}</tbody>
                </table>
              )}
            </>
          )}
          {check.refused && <p className="tool-bad">Nothing was run. Fix the file and run again.</p>}
        </section>
      )}

      {error && <p className="tool-bad" role="alert">{error}</p>}

      {infoPkg && (
        <>
          <div className={`tool-card-backdrop ${info?.pinned ? "pinned" : ""}`} onClick={() => setInfo(null)} />
          <div className="tool-model-card" role="dialog" aria-label={`Model card: ${modelTitle(infoPkg)}`} style={info?.place}
            onMouseEnter={() => showInfo(infoPkg.name)} onMouseLeave={leaveInfo}>
            <div className="tool-model-card-head">
              <div>
                <h2>{modelTitle(infoPkg)}</h2>
                {typeof infoPkg.card.method === "string" && <span>{infoPkg.card.method}</span>}
              </div>
              <span className="tool-model-card-id">Model card · {infoPkg.pipeline}</span>
              {info?.pinned && <button type="button" onClick={() => setInfo(null)}>Close</button>}
            </div>
            <div className="tool-model-card-body"><ModelCard p={infoPkg} /></div>
          </div>
        </>
      )}

      <Modal open={about} onClose={() => setAbout(false)} title="About the data">
        <AboutTheData />
      </Modal>

      <dialog ref={dialog} className="tool-modal" onClick={e => { if (e.target === dialog.current) dialog.current?.close(); }}>
        <div className="tool-modal-bar">
          <button type="button" onClick={() => dialog.current?.close()}>Close</button>
        </div>
        <div className="tool-modal-body">
          {howTo ? <Markdown text={howTo} /> : <p className="muted">Loading…</p>}
        </div>
      </dialog>
    </>
  );
}
