"use client";

import { useEffect, useRef } from "react";
import type { PackageSummary } from "@/lib/tool";

/** A dialog over the page: open while `open` is true; Close, Escape or a click outside closes it. */
export function Modal({ open, onClose, title, children }: {
  open: boolean; onClose: () => void; title?: string; children: React.ReactNode;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = dialog.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);
  return (
    <dialog ref={dialog} className="tool-modal" onClose={onClose}
      onClick={e => { if (e.target === dialog.current) onClose(); }}>
      <div className="tool-modal-bar">
        {title && <h2>{title}</h2>}
        <button type="button" onClick={onClose}>Close</button>
      </div>
      <div className="tool-modal-body">{open ? children : null}</div>
    </dialog>
  );
}

/** Rows of a CSV file (quoted cells, doubled quotes, line breaks inside quotes; a BOM is dropped). */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [], cell = "", quoted = false;
  const source = text.replace(/^﻿/, "");
  for (let i = 0; i < source.length; i++) {
    const c = source[i];
    if (quoted) {
      if (c === '"' && source[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(cell); cell = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && source[i + 1] === "\n") i++;
      row.push(cell); rows.push(row); row = []; cell = "";
    } else cell += c;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows;
}

/** A package's short name: its card's title, else its pipeline id. */
export function modelTitle(p: PackageSummary) {
  return typeof p.card.title === "string" && p.card.title ? p.card.title : p.pipeline;
}

export const CENTS = { batch: 0.02, live: 0.04 }; // per death, estimated from the P6.2.2 run
export const METRICS_LABEL = "Evaluation results, PHMRC dataset:";

type Metrics = { correctness: number; csmf_accuracy: number; deaths?: number };
function metrics(p: PackageSummary): Metrics | null {
  const m = p.card.metrics as Partial<Metrics> | undefined;
  if (!m || typeof m.correctness !== "number" || typeof m.csmf_accuracy !== "number") return null;
  return m as Metrics;
}
const pct = (v: number) => `${(100 * v).toFixed(1)}%`;

/** "Correctness 58.8% · CSMF accuracy 71.7% (cross-validation, 4,519 deaths)", from the card. */
export function metricsLine(p: PackageSummary) {
  const m = metrics(p);
  if (!m) return "";
  const deaths = typeof m.deaths === "number" ? ` (cross-validation, ${m.deaths.toLocaleString("en-US")} deaths)` : "";
  return `Correctness ${pct(m.correctness)} · CSMF accuracy ${pct(m.csmf_accuracy)}${deaths}`;
}

/** The figures with the percentages in bold, for the cards in Step 1. */
export function Metrics({ p }: { p: PackageSummary }) {
  const m = metrics(p);
  if (!m) return null;
  return (
    <span className="tool-metrics">
      <span className="tool-metrics-label">{METRICS_LABEL}</span>{" "}
      Correctness <b>{pct(m.correctness)}</b> · CSMF accuracy <b>{pct(m.csmf_accuracy)}</b>
      {typeof m.deaths === "number" && ` (cross-validation, ${m.deaths.toLocaleString("en-US")} deaths)`}
    </span>
  );
}

type Part = { reads: string; model: string; setting?: string };
type Folds = { final: string; outer_folds: number; same_as_final: number; others: Record<string, number> };
type Combination = { text: string; setting?: string; folds?: Folds };
const FAMILY_NAME: Record<string, string> = {
  soft_vote: "the average", logistic: "logistic regression", random_forest: "random forest",
  xgboost: "XGBoost", mlp: "a neural network",
};
const family = (f: string) => FAMILY_NAME[f] ?? f;

/** The combiner the selection rule chose in the outer folds, when it is not always the final one. */
function foldNote(folds: Folds | undefined) {
  if (!folds || folds.same_as_final === folds.outer_folds) return null;
  const others = Object.entries(folds.others).map(([f, n]) => `${family(f)} in ${n}`).join(" and ");
  return `In the evaluation, the selection rule chose ${family(folds.final)} in ${folds.same_as_final} of `
    + `${folds.outer_folds} folds and ${others}; the evaluation results come from those folds. `
    + `The tool uses ${family(folds.final)}.`;
}

function Rows({ rows }: { rows: [string, React.ReactNode][] }) {
  return <table className="tool-table"><tbody>
    {rows.map(([k, v]) => <tr key={k}><th>{k}</th><td>{v}</td></tr>)}
  </tbody></table>;
}

/** The model card: what the model does, the evaluation data and results, and what it needs. */
export function ModelCard({ p }: { p: PackageSummary }) {
  const m = metrics(p);
  const parts = Array.isArray(p.card.parts) ? p.card.parts as Part[] : [];
  const combination = p.card.combination as Combination | undefined;
  const narrative = parts.some(part => /narrative/i.test(part.reads));
  const e5 = p.components.some(c => c.kind === "embedder");
  const deaths = m?.deaths?.toLocaleString("en-US") ?? "4,519";
  const folds = combination?.folds?.outer_folds ?? 5;
  const needs: [string, React.ReactNode][] = [
    ["Internet", p.sends_records ? "Yes: each record is sent out" : e5 ? "Only for the first run (the e5 download)" : "No"],
  ];
  if (p.sends_records && p.requirements.hosted_service) needs.push(["Hosted service", p.requirements.hosted_service]);
  if (p.requirements.memory_gb) needs.push(["Memory", `${p.requirements.memory_gb} GB`]);
  if (e5) needs.push(["Download", "e5 model, 1.3 GB, on the first run"]);
  needs.push(["Cost", p.sends_records ? `About ${CENTS.batch * 100}–${CENTS.live * 100} cents a death` : "None"]);
  const note = foldNote(combination?.folds);
  return (
    <>
      <h3>What it does</h3>
      <p>
        Reads one death&apos;s questionnaire answers{narrative ? " and narrative" : ""} and gives the most
        likely of {p.causes} causes, or &quot;Undetermined&quot; when the top probability is below{" "}
        {p.abstention.threshold}.
      </p>
      <Rows rows={[
        ...parts.map(part => [part.reads, <>{part.model}{part.setting && <span className="muted"> ({part.setting})</span>}</>] as [string, React.ReactNode]),
        ...(combination ? [["How the parts are combined", <>
          {combination.text}{combination.setting && <span className="muted"> ({combination.setting})</span>}
          {note && <div className="muted tool-note">{note}</div>}
        </>] as [string, React.ReactNode]] : []),
      ]} />

      <h3>Evaluation data: PHMRC</h3>
      <ul>
        <li>Adult deaths from the Population Health Metrics Research Consortium (PHMRC) study, 2005–2011,
          at six sites: Andhra Pradesh and Uttar Pradesh (India), Bohol (the Philippines), Mexico City
          (Mexico), Dar es Salaam and Pemba (Tanzania).</li>
        <li>A hospital confirmed the cause of each death with defined clinical criteria (the
          gold-standard cause, {p.causes}-cause list).</li>
        <li>Questionnaire answers: the PHMRC adult file (IHME, <Source href={GHDX}>GHDx</Source>).
          Narratives: a separate public file (<Source href={OSF}>OSF</Source>,{" "}
          <Source href={NARRATIVES_PAPER}>Flaxman et al. 2018</Source>), joined on the PHMRC id.</li>
        <li>{deaths} deaths trained and evaluated the model. Another 1,131 deaths were kept aside and
          never used to train or select a model.</li>
      </ul>

      <h3>Evaluation results</h3>
      {m ? <Rows rows={[
        ["Correctness", <><b>{pct(m.correctness)}</b> of deaths given the gold-standard cause</>],
        ["CSMF accuracy", <><b>{pct(m.csmf_accuracy)}</b>: how closely the predicted cause mix matches the
          true mix (average over 500 resampled cause mixes)</>],
        ["Method", `${folds === 5 ? "Five" : folds}-fold cross-validation: each death was predicted by a model that had not
          seen it; settings were selected inside each training part. No "Undetermined" cut-off applied.`],
      ]} /> : <p className="muted">This package does not report evaluation results.</p>}

      <h3>Requirements</h3>
      <Rows rows={needs} />

      <h3>Intended use and limits</h3>
      <ul>
        <li>{p.card.intended_use ? String(p.card.intended_use)
          : "Mortality surveillance and research; not the certification of an individual death."}</li>
        <li>The model knows only these six sites and adult deaths. On other populations, check the
          results against physician review.</li>
      </ul>
    </>
  );
}

const GHDX = "https://ghdx.healthdata.org/record/ihme-data/population-health-metrics-research-consortium-gold-standard-verbal-autopsy-data-2005-2011";
const OSF = "https://doi.org/10.17605/OSF.IO/XUK5Q";
const NARRATIVES_PAPER = "https://doi.org/10.12688/gatesopenres.12812.1";
const STUDY_PAPER = "https://doi.org/10.1186/1478-7954-9-27";

function Source({ href, children }: { href: string; children: React.ReactNode }) {
  return <a href={href} target="_blank" rel="noreferrer">{children}</a>;
}

/** The "About the data" dialog's text: where the training deaths come from and how they were joined. */
export function AboutTheData() {
  return (
    <>
      <p>
        The models learned from adult deaths in the Population Health Metrics Research Consortium
        (PHMRC) study, 2005–2011, at six sites: Andhra Pradesh and Uttar Pradesh (India), Bohol (the
        Philippines), Mexico City (Mexico), and Dar es Salaam and Pemba (Tanzania). For each death, a
        hospital confirmed the cause with defined clinical criteria, often with laboratory tests, and
        a family member later answered the verbal autopsy interview.{" "}
        <Source href={STUDY_PAPER}>Murray et al. 2011</Source> describes the study.
      </p>
      <h3>Two public files, joined</h3>
      <ul>
        <li>
          <strong>The questionnaire answers:</strong> the PHMRC adult file, published by IHME on the
          Global Health Data Exchange (<Source href={GHDX}>GHDx</Source>; a free account is needed).
          The template of this tool uses its column names for the answers the models need.
        </li>
        <li>
          <strong>The narratives</strong> (the family&apos;s own account, with names and places
          removed): a separate file on the Open Science Framework (<Source href={OSF}>OSF</Source>),
          described in <Source href={NARRATIVES_PAPER}>Flaxman et al. 2018</Source>.
        </li>
      </ul>
      <p>
        The two files share the death&apos;s PHMRC id. We joined a narrative to a questionnaire only
        when the site, the cause, the sex and the age also agreed. A death was kept only if its
        narrative had at least 3 words of content beyond the interviewer&apos;s wording.
      </p>
      <h3>Training and checking</h3>
      <p>
        4,519 of these deaths trained the models. The correctness and CSMF accuracy on each card
        come from cross-validation on them: each death was predicted by a model that had not seen
        it. Another 1,131 deaths were kept aside and never used to train or choose a model.
      </p>
      <p className="muted">
        Each file has its own terms of use (the narratives are public domain, CC0). The models know
        only these six sites and adult deaths; on other populations, check the results against
        physician review.
      </p>
    </>
  );
}
