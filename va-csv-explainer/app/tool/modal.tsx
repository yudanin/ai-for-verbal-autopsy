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

/** "Correctness 58.8% · CSMF accuracy 71.7%", from the card's cross-validation figures. */
export function metricsLine(p: PackageSummary) {
  const m = p.card.metrics as { correctness?: number; csmf_accuracy?: number; deaths?: number } | undefined;
  if (!m || typeof m.correctness !== "number" || typeof m.csmf_accuracy !== "number") return "";
  const pct = (v: number) => `${(100 * v).toFixed(1)}%`;
  const deaths = typeof m.deaths === "number" ? ` (cross-validation, ${m.deaths.toLocaleString("en-US")} PHMRC deaths)` : "";
  return `Correctness ${pct(m.correctness)} · CSMF accuracy ${pct(m.csmf_accuracy)}${deaths}`;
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
