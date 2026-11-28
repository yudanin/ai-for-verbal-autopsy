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
