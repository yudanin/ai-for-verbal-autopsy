"""``report.html``: one self-contained page for a prediction run, readable by a physician.

A batch summary (what was checked, excluded and predicted, the causes assigned, whether records
went to a hosted service), then one section per death: the assigned cause or Undetermined or no
result, the top causes, and the interpretation (design §6). Every value is escaped; the page
loads nothing from outside, so it opens offline. It is record-level data, like the run folder.
"""

from __future__ import annotations

import html
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from va.package import Package

STYLE = """
:root { --ink:#1f2328; --muted:#59636e; --line:#d1d9e0; --paper:#ffffff; --band:#f6f8fa;
        --accent:#0b5cad; --warn:#9a6700; --bad:#b42318; }
@media (prefers-color-scheme: dark) {
  :root { --ink:#e6edf3; --muted:#9198a1; --line:#3d444d; --paper:#0d1117; --band:#151b23;
          --accent:#4493f8; --warn:#d29922; --bad:#f85149; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 32px 0 8px; }
h3 { font-size: 16px; margin: 0 0 6px; }
.muted { color: var(--muted); }
table { border-collapse: collapse; width: 100%; margin: 8px 0 16px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line);
         vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 13px; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.death { border: 1px solid var(--line); border-radius: 8px; padding: 12px 16px; margin: 12px 0;
         background: var(--band); }
.status-assigned { color: var(--accent); font-weight: 600; }
.status-undetermined { color: var(--warn); font-weight: 600; }
.status-no { color: var(--bad); font-weight: 600; }
.note { border-left: 3px solid var(--line); padding-left: 10px; color: var(--muted); }
"""


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _status(row: Mapping[str, Any]) -> str:
    if row["status"] == "assigned":
        return f'<span class="status-assigned">{_e(row["assigned_cause"])}</span>'
    if row["status"] == "undetermined":
        return (
            '<span class="status-undetermined">Undetermined</span> '
            "(top probability below the threshold)"
        )
    return '<span class="status-no">No result</span>'


def write_report(
    path: Path,
    package: Package,
    manifest: Mapping[str, Any],
    check: Any,
    rows: Sequence[Mapping[str, Any]],
    interpretation: Mapping[str, Mapping[str, Any]],
) -> None:
    counts = manifest["records"]
    title = package.card.get("title")
    name = title if isinstance(title, str) and title else package.pipeline
    assigned = Counter(r["assigned_cause"] for r in rows if r["status"] == "assigned")
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>VA results: {_e(name)}</title>",
        f"<style>{STYLE}</style></head><body><main>",
        f"<h1>Verbal autopsy results: {_e(name)} analysis</h1>",
        f"<p class='muted'>Package {_e(package.name)}, run {_e(manifest['started_at'])}. "
        "For surveillance and research; not the certification of an individual death.</p>",
        "<h2>Summary</h2><table>",
        f"<tr><th>Records in the file</th><td class='num'>{counts['checked']}</td></tr>",
        f"<tr><th>Excluded by the checks</th><td class='num'>{counts['excluded']}</td></tr>",
        f"<tr><th>Cause assigned</th><td class='num'>{counts['predicted']}</td></tr>",
        f"<tr><th>Undetermined (below {package.abstention['threshold']})</th>"
        f"<td class='num'>{counts['undetermined']}</td></tr>",
        f"<tr><th>No result</th><td class='num'>{counts['no_result']}</td></tr>",
        "<tr><th>Sent to a hosted service</th><td>"
        + (_e(manifest["hosted_service"]) if manifest["sent_to_hosted_service"] else "no")
        + "</td></tr></table>",
    ]
    if assigned:
        parts.append("<h3>Causes assigned</h3><table><tr><th>Cause</th><th>Deaths</th></tr>")
        parts += [
            f"<tr><td>{_e(c)}</td><td class='num'>{n}</td></tr>" for c, n in assigned.most_common()
        ]
        parts.append("</table>")
    reasons = check.reason_counts()
    if reasons:
        parts.append(
            "<h3>Why records were excluded</h3><table><tr><th>Reason</th><th>Records</th></tr>"
        )
        parts += [
            f"<tr><td>{_e(r)}</td><td class='num'>{n}</td></tr>" for r, n in reasons.most_common()
        ]
        parts.append("</table>")
    parts.append("<h2>Each death</h2>")
    for row in rows:
        rid = row["sid"]
        parts.append(f"<section class='death' id='d-{_e(rid)}'><h3>{_e(rid)}: {_status(row)}</h3>")
        if row["status"] == "no result":
            parts.append(f"<p class='note'>{_e(row['error'])}</p></section>")
            continue
        parts.append("<table><tr><th>Cause</th><th>Probability</th></tr>")
        for k in (1, 2, 3):
            parts.append(
                f"<tr><td>{_e(row[f'cause_{k}'])}</td>"
                f"<td class='num'>{float(row[f'probability_{k}']):.3f}</td></tr>"
            )
        parts.append("</table>")
        parts += _interpretation(package, interpretation.get(rid, {}))
        parts.append("</section>")
    parts.append("</main></body></html>")
    with path.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(parts))


def part_name(package: Package, part: str) -> str:
    """The plain name the package's card gives a part ("Questionnaire XGBoost"), else its id."""
    names = package.card.get("part_names")
    name = names.get(part) if isinstance(names, Mapping) else None
    return name if isinstance(name, str) and name else part


def _interpretation(package: Package, parts: Mapping[str, Any]) -> list[str]:
    out = []
    pieces = [(c, parts[c.id]) for c in package.components if c.id in parts]
    tops = [(c, p) for c, p in pieces if "top_cause" in p and c.id != package.final]
    if tops:
        out.append(
            "<p><strong>Each part's own top cause:</strong> "
            + "; ".join(
                f"{_e(part_name(package, c.id))}: {_e(p['top_cause'])} ({p['probability']:.2f})"
                for c, p in tops
            )
            + "</p>"
        )
    for c, p in pieces:
        split = p.get("split")
        if split and "constant" in split:
            out.append(
                f"<p><strong>How much each part favoured this cause over {_e(split['against'])}"
                "</strong> (log-odds; positive favours this cause):</p><table>"
            )
            out += [
                f"<tr><td>{_e(part_name(package, part))}</td><td class='num'>{value:+.2f}</td></tr>"
                for part, value in split["parts"].items()
            ]
            out.append(
                "<tr><td class='muted'>constant</td>"
                f"<td class='num'>{split['constant']:+.2f}</td></tr></table>"
            )
        if p.get("questions"):
            out.append(
                "<p><strong>Questions that raised this cause's score most</strong> "
                f"({_e(part_name(package, c.id))}):</p><ul>"
            )
            out += [f"<li>{_e(q['text'])} ({q['contribution']:+.3f})</li>" for q in p["questions"]]
            out.append("</ul>")
        if p.get("sentences"):
            out.append(
                "<p><strong>Narrative sentences whose removal lowers this cause's probability "
                f"most</strong> ({_e(part_name(package, c.id))}):</p><ul>"
            )
            out += [f"<li>{_e(s['sentence'])} (-{s['drop']:.3f})</li>" for s in p["sentences"]]
            out.append("</ul>")
        if p.get("stated_reason"):
            out.append(
                f"<p><strong>{_e(part_name(package, c.id))}'s stated reason</strong> (what the "
                f"model said, not how it decided): {_e(p['stated_reason'])}</p>"
            )
    return out
