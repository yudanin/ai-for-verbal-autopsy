#!/usr/bin/env python3
"""The interpretability section's figures, from the analysis outputs (va interpret).

    python3 scripts/interp_figures.py <interp folder>/outer <out folder> [<interp folder>/holdout]

Figure I1: each cause's contribution to the agreement difference from P3, for P6.1.4 and P6.2.1
(M2), with 95% intervals. Figure I2: referral curves for P3, P6.1.4 and P6.2.1 (M11), with the
0.4 abstention rule marked. With the holdout folder, Figure I1 adds each cause's holdout estimate
and Figure I2 a holdout panel. Reads only the aggregate JSON files; writes PDF (and PNG for a look).

Needs matplotlib, which is not a dependency of the harness: run it with a Python that has it.
The colours are the paper's existing figure's: questionnaire blue, fusion orange.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BLUE = "#2a78d6"  # questionnaire (P3)
ORANGE = "#eb6834"  # fusion (P6.1.4, P6.2.1)
INK = "#13294b"
MUTED = "#556274"
GRID = "#d9dee4"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
    }
)


def load(folder: Path, method: str) -> dict:
    return json.loads((folder / f"{method}.json").read_text(encoding="utf-8"))["results"]


def figure_i1(folder: Path, out: Path, holdout: Path | None = None) -> None:
    m2 = load(folder, "M2")
    held = load(holdout, "M2") if holdout else None
    order = sorted(m2["P6.1.4"]["by_cause"], key=lambda r: r["agreement_term"]["estimate"])
    causes = [r["cause"] for r in order]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 7.4), sharey=True)
    titles = {"P6.1.4": "P6.1.4 − P3\nlearned fusion", "P6.2.1": "P6.2.1 − P3\nprompted fusion"}
    for ax, pipeline in zip(axes, ("P6.1.4", "P6.2.1"), strict=True):
        rows = {r["cause"]: r for r in m2[pipeline]["by_cause"]}
        total = m2[pipeline]["agreement"]["difference"]["estimate"]
        for y, cause in enumerate(causes):
            t = rows[cause]["agreement_term"]
            est, low, high = (100 * t[k] for k in ("estimate", "low", "high"))
            clear = low > 0 or high < 0
            ax.barh(y, est, height=0.62, color=ORANGE, alpha=1.0 if clear else 0.35, linewidth=0)
            ax.plot([low, high], [y, y], color=INK, linewidth=0.8)
        if held:
            hrows = {r["cause"]: r for r in held[pipeline]["by_cause"]}
            ax.plot(
                [100 * hrows[c]["agreement_term"]["estimate"] for c in causes],
                range(len(causes)),
                linestyle="none",
                marker="D",
                markersize=3.6,
                markerfacecolor="white",
                markeredgecolor=INK,
                markeredgewidth=0.9,
            )
        ax.axvline(0, color=MUTED, linewidth=0.8)
        head, sub = titles[pipeline].split("\n")
        signed = f"{100 * total:+.1f}".replace("-", "\u2212")
        if held:
            h = f"{100 * held[pipeline]['agreement']['difference']['estimate']:+.1f}"
            sub += f"; holdout {h.replace('-', chr(0x2212))}"
        ax.set_title(f"{head}: {signed} points\n{sub}", fontsize=9, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.7, len(causes) - 0.3)
    n_cases = {r["cause"]: r["cases"] for r in order}
    axes[0].set_yticks(range(len(causes)))
    axes[0].set_yticklabels([f"{c} ({n_cases[c]})" for c in causes], fontsize=7.5)
    axes[0].tick_params(axis="y", length=0)
    handles = [
        Patch(color=ORANGE, label="95% interval excludes 0"),
        Patch(color=ORANGE, alpha=0.35, label="95% interval includes 0"),
    ]
    if held:
        handles.append(
            Line2D([], [], linestyle="none", marker="D", markersize=4, markerfacecolor="white",
                   markeredgecolor=INK, label="holdout estimate")
        )  # fmt: skip
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.6, -0.01),
    )
    fig.supxlabel(
        "Contribution to the agreement difference (points)", fontsize=8.5, color=INK, x=0.6, y=0.035
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"interp_cause_contributions.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _referral_panel(ax, m11: dict, title: str) -> None:
    styles = {
        "P3": (BLUE, "-", "P3 (questionnaire classifier)"),
        "P6.1.4": (ORANGE, "-", "P6.1.4 (learned fusion)"),
        "P6.2.1": (ORANGE, "--", "P6.2.1 (prompted fusion)"),
    }
    for pipeline, (color, dash, label) in styles.items():
        curve = m11[pipeline]["curve"]
        x = [100 * p["referred"] for p in curve]
        ax.fill_between(x, [p["low"] for p in curve], [p["high"] for p in curve], color=color,
                        alpha=0.13, linewidth=0)  # fmt: skip
        ax.plot(x, [p["estimate"] for p in curve], color=color, linestyle=dash, linewidth=2,
                label=label)  # fmt: skip
        rule = m11[pipeline]["abstention_rule"]
        rx, ry = 100 * rule["referred_share"], rule["agreement_kept"]
        ax.plot(rx, ry, marker="o", markersize=6.5, markerfacecolor="white", markeredgecolor=color,
                markeredgewidth=1.8, linestyle="none")  # fmt: skip
        ax.annotate(f"0.4 rule: {rx:.0f}%, {ry:.3f}", (rx, ry),
                    xytext=(-4, -13) if pipeline != "P3" else (-60, 7),
                    textcoords="offset points", fontsize=7, color=INK)  # fmt: skip
    ax.set_xlim(0, 70)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("Least confident cases sent to a physician (%)")


def figure_i2(folder: Path, out: Path, holdout: Path | None = None) -> None:
    panels = [(load(folder, "M11"), "Outer folds (4,519 cases)")]
    if holdout:
        panels.append((load(holdout, "M11"), "Holdout (1,131 cases)"))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.6 if len(panels) == 1 else 7.4, 3.8), sharey=True, squeeze=False
    )
    for ax, (m11, title) in zip(axes[0], panels, strict=True):
        _referral_panel(ax, m11, title)
    axes[0][0].set_ylabel("Agreement on the cases kept")
    axes[0][0].legend(loc="upper left", frameon=False, fontsize=7.5)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"interp_referral_curves.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        return 2
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    holdout = Path(sys.argv[3]) if len(sys.argv) == 4 else None
    out.mkdir(parents=True, exist_ok=True)
    figure_i1(folder, out, holdout)
    figure_i2(folder, out, holdout)
    print(f"wrote the figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
