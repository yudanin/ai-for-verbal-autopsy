"""The replication table (plan §7.3): each fixed criterion, its fold value, its holdout value, and
the verdict, computed from the written results of both stages without judgement.

A verdict is ``consistent``, ``not consistent`` or ``too few cases`` (when the figure rests on
fewer than :data:`MIN_CASES` holdout cases). M1, M5, M6 and M8 have no criterion.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from va.interpret import output

CONSISTENT = "consistent"
NOT_CONSISTENT = "not consistent"
TOO_FEW = "too few cases"
MIN_CASES = 30


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def _contains(interval: Mapping[str, float], value: float) -> bool:
    return interval["low"] <= value <= interval["high"]


def _verdict(ok: bool) -> str:
    return CONSISTENT if ok else NOT_CONSISTENT


def _row(method: str, figure: str, fold: Any, holdout: Any, verdict: str, note: str = "") -> dict:
    return {
        "method": method,
        "figure": figure,
        "fold": fold,
        "holdout": holdout,
        "verdict": verdict,
        "note": note,
    }


def m2(fold: dict, hold: dict) -> list[dict]:
    rows = []
    for pipeline in ("P6.1.4", "P6.2.1"):
        f, h = fold[pipeline], hold[pipeline]
        for key, name in (
            (("agreement", "difference"), "agreement difference"),
            (("csmf_accuracy_resampled_difference",), "resampled CSMF accuracy difference"),
        ):
            fi, hi = f, h
            for k in key:
                fi, hi = fi[k], hi[k]
            ok = _sign(hi["estimate"]) == _sign(fi["estimate"]) and _contains(hi, fi["estimate"])
            rows.append(_row("M2", f"{pipeline}: {name}", fi, hi, _verdict(ok)))
        top = sorted(f["by_cause"], key=lambda r: -abs(r["agreement_term"]["estimate"]))[:5]
        held = {r["cause"]: r for r in h["by_cause"]}
        same = [
            _sign(held[r["cause"]]["agreement_term"]["estimate"])
            == _sign(r["agreement_term"]["estimate"])
            for r in top
        ]
        small = [r["cause"] for r in top if held[r["cause"]]["cases"] < MIN_CASES]
        rows.append(
            _row(
                "M2",
                f"{pipeline}: five largest cause contributions, same sign",
                {r["cause"]: r["agreement_term"]["estimate"] for r in top},
                {r["cause"]: held[r["cause"]]["agreement_term"]["estimate"] for r in top},
                _verdict(sum(same) >= 4),
                f"{sum(same)} of 5 same sign"
                + (f"; fewer than {MIN_CASES} holdout cases: {small}" if small else ""),
            )
        )
    return rows


def m3(fold: dict, hold: dict) -> list[dict]:
    fi, hi = fold["agreement"]["information"], hold["agreement"]["information"]
    fr, hr = fold["agreement"]["recalibration"], hold["agreement"]["recalibration"]
    return [
        _row("M3", "narrative part of the agreement gain above zero", fi, hi,
             _verdict(hi["low"] > 0)),
        _row("M3", "recalibration part, same sign", fr, hr,
             _verdict(_sign(hr["estimate"]) == _sign(fr["estimate"]))),
    ]  # fmt: skip


def _most_followed(entry: dict) -> str:
    return max(entry["options"].items(), key=lambda kv: kv[1]["cases"])[0]


def m4(fold: dict, hold: dict) -> list[dict]:
    rows = []
    for pattern, f in fold["patterns"].items():
        h = hold["patterns"][pattern]
        if pattern == "all agree":
            continue
        verdict = (
            TOO_FEW if h["cases"] < MIN_CASES else _verdict(_most_followed(h) == _most_followed(f))
        )
        rows.append(
            _row("M4", f"{pattern}: input followed most often", _most_followed(f),
                 _most_followed(h), verdict, f"{h['cases']} holdout cases")
        )  # fmt: skip
    return rows


def m7(fold: dict, hold: dict) -> list[dict]:
    stable = [q["question"] for q in fold["questions"] if q["fold_stable"]]
    top = {g["question"] for g in hold["final_model"]["groups"]}
    kept = [q for q in stable if q in top]
    return [
        _row("M7", "fold-stable questions in the final model's holdout top 20",
             len(stable), len(kept), _verdict(len(kept) * 2 >= len(stable)),
             f"{len(kept)} of {len(stable)}: {kept}")
    ]  # fmt: skip


def m9a(fold: dict, hold: dict) -> list[dict]:
    f, h = fold["groups"]["m9a_random"], hold["groups"]["m9a_holdout"]
    key = "cited_sentences - random_sentences"
    fc, hc = f["contrasts"][key], h["contrasts"].get(key)
    rows = []
    if hc is None:
        rows.append(_row("M9a", "cited minus random sentences", fc["top_changed"], None, TOO_FEW))
    else:
        verdict = (
            TOO_FEW
            if hc["cases"] < MIN_CASES
            else _verdict(
                _sign(hc["top_changed"]["estimate"]) == _sign(fc["top_changed"]["estimate"])
            )
        )
        rows.append(
            _row("M9a", "cited minus random sentences: top cause changed", fc["top_changed"],
                 hc["top_changed"], verdict, f"{hc['cases']} holdout cases")
        )  # fmt: skip
    fs, hs = f["no_narrative_split"]["agreement"], h["no_narrative_split"]["agreement"]
    fall = lambda a: a["with_narrative"] - a["without_narrative"]  # noqa: E731
    rows.append(
        _row("M9a", "deleting the narrative lowers agreement", fs, hs,
             _verdict(_sign(fall(hs)) == _sign(fall(fs))),
             f"{h['no_narrative_split']['cases']} holdout cases")
    )  # fmt: skip
    return rows


def m10(fold: dict, hold: dict) -> list[dict]:
    f, h = fold["fidelity"], hold["fidelity"]
    overlap = h["low"] <= f["high"] and f["low"] <= h["high"]
    return [_row("M10", "surrogate fidelity, intervals overlap", f, h, _verdict(overlap))]


def m11(fold: dict, hold: dict) -> list[dict]:
    rows = []
    for pipeline, f in fold.items():
        fp = {round(p["referred"], 2): p for p in f["curve"]}
        hp = {round(p["referred"], 2): p for p in hold[pipeline]["curve"]}
        inside = {x: _contains(fp[x], hp[x]["estimate"]) for x in (0.1, 0.2, 0.3)}
        rows.append(
            _row("M11", f"{pipeline}: holdout curve inside the fold band at 10/20/30%",
                 {x: fp[x] for x in inside}, {x: hp[x]["estimate"] for x in inside},
                 _verdict(all(inside.values())), str(inside))
        )  # fmt: skip
    return rows


def m12(fold: dict, hold: dict) -> list[dict]:
    rows = []
    for group in ("selected", "dropped", "created", "none"):
        f, h = fold["group_shares"][group], hold["group_shares"][group]
        rows.append(_row("M12", f"{group} share", f, h, _verdict(_contains(h, f["estimate"]))))
    f, h = fold["oracle_rate"], hold["oracle_rate"]
    rows.append(_row("M12", "oracle rate", f, h, _verdict(_contains(h, f["estimate"]))))
    return rows


def m13(fold: dict, hold: dict) -> list[dict]:
    rows = []
    for part in ("questionnaire_reading", "narrative_added"):
        f, h = fold["agreement"][part], hold["agreement"][part]
        rows.append(
            _row("M13", f"{part.replace('_', ' ')}, same sign", f, h,
                 _verdict(_sign(h["estimate"]) == _sign(f["estimate"])))
        )  # fmt: skip
    return rows


CRITERIA: dict[str, Callable[[dict, dict], list[dict]]] = {
    "M2": m2, "M3": m3, "M4": m4, "M7": m7, "M9A": m9a, "M10": m10, "M11": m11, "M12": m12,
    "M13": m13,
}  # fmt: skip


def table(out: str | Path) -> list[dict]:
    """Every criterion whose two result files exist; a missing file is listed as missing."""
    rows = []
    for method, check in CRITERIA.items():
        try:
            fold = output.read(out, "outer", method)["results"]
            hold = output.read(out, "holdout", method)["results"]
        except FileNotFoundError:
            rows.append(_row(method, "all", None, None, "missing", "a result file is missing"))
            continue
        rows.extend(check(fold, hold))
    return rows


def summary(rows: list[dict]) -> list[str]:
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    lines = [f"{r['method']:<4} {r['verdict']:<15} {r['figure']}  {r['note']}" for r in rows]
    return [*lines, "totals: " + ", ".join(f"{k} {v}" for k, v in counts.items())]
