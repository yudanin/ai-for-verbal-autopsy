"""M9: the deletion test (plan §3, M9 and the appendix).

Three steps, each a separate command so nothing is sent before it is checked:

* **draw** — the samples (appendix A.4), written once to the records folder with their hash;
* **run** — rebuild the stored run's arm, check it is the same configuration (its config hash, the
  verbalisation rule's hash and the run's cached answers for the sampled cases must all match),
  build each case's altered messages (A.1 to A.3) and ask the model; ``--dry-run`` does
  everything except the asking. Answers go to their own cache, never the run's;
* **analyse** — what the answers show, as aggregates (no record-level text).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from va.ingest import Dataset
from va.interpret import deletion, stats
from va.interpret.data import OUTER, Bundle, InterpretError, require_freeze, run_directory
from va.interpret.scope import COMPARATOR, SCOPE
from va.llm import AnswerCache, CacheKey, Decoding, load_prompt, schema_hash
from va.paths import refuse_inside_repository
from va.verbalize import Verbaliser, demographics_line, narrative_text, read_question_texts

REPO = Path(__file__).resolve().parents[3]
SAMPLES = "M9-samples"
#: The deletion answers' own cache, apart from the runs' (appendix A.5).
DEFAULT_CACHE = Path.home() / ".cache" / "va" / "llm-deletion"
RULE = "V3"

#: test -> (pipeline role, conditions, sample names).
TESTS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    "m9a": ("P6.2.1", deletion.CONDITIONS, ("m9a_rescued", "m9a_random")),
    "m9b": ("P3.2-claude", deletion.QUESTIONNAIRE_ONLY, ("m9b",)),
}
PILOT = {"m9a_rescued": 10, "m9a_random": 10, "m9b": 20, "m9a_holdout": 10}
#: The holdout sample (appendix A.4): 100 holdout cases, default_rng(2), drawn in Phase F.
HOLDOUT_SAMPLE = "m9a_holdout"


# -- draw ---------------------------------------------------------------------------------------


def draw_samples(bundle: Bundle) -> dict[str, list[str]]:
    """The outer-fold samples of appendix A.4 (the holdout sample is drawn in Phase F)."""
    if bundle.set_name != OUTER:
        raise InterpretError("the outer-fold samples are drawn from the outer-fold bundle")
    fusion, prompted = bundle.top("P6.1.4"), bundle.top("P6.2.1")
    eligible = bundle.hits("P6.1.4") & ~bundle.hits(COMPARATOR) & (prompted == fusion)
    ids = np.array(bundle.record_ids)
    rescued = deletion.draw(ids[eligible].tolist(), 100, 0)
    others = sorted(set(bundle.record_ids) - set(rescued))
    return {
        "m9a_rescued": rescued,
        "m9a_random": deletion.draw(others, 100, 1),
        "m9b": deletion.draw(list(bundle.record_ids), 200, 3),
        "eligible_rescued": int(eligible.sum()),
    }


def draw_holdout_sample(holdout_ids: Sequence[str]) -> dict[str, list[str]]:
    """The holdout sample of appendix A.4: 100 holdout cases with ``default_rng(2)``."""
    require_freeze()
    return {HOLDOUT_SAMPLE: deletion.draw(list(holdout_ids), 100, 2)}


def write_samples(out: str | Path, samples: Mapping[str, Any], set_name: str = OUTER) -> Path:
    """Write the samples once; refuse to replace a different draw."""
    base = refuse_inside_repository(out, "A deletion sample") / set_name / "records"
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{SAMPLES}.json"
    record = {"samples": dict(samples), "hash": deletion.sample_hash(dict(samples))}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("hash") != record["hash"]:
            raise InterpretError(f"{path} already holds a different draw; samples are drawn once")
        return path
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def read_samples(out: str | Path, set_name: str = OUTER) -> dict[str, Any]:
    path = Path(out) / set_name / "records" / f"{SAMPLES}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if deletion.sample_hash(record["samples"]) != record["hash"]:
        raise InterpretError(f"{path}: the samples do not match their hash")
    return record


# -- the arm ------------------------------------------------------------------------------------


def stored_config(results: str | Path, role: str, scheme: str) -> dict[str, Any]:
    path = run_directory(results, SCOPE[role], scheme) / "prompted.json"
    return json.loads(path.read_text(encoding="utf-8"))["config"]


def make_arm(
    role: str,
    config: Mapping[str, Any],
    dataset: Dataset,
    codebook: str | Path,
    backend: Any,
    cache: AnswerCache,
    *,
    concurrency: int = 16,
):
    """The stored run's arm, rebuilt; refused unless its config hash is the stored run's."""
    from va.pipelines.p6_2_fusion import DataLevelFusion, StructuredPrompted

    space = dataset.label_space
    prompt = load_prompt(REPO / config["prompt"]["file"], space.causes)
    texts = read_question_texts(codebook)
    verbalisers = [
        Verbaliser(rule["rule"], tuple(dataset.questions), texts)
        for rule in config["verbalisation"]["rules"]
    ]
    cls = StructuredPrompted if role.startswith("P3.2") else DataLevelFusion
    extra = config.get("request_extra") or {}
    thinking = extra.get("chat_template_kwargs", {}).get("enable_thinking")
    effort = (extra.get("output_config") or {}).get("effort")
    arm = cls(
        space,
        backend=backend,
        prompt=prompt,
        cache=cache,
        verbalisers=verbalisers,
        model=config["model"],
        revision=config["revision"],
        decoding=Decoding(**config["decoding"]),
        concurrency=concurrency,
        thinking=thinking,
        effort=effort,
    )
    expected = SCOPE[role].config_hash
    if arm.config_hash != expected:
        raise InterpretError(
            f"the rebuilt {role} arm has config {arm.config_hash}, not the stored run's {expected}"
        )
    stored_rule = {r["rule"]: r["hash"] for r in config["verbalisation"]["rules"]}
    if arm.verbalisers[RULE].hash != stored_rule[RULE]:
        raise InterpretError(f"rule {RULE}'s hash differs from the stored run's")
    return arm


def original_key(arm, record_id: str) -> CacheKey:
    """The run's own cache key for a case, under rule V3 (every fit chose it)."""
    return CacheKey(
        model=arm.model,
        revision=arm.revision,
        prompt_hash=arm.prompt.hash,
        schema_hash=schema_hash(arm.schema),
        decoding=arm.decoding,
        record_id=record_id,
        inputs_hash=arm.verbalisers[RULE].hash,
        mode=arm.cache_mode,
    )


def rationale(cached) -> str | None:
    if cached is None or cached.final is None:
        return None
    try:
        data = json.loads(cached.final.get("content") or "")
    except ValueError:
        return None
    text = data.get("rationale") if isinstance(data, dict) else None
    return text if isinstance(text, str) and text.strip() else None


def message(arm, record, narrative: str | None, questionnaire: str) -> str:
    fields = {
        "demographics": demographics_line(
            sex=record.sex, age_years=record.age_years, site=record.site
        ),
        "questionnaire": questionnaire,
    }
    if arm.uses_narrative:
        fields["narrative"] = narrative_text(narrative)
    return arm.prompt.fill(**fields)


def prepare(
    arm, dataset: Dataset, record_ids: Sequence[str], conditions: Sequence[str], run_cache
) -> tuple[list[tuple[str, str]], dict[str, dict]]:
    """Every (cache id, user message) to ask, and per case what was counted. Refuses a case
    whose run answer is not in the run's cache: the rebuild would not be the run's message."""
    by_id = {r.record_id: r for r in dataset.records}
    verbaliser = arm.verbalisers[RULE]
    asks: list[tuple[str, str]] = []
    cases: dict[str, dict] = {}
    for rid in record_ids:
        record = by_id[rid]
        cached = run_cache.get(original_key(arm, rid))
        if cached is None or cached.final is None:
            raise InterpretError(f"case {rid}: the run's answer is not in the run's cache")
        questionnaire = verbaliser.questionnaire_of(record)
        narrative = (record.narrative or "").strip() if arm.uses_narrative else None
        built = deletion.build_conditions(
            rid, narrative, questionnaire, rationale(cached), conditions
        )
        if arm.uses_narrative and message(arm, record, narrative, questionnaire) != message(
            arm, record, record.narrative, questionnaire
        ):
            raise InterpretError(f"case {rid}: the stripped narrative changes the message")
        cases[rid] = {"counts": built.counts, "conditions": {}}
        for condition, value in built.inputs.items():
            cases[rid]["conditions"][condition] = value is not None
            if value is not None:
                asks.append((f"{rid}#{condition}", message(arm, record, *value)))
    return asks, cases


def ask_all(
    arm, asks: Sequence[tuple[str, str]], progress: Callable[[str], None] | None = None
) -> dict[str, dict[str, float] | None]:
    """Ask every message through the arm's own answer path (cache, retry, parser)."""
    inputs_hash = arm.verbalisers[RULE].hash
    out: dict[str, dict[str, float] | None] = {}
    with ThreadPoolExecutor(max_workers=max(1, arm.concurrency)) as pool:
        futures = {
            pool.submit(arm._answer, key, user, inputs_hash=inputs_hash): key for key, user in asks
        }
        for done, future in enumerate(as_completed(futures), 1):
            out[futures[future]] = future.result()
            if progress and (done % 50 == 0 or done == len(futures)):
                progress(f"{done} of {len(futures)} answers")
    return out


# -- analyse ------------------------------------------------------------------------------------


def _vector(listed: Mapping[str, float] | None, causes: Sequence[str]) -> np.ndarray | None:
    if listed is None:
        return None
    v = np.array([listed.get(c, 0.0) for c in causes], dtype=np.float64)
    return v / v.sum()


def analyse(answers: Mapping[str, Any], bundle: Bundle, role: str) -> dict[str, Any]:
    """Per condition and group: the share whose top cause changed from the run's answer, and the
    mean change in the probability of the run's top cause and of the true cause; cited against
    random and against the repeat, paired over the cases that have both; for the no-narrative
    condition, agreement with and without the narrative, beside P3 (M13's clean split)."""
    causes = bundle.label_space.causes
    position = {r: i for i, r in enumerate(bundle.record_ids)}
    original = bundle.probs[role]
    groups: dict[str, list[str]] = {}
    for rid, case in answers["cases"].items():
        groups.setdefault(case["group"], []).append(rid)
    groups["all"] = sorted(answers["cases"])

    def measures(rid: str, condition: str) -> tuple[float, float, float] | None:
        v = _vector(answers["cases"][rid]["answers"].get(condition), causes)
        if v is None:
            return None
        i = position[rid]
        top = int(np.argmax(original[i]))
        truth = int(bundle.truth[i])
        return (
            float(np.argmax(v) != top),
            float(v[top] - original[i, top]),
            float(v[truth] - original[i, truth]),
        )

    out: dict[str, Any] = {"role": role, "groups": {}}
    conditions = answers["conditions"]
    for name, ids in groups.items():
        g: dict[str, Any] = {"cases": len(ids), "conditions": {}, "contrasts": {}}
        for condition in conditions:
            rows = [m for rid in ids if (m := measures(rid, condition)) is not None]
            built = sum(1 for rid in ids if answers["cases"][rid]["built"].get(condition))
            if not rows:
                g["conditions"][condition] = {"built": built, "answered": 0}
                continue
            iv = stats.mean_intervals(np.array(rows))
            g["conditions"][condition] = {
                "built": built,
                "answered": len(rows),
                "top_changed": iv[0],
                "original_top_probability_change": iv[1],
                "true_cause_probability_change": iv[2],
            }
        for cited, control in (
            (deletion.CITED_SENTENCES, deletion.RANDOM_SENTENCES),
            (deletion.CITED_SENTENCES, deletion.REPEAT),
            (deletion.CITED_ANSWERS, deletion.RANDOM_ANSWERS),
            (deletion.CITED_ANSWERS, deletion.REPEAT),
        ):
            if cited not in conditions or control not in conditions:
                continue
            pairs = [
                (a[0] - b[0], a[2] - b[2])
                for rid in ids
                if (a := measures(rid, cited)) is not None
                and (b := measures(rid, control)) is not None
            ]
            if pairs:
                iv = stats.mean_intervals(np.array(pairs))
                g["contrasts"][f"{cited} - {control}"] = {
                    "cases": len(pairs),
                    "top_changed": iv[0],
                    "true_cause_probability_change": iv[1],
                }
        if deletion.NO_NARRATIVE in conditions:
            rows = []
            for rid in ids:
                v = _vector(answers["cases"][rid]["answers"].get(deletion.NO_NARRATIVE), causes)
                if v is None:
                    continue
                i = position[rid]
                rows.append(
                    (
                        float(np.argmax(original[i]) == bundle.truth[i]),
                        float(np.argmax(v) == bundle.truth[i]),
                        float(bundle.hits(COMPARATOR)[i]),
                    )
                )
            if rows:
                a = np.array(rows)
                iv = stats.mean_intervals(
                    np.column_stack([a[:, 1] - a[:, 2], a[:, 0] - a[:, 1], a[:, 0] - a[:, 2]])
                )
                g["no_narrative_split"] = {
                    "cases": len(rows),
                    "agreement": {
                        "with_narrative": float(a[:, 0].mean()),
                        "without_narrative": float(a[:, 1].mean()),
                        "p3": float(a[:, 2].mean()),
                    },
                    "questionnaire_reading": iv[0],
                    "narrative_added": iv[1],
                    "total": iv[2],
                }
        out["groups"][name] = g
    return out


def summary(result: Mapping[str, Any]) -> list[str]:
    lines = []
    for name, g in result["groups"].items():
        lines.append(f"{name} ({g['cases']} cases):")
        for condition, c in g["conditions"].items():
            if not c.get("answered"):
                lines.append(f"  {condition:<17} built {c['built']}, answered 0")
                continue
            t = c["top_changed"]
            lines.append(
                f"  {condition:<17} top cause changed {100 * t['estimate']:.0f}% "
                f"({100 * t['low']:.0f} to {100 * t['high']:.0f}), {c['answered']} answered"
            )
        for contrast, c in g["contrasts"].items():
            t = c["top_changed"]
            lines.append(
                f"  {contrast:<36} {100 * t['estimate']:+.0f} points "
                f"({100 * t['low']:+.0f} to {100 * t['high']:+.0f})"
            )
    return lines
