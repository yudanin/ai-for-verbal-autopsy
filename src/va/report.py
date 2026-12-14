"""Run summaries: everything the run viewer shows, as aggregates only.

A summary never holds a record id or a value for a single record. DATA_POLICY.md lets only
aggregates leave the machine. A summary holds:

* the run's provenance: model, version, config hash, fold scheme and label space;
* its configuration and selection log, when the arm wrote one (``selection.json``);
* its scores against the physician cause in both runs, for the pooled outer folds and the holdout
  (:func:`va.score.score_arm`);
* what each fit leaned on, when the arm's features have names (``importance.json``): the
  questions whose permutation costs the most agreement, and McFadden's pseudo-R².

A run on stand-in data carries ``stand_in: true``, so the viewer can say its numbers are not
results. A data file is a stand-in when the ``manifest.yaml`` beside it names a stand-in generator.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from va.cause_groups import groupings_for, regroup, regroup_truth
from va.cv import check_fold_file, pool_outer
from va.folds import FoldAssignment
from va.hypotheses import load as load_hypotheses
from va.ingest import Dataset
from va.labels import LabelSpace
from va.llm import effort_of, thinking_mode
from va.metrics import ArmReport
from va.metrics.confusion import confusion_counts
from va.policy import ANSWER_ALWAYS
from va.score import score_arm
from va.store import find_arm_runs, load_arm_run

#: The format of a store summary, which the viewer page checks.
SUMMARY_FORMAT = "va-runs-1"

#: The selection log an arm may write beside its stored run.
SELECTION_LOG = "selection.json"

#: The explanation log the runner's hook produces, one entry per outer fold.
IMPORTANCE_LOG = "importance.json"

#: What the summary keeps of an engine arm's per-fit record (``p1.json`` / ``p2.json``): counts,
#: seconds, chain lengths and verdicts — never a record.
_ENGINE_FOLD_KEYS = (
    "fold_id",
    "stage",
    "training_records",
    "training_causes",
    "scored_records",
    "records_without_a_row",
    "seconds",
    "converged",
    "chain_extensions",
    "nsim_effective",
    "imprecise_causes",
    "reused",
)

#: Generators whose data files are stand-ins: their numbers are never results.
STAND_IN_GENERATORS = frozenset({"format-twin"})

_EXPLANATION_KEYS = (
    "fold_id",
    "n",
    "pseudo_r2",
    "pseudo_r2_smoothing",
    "records_without_probability",
    "records_missing_from_prior",
    "metric",
    "baseline",
    "groups",
    "groups_measured",
    "coefficients",
)

_FIT_KEYS = (
    "fold_id",
    "chosen",
    "chosen_agreement",
    "best_by_family",
    "scores",
    "csmf_resampled",
    "constraint",
    "csmf_margin",
    "constraint_fallback",
    "selection_fold_picks",
    "failures",
    "warnings",
    "seconds",
)


def is_stand_in(data_path: str | Path) -> bool:
    """Whether the data file was written by a stand-in generator, from the manifest beside it."""
    manifest = Path(data_path).parent / "manifest.yaml"
    if not manifest.exists():
        return False
    try:
        content = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return False
    return isinstance(content, dict) and content.get("generator") in STAND_IN_GENERATORS


def summarize_store(
    results: str | Path,
    dataset: Dataset,
    assignment: FoldAssignment,
    *,
    data_path: str | Path,
    data_url: str | None = None,
) -> dict[str, Any]:
    """Summaries of every run stored under ``results`` for the fold file's scheme.

    ``data_url`` is shown on the page as a link on the data file's name. Give one only for a
    file the viewers may open: the page is read by everyone who has the access code.
    """
    check_fold_file(assignment, dataset)
    stand_in = is_stand_in(data_path)
    runs = [
        summarize_run(
            directory,
            dataset,
            assignment,
            stand_in=stand_in,
            data_name=Path(data_path).name,
            data_url=data_url,
        )
        for _, directory in sorted(find_arm_runs(results, assignment.hash).items())
    ]
    generated = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
    tests = load_hypotheses(results, assignment.hash, find_arm_runs(results, assignment.hash))
    return {
        "format": SUMMARY_FORMAT,
        "generated_at": generated,
        "runs": runs,
        "hypothesis_tests": tests,
    }


def summarize_run(
    directory: str | Path,
    dataset: Dataset,
    assignment: FoldAssignment,
    *,
    stand_in: bool,
    data_name: str,
    data_url: str | None = None,
) -> dict[str, Any]:
    """The summary of one stored run."""
    label_space = dataset.label_space
    run = load_arm_run(directory, label_space)
    provenance = run.outer[0].provenance
    log_path = Path(directory) / SELECTION_LOG
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    explained = Path(directory) / IMPORTANCE_LOG
    folds = (
        json.loads(explained.read_text(encoding="utf-8")).get("folds", [])
        if explained.exists()
        else []
    )
    llm = _llm_record(Path(directory))
    finetune = _finetune_record(Path(directory))
    engine = (
        None
        if llm or finetune
        else _engine_record(Path(directory) / f"{run.model_id.lower()}.json")
    )
    return {
        "model_id": run.model_id,
        "model_version": provenance.model_version,
        "config_hash": provenance.config_hash,
        "fold_scheme_hash": run.fold_scheme_hash,
        "label_space": {
            "id": label_space.id,
            "hash": label_space.hash,
            "causes": len(label_space),
            "verified": label_space.verified,
        },
        "created_at": min(s.provenance.created_at for s in run.sets()).isoformat(),
        "stand_in": stand_in,
        "data": {
            "file": data_name,
            "url": data_url,
            "labelled": len(dataset.labelled_ids),
            "holdout": len(assignment.holdout_ids),
            "outer_folds": assignment.config.n_outer,
            "inner_folds": assignment.config.n_inner,
        },
        "results": [
            {
                "policy": s.policy,
                "outer": _report(s.outer),
                "holdout": _report(s.holdout),
                # The same at each cause-grouping level (va.cause_groups), finest first.
                "levels": [
                    {
                        "key": level.key,
                        "label": level.label,
                        "groups": level.n_groups,
                        "outer": _report(level.outer),
                        "holdout": _report(level.holdout),
                    }
                    for level in s.levels
                ],
            }
            for s in score_arm(run, dataset.truth, label_space)
        ],
        "config": log.get("config"),
        "fits": [{key: fit.get(key) for key in _FIT_KEYS} for fit in log.get("fits", [])],
        "explanations": [
            {key: fold[key] for key in _EXPLANATION_KEYS if key in fold} for fold in folds
        ],
        "confusion": confusion_levels(run, dataset.truth, label_space),
        "engine": engine,
        "llm": llm,
        "finetune": finetune,
    }


def confusion_levels(run: Any, truth: dict[str, str], label_space: LabelSpace) -> dict[str, Any]:
    """The run's confusion matrices under "answer always" (:mod:`va.metrics.confusion`): for the
    pooled outer folds and the holdout, at the label space's causes and at each grouping level.

    At the causes level the causes are ordered by their group in the first grouping (WHO 2022 for
    PHMRC), so confusion inside a group sits near the diagonal, and ``groups`` names each cause's
    group. A grouped level sums the probabilities into groups before the top group is taken, as
    the scores do (:func:`va.score.score_arm`), so its matrix is not the causes' matrix summed.
    """
    sets = {"outer": pool_outer(run.outer, label_space), "holdout": run.holdout}
    groupings = groupings_for(label_space)
    order = list(label_space.causes)
    groups = None
    if groupings:
        first = groupings[0]
        rank = {group: i for i, group in enumerate(first.groups)}
        order.sort(key=lambda cause: rank[first.cause_group[cause]])  # stable: label order within
        groups = [first.cause_group[cause] for cause in order]

    def counts(predictions, level_truth, space, level_order):
        if predictions is None:
            return None
        return confusion_counts(ANSWER_ALWAYS.apply(predictions), level_truth, space, level_order)

    levels = [
        {
            "key": "",
            "label": f"{len(order)} causes",
            "causes": order,
            "groups": groups,
            **{name: counts(p, truth, label_space, order) for name, p in sets.items()},
        }
    ]
    for grouping in groupings:
        grouped_truth = regroup_truth(truth, grouping)
        level = {
            "key": grouping.key,
            "label": grouping.label,
            "causes": list(grouping.groups),
            "groups": None,
        }
        for name, predictions in sets.items():
            grouped = (
                regroup(predictions, label_space, grouping)
                if predictions is not None
                else (None, None)
            )
            level[name] = counts(grouped[0], grouped_truth, grouped[1], list(grouping.groups))
        levels.append(level)
    return {"policy": ANSWER_ALWAYS.name, "levels": levels}


#: What the summary keeps of a prompted arm's fit record: counts and tokens, never an answer.
_LLM_FIT_KEYS = (
    "fold_id",
    "chosen",
    "asked",
    "cached",
    "retried",
    "failed",
    "no_narrative",
    "prompt_tokens",
    "completion_tokens",
    "backend_seconds",
)


#: The run records a prompted arm writes beside its stored run: P5's, then the fusion arms'.
PROMPTED_RECORDS = ("p5.json", "prompted.json")


def prompted_record_path(directory: Path) -> Path | None:
    """The prompted arm's run record in ``directory``, if the run is a prompted arm's."""
    for name in PROMPTED_RECORDS:
        if (directory / name).exists():
            return directory / name
    return None


def _llm_record(directory: Path) -> dict[str, Any] | None:
    """A prompted arm's run record (``p5.json`` or ``prompted.json``) and, when present, its
    repeatability check, reduced to what a page may show: the configuration, the prompt text
    (which holds no data), the sample prompts (fabricated data), the backend's fingerprints,
    per-fit counts and tokens, and the A6 constraints. Never a narrative or an answer."""
    path = prompted_record_path(directory)
    if path is None:
        return None
    log = json.loads(path.read_text(encoding="utf-8"))
    config = log.get("config") or {}
    repeat_path = directory / "repeatability.json"
    repeat = json.loads(repeat_path.read_text(encoding="utf-8")) if repeat_path.exists() else None
    if repeat is not None:
        repeat = {
            key: repeat.get(key)
            for key in ("records", "passes", "pairs", "top_cause_same_min", "mean_mass_moved_max")
        }
    return {
        "prompt": config.get("prompt"),
        "prompt_text": log.get("prompt_text"),
        "model": config.get("model"),
        "revision": config.get("revision"),
        "thinking": thinking_mode(config.get("request_extra")),
        "effort": effort_of(config.get("request_extra")),
        "decoding": config.get("decoding"),
        "schema_hash": config.get("schema_hash"),
        "max_causes": config.get("max_causes"),
        "no_narrative": config.get("no_narrative"),
        "failed_answer": config.get("failed_answer"),
        "inputs": config.get("inputs"),
        "verbalisation": config.get("verbalisation"),
        "sample_prompts": log.get("sample_prompts"),
        "constraints": log.get("constraints"),
        "backend": log.get("backend"),
        "fits": [
            {key: fit.get(key) for key in _LLM_FIT_KEYS if key in fit}
            for fit in log.get("fits") or []
        ],
        "totals": {
            key: (log.get("totals") or {}).get(key) for key in (*_LLM_FIT_KEYS[1:], "fingerprints")
        },
        "seconds": log.get("seconds"),
        "repeatability": repeat,
    }


#: The run record a fine-tuned arm (P4.2, P6.3) writes beside its stored run.
FINETUNE_RECORD = "finetune.json"

#: What the summary keeps of a fine-tuned fit's job: aggregates and checksums, never a record.
_FINETUNE_JOB_KEYS = (
    "best_epoch",
    "epochs_trained",
    "epochs",
    "train_tokens",
    "wall_seconds",
    "tokens_per_second",
    "truncated",
    "peak_memory_gb",
    "gpu",
    "adapter_sha256",
)


def _finetune_job(fit: dict[str, Any] | None) -> dict[str, Any] | None:
    if not fit:
        return None
    return {key: fit.get(key) for key in _FINETUNE_JOB_KEYS if key in fit}


def _finetune_record(directory: Path) -> dict[str, Any] | None:
    """A fine-tuned arm's run record, reduced to what a page may show: the model, the
    framework, the classification layer, the settings, and per fit what the search found and
    what each job cost. ``None`` for every other arm."""
    path = directory / FINETUNE_RECORD
    if not path.exists():
        return None
    log = json.loads(path.read_text(encoding="utf-8"))
    config = log.get("config") or {}
    return {
        "model": config.get("model"),
        "revision": config.get("revision"),
        "framework": config.get("framework"),
        "head": config.get("head"),
        "inputs": config.get("inputs"),
        "template": config.get("template"),
        "settings": config.get("settings"),
        "candidates": config.get("candidates"),
        "selection": config.get("selection"),
        "makes_oof": config.get("makes_oof"),
        "no_text": config.get("no_text"),
        "texts": log.get("texts"),
        "pod": log.get("pod"),
        "fits": [
            {
                "fold_id": fit.get("fold_id"),
                "chosen": fit.get("chosen"),
                "chosen_agreement": fit.get("chosen_agreement"),
                "search": [
                    {
                        "name": s.get("name"),
                        "agreement": s.get("agreement"),
                        "best_epoch": s.get("best_epoch"),
                        "job": _finetune_job(s.get("fit")),
                    }
                    for s in fit.get("search") or []
                ],
                "final": _finetune_job((fit.get("final") or {}).get("fit")),
                "out_of_fold": [_finetune_job(job) for job in fit.get("out_of_fold") or []],
                "seconds": fit.get("seconds"),
            }
            for fit in log.get("fits") or []
        ],
        "totals": log.get("totals"),
        "seconds": log.get("seconds"),
    }


def _engine_record(path: Path) -> dict[str, Any] | None:
    """An engine arm's per-fit record, reduced to aggregates: what P1 and P2 write beside a run.

    ``None`` when the arm wrote none (the learned arms, and engine runs made in WHO mode before
    the record existed).
    """
    if not path.exists():
        return None
    log = json.loads(path.read_text(encoding="utf-8"))
    config = log.get("config") or {}
    return {
        "settings": (config.get("engine") or {}),
        "fits": log.get("engine_fits"),
        "seconds": log.get("seconds"),
        "converged": log.get("converged"),
        "allow_imprecise": list(log.get("allow_imprecise") or []),
        "imprecise_fits": [
            {
                "fold_id": f.get("fold_id"),
                "stage": f.get("stage"),
                "causes": list(f.get("causes") or []),
            }
            for f in log.get("imprecise_fits") or []
        ],
        "reused_fits": log.get("reused_fits", 0),
        "folds": [
            {key: fold.get(key) for key in _ENGINE_FOLD_KEYS if key in fold}
            for fold in log.get("folds") or []
        ],
    }


def _report(report: ArmReport | None) -> dict[str, Any] | None:
    if report is None:
        return None
    agreement = report.agreement
    return {
        "n": agreement.n,
        "agreement": agreement.agreement,
        "coverage": agreement.coverage,
        "answered_agreement": agreement.conditional_agreement,
        "csmf_accuracy": report.csmf_accuracy,
        "cccsmf": report.cccsmf,
        "csmf_accuracy_resampled": report.csmf_accuracy_resampled,
        "cccsmf_resampled": report.cccsmf_resampled,
        "ccc": report.ccc,
        "ccc_n_causes": report.ccc_n_causes,
        "ece": report.calibration.ece,
        "top5": report.top5,
        "pccc1": report.pccc1,
        "csmf_chance": report.csmf_chance,
        **(asdict(report.classification) if report.classification is not None else {}),
    }
