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
from pathlib import Path
from typing import Any

import yaml

from va.cv import check_fold_file
from va.folds import FoldAssignment
from va.ingest import Dataset
from va.metrics import ArmReport
from va.score import score_arm
from va.store import find_arm_runs, load_arm_run

#: The format of a store summary, which the viewer page checks.
SUMMARY_FORMAT = "va-runs-1"

#: The selection log an arm may write beside its stored run.
SELECTION_LOG = "selection.json"

#: The explanation log the runner's hook produces, one entry per outer fold.
IMPORTANCE_LOG = "importance.json"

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
    "failures",
    "warnings",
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
    return {"format": SUMMARY_FORMAT, "generated_at": generated, "runs": runs}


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
            {"policy": s.policy, "outer": _report(s.outer), "holdout": _report(s.holdout)}
            for s in score_arm(run, dataset.truth, label_space)
        ],
        "config": log.get("config"),
        "fits": [{key: fit.get(key) for key in _FIT_KEYS} for fit in log.get("fits", [])],
        "explanations": [
            {key: fold[key] for key in _EXPLANATION_KEYS if key in fold} for fold in folds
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
    }
