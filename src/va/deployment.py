"""Fit/export P3 once, then validate and predict new records without refitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from va import __version__
from va.contract import Stage, validate
from va.cv import check_fold_file
from va.features import encode_answers
from va.folds import read_folds
from va.ingest import Dataset, load_dataset
from va.labels import LabelSpace, get_label_space
from va.paths import refuse_inside_repository
from va.policy import ThresholdPolicy

TRUSTED_SKLEARN_TYPES = {"sklearn.tree._tree.Tree"}
# The compiled sklearn tree state used by RandomForestClassifier; never trust types
# discovered from an artifact automatically. Dependency versions must match exactly.

# skops is imported only where a skops estimator is written or read. ``skops.io`` builds its
# trusted-type list with scikit-learn's ``all_estimators()``, which imports
# ``sklearn.externals.array_api_compat.torch`` and so torch itself, wherever torch is installed.
# ``va.classifiers`` refuses to fit XGBoost once torch is loaded (the two crash together), so an
# XGBoost model is saved and loaded without touching skops.


class ArtifactError(ValueError):
    """The deployment artifact is incomplete, incompatible, or has been modified."""


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _versions(family: str) -> dict[str, str]:
    names = ["numpy", "scipy", "scikit-learn", "skops"]
    if family == "xgboost":
        names.append("xgboost")
    return {name: version(name) for name in names}


def _implementation_hashes() -> dict[str, str]:
    root = Path(__file__).parent
    return {
        name: hashlib.sha256((root / name).read_text(encoding="utf-8").encode()).hexdigest()
        for name in (
            "deployment.py",
            "ingest.py",
            "features.py",
            "classifiers.py",
            "population.py",
            "policy.py",
            "contract.py",
            "pipelines/p3_structured.py",
        )
    }


def _private_json(path: Path, value: dict[str, Any]) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def export_p3(arm: Any, questions: tuple[str, ...], directory: Path, *, provenance=None) -> Path:
    """Export only fitted parameters and schema. Never serialize the arm or its OOF records."""
    if arm.model is None or arm.prior is None or arm.keep is None:
        raise ArtifactError("P3 must be fitted before export")
    destination = refuse_inside_repository(directory, "A fitted model artifact")
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    model = arm.model
    if model.estimator is None:
        kind = "constant"
        model_path = None
    elif model.candidate.family == "xgboost":
        kind = "xgboost-json"
        model_path = destination / "estimator.json"
        model.estimator.save_model(model_path)
    else:
        import skops.io as sio  # loads torch: see the note at the top

        kind = "skops"
        model_path = destination / "estimator.skops"
        sio.dump(model.estimator, model_path)
        unknown = set(sio.get_untrusted_types(file=model_path)) - TRUSTED_SKLEARN_TYPES
        if unknown:
            raise ArtifactError(f"estimator needs an explicit type audit before export: {unknown}")
    metadata = {
        "format": "va-p3-deployment-v1",
        "va_version": __version__,
        "python": platform.python_version(),
        "versions": _versions(model.candidate.family),
        "label_space": asdict(arm.label_space),
        "label_space_hash": arm.label_space.hash,
        "pipeline_version": arm.version,
        "implementation_sha256": _implementation_hashes(),
        "config_hash": arm.config_hash,
        "config": arm.config(),
        "questions": list(questions),
        "columns": list(arm.columns),
        "question_columns": arm.question_columns.tolist(),
        "keep": arm.keep.tolist(),
        "prior": arm.prior.tolist(),
        "present": list(model.present),
        "candidate": asdict(model.candidate),
        "estimator_kind": kind,
        "estimator_sha256": _sha(model_path) if model_path else None,
        "created_at": datetime.now(UTC).isoformat(),
        "training": provenance or {},
    }
    if model_path:
        model_path.chmod(0o600)
    # Written last: an interrupted export never looks like a complete artifact.
    _private_json(destination / "model.json", metadata)
    return destination


def load_p3(directory: Path):
    """Load an approved artifact with exact dependency versions and no custom trusted types.

    Hashes detect accidental modification, not hostile replacement of metadata and model.
    Operators must obtain the whole directory from an approved source.
    """
    from va.classifiers import Candidate, FittedModel
    from va.pipelines.p3_structured import StructuredSupervised

    raw = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    if raw.get("format") != "va-p3-deployment-v1" or raw.get("va_version") != __version__:
        raise ArtifactError("unsupported model artifact or package version")
    if raw.get("pipeline_version") != StructuredSupervised.version:
        raise ArtifactError("P3 implementation version differs from the artifact")
    if raw.get("implementation_sha256") != _implementation_hashes():
        raise ArtifactError("implementation differs from the model artifact")
    if raw.get("python", "").split(".")[:2] != platform.python_version().split(".")[:2]:
        raise ArtifactError("Python major/minor version differs from the artifact")
    candidate_raw = raw["candidate"]
    candidate = Candidate(
        candidate_raw["family"],
        candidate_raw["index"],
        tuple((name, value) for name, value in candidate_raw["params"]),
    )
    if candidate.family not in ("logistic", "random_forest", "mlp", "xgboost"):
        raise ArtifactError("unknown classifier family")
    if raw["versions"] != _versions(candidate.family):
        raise ArtifactError("dependency versions differ; use the model's training environment")
    space_raw = raw["label_space"]
    space = LabelSpace(**{**space_raw, "causes": tuple(space_raw["causes"])})
    if space.hash != raw["label_space_hash"]:
        raise ArtifactError("label-space hash mismatch")
    estimator = None
    kind = raw["estimator_kind"]
    if kind == "skops" and candidate.family != "xgboost":
        model_path = directory / "estimator.skops"
    elif kind == "xgboost-json" and candidate.family == "xgboost":
        model_path = directory / "estimator.json"
    elif kind == "constant" and len(raw["present"]) == 1:
        model_path = None
    else:
        raise ArtifactError("unsupported estimator representation")
    if model_path:
        if _sha(model_path) != raw["estimator_sha256"]:
            raise ArtifactError("estimator hash mismatch")
        if kind == "skops":
            import skops.io as sio  # loads torch: see the note at the top

            unknown = set(sio.get_untrusted_types(file=model_path)) - TRUSTED_SKLEARN_TYPES
            if unknown:
                raise ArtifactError(f"refusing untrusted estimator types: {unknown}")
            estimator = sio.load(model_path, trusted=sorted(TRUSTED_SKLEARN_TYPES))
        else:
            from xgboost import XGBClassifier

            estimator = XGBClassifier()
            estimator.load_model(model_path)
    arm = StructuredSupervised(space, candidates=(candidate,))
    arm.columns = tuple(raw["columns"])
    arm.question_columns = np.asarray(raw["question_columns"], dtype=int)
    arm.keep = np.asarray(raw["keep"], dtype=bool)
    arm.prior = np.asarray(raw["prior"], dtype=float)
    arm.config_hash = raw["config_hash"]
    present = tuple(raw["present"])
    if not present or not set(present) <= set(space.causes):
        raise ArtifactError("invalid fitted cause list")
    if arm.keep.shape != (len(arm.columns),) or not arm.keep.any():
        raise ArtifactError("invalid fitted feature mask")
    if (
        arm.prior.shape != (len(space),)
        or not np.isfinite(arm.prior).all()
        or np.any(arm.prior < 0)
        or not np.isclose(arm.prior.sum(), 1)
    ):
        raise ArtifactError("invalid fallback probabilities")
    arm.model = FittedModel(candidate, space.causes, present, estimator)
    arm._fitted = True
    return arm, raw


def fit_p3(data: Path, label_space: str, folds: Path, out: Path, *, codebook=None, jobs=1):
    """Select/refit on non-holdout records only, using the approved outer folds for selection."""
    from va.pipelines.base import SELECTION_FOLDS, FitContext
    from va.pipelines.p3_structured import StructuredSupervised

    refuse_inside_repository(out, "A fitted model artifact")
    if out.exists():
        raise ArtifactError("model output already exists; choose a new directory")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    space = get_label_space(label_space)
    dataset = load_dataset(data, space, codebook=codebook)
    assignment = read_folds(folds)
    check_fold_file(assignment, dataset)
    train = tuple(row.record_id for row in assignment.rows if not row.holdout)
    selection = tuple(
        (assignment.outer_train(k), assignment.outer_test(k))
        for k in range(assignment.config.n_outer)
    )
    arm = StructuredSupervised(space, n_jobs=jobs)
    context = FitContext(
        fold_id="deployment-fit",
        seed=0,
        extras={SELECTION_FOLDS: selection},
    )
    arm.fit(dataset.subset(train), [dataset.truth[r] for r in train], context=context)
    return export_p3(
        arm,
        dataset.questions,
        out,
        provenance={
            "data_sha256": _sha(data),
            "fold_scheme_hash": assignment.hash,
            "holdout_excluded": True,
            "training_records": len(train),
        },
    )


def predict_p3(model_dir: Path, data: Path, out: Path, *, explain: bool = False) -> Path:
    """Apply the stored feature schema, fit-time column mask and estimator; never call fit."""
    destination = refuse_inside_repository(out, "Predictions and explanations")
    if destination.exists():
        raise ArtifactError("prediction output already exists; choose a new directory")
    arm, metadata = load_p3(model_dir)
    dataset: Dataset = load_dataset(data, arm.label_space, for_inference=True)
    if dataset.questions != tuple(metadata["questions"]):
        raise ArtifactError("question columns/order differ from the trained model schema")
    matrix = encode_answers(dataset)
    if matrix.columns != arm.columns or not np.array_equal(
        matrix.question_columns, arm.question_columns
    ):
        raise ArtifactError("feature encoding differs from the trained model schema")
    raw = validate(arm.predict(dataset, stage=Stage.PREDICT), arm.label_space)
    predictions = ThresholdPolicy().apply(raw)
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    columns = ["sid", "predicted_cause", "top_cause", "top_probability", "abstain"]
    if explain:
        columns.append("output_summary")
    columns += [f"probability::{cause}" for cause in arm.label_space.causes]
    fd = os.open(destination / "predictions.csv", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for i, rid in enumerate(predictions.record_ids):
            top = int(np.argmax(predictions.probs[i]))
            cause, probability = arm.label_space.causes[top], float(predictions.probs[i, top])
            abstain = bool(predictions.abstain[i])
            row = [rid, "Undetermined" if abstain else cause, cause, probability, int(abstain)]
            if explain:
                row.append(
                    f"Top model output: {cause} ({probability:.3f}); "
                    f"{'abstained' if abstain else 'assigned'} under anchor-0.4. "
                    "Model-output summary, not a clinical or feature-attribution explanation."
                )
            writer.writerow([*row, *predictions.probs[i].tolist()])
    _private_json(
        destination / "manifest.json",
        {
            "kind": "p3-inference",
            "status": "succeeded",
            "va_version": __version__,
            "created_at": datetime.now(UTC).isoformat(),
            "data_sha256": _sha(data),
            "model_metadata_sha256": _sha(model_dir / "model.json"),
            "config_hash": metadata["config_hash"],
            "label_space_hash": arm.label_space.hash,
            "records": len(predictions),
            "out_of_scope_dropped": dataset.out_of_scope,
            "abstained": int(predictions.abstain.sum()),
            "policy": predictions.provenance.abstention_policy,
            "refitted": False,
            "label_space_verified": arm.label_space.verified,
        },
    )
    return destination


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="va")
    sub = parser.add_subparsers(dest="command", required=True)
    model = sub.add_parser("model")
    commands = model.add_subparsers(dest="operation", required=True)
    fit = commands.add_parser("fit-p3")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--label-space", required=True)
    fit.add_argument("--folds", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--codebook", type=Path)
    fit.add_argument("--jobs", type=int, default=1)
    predict = sub.add_parser("predict")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--data", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("--explain", action="store_true", help="include model-output summaries")
    args = parser.parse_args(argv)
    try:
        if args.command == "model":
            directory = fit_p3(
                args.data,
                args.label_space,
                args.folds,
                args.out,
                codebook=args.codebook,
                jobs=args.jobs,
            )
            print(f"Saved P3 model: {directory}")
        else:
            directory = predict_p3(args.model, args.data, args.out, explain=args.explain)
            print(f"Predictions: {directory / 'predictions.csv'}")
        return 0
    except ImportError:
        print("install the classifiers and deploy extras in this environment", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
