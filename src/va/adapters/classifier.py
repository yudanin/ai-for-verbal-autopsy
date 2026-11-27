"""The ``classifier`` component kind: a fitted P3 classifier on the coded answers.

A component of this kind holds one estimator file and, in its ``settings``, everything needed to
use it on new records without refitting: the encoded feature columns and which of them come from
questions, the fit's feature mask, the fit's cause frequencies (used when a record answered no
question), the causes the fit saw, the chosen candidate, and the exact library versions.

* **Estimator file.** XGBoost in its own JSON format (``estimator.json``); the other families
  (regression, random forest, the neural net) through skops with a fixed list of trusted types
  (``estimator.skops``), never pickle. skops is imported only for those: importing it loads torch
  wherever torch is installed (see ``va/deployment.py``), and XGBoost must not share a process
  with torch.
* **Checks** (:func:`check`, run when a package is loaded): the adapter version, P3's version,
  the feature kind, the estimator file and its kind, the exact library versions and the Python
  minor version, the shapes and values of the stored arrays, the causes against the package's
  label space, and the stored questions against the package's input header, in order.
* **Prediction** (:func:`predict`): the records are encoded as in training; the encoded columns
  must equal the stored ones exactly. The estimator is used where a record answered at least one
  question, the stored cause frequencies elsewhere. Nothing is ever refitted.

The source files' hashes are stored for information only. Loading checks the adapter version and
P3's own version instead, so a later fix elsewhere in the code does not lock out every package.
"""

from __future__ import annotations

import hashlib
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from va.contract import PredictionSet, Stage
from va.features import encode_answers
from va.ingest import Columns, Dataset
from va.package import Component, Package, PackageError, register_adapter

KIND = "classifier"
ADAPTER_VERSION = 1
#: What the classifier reads. Only the coded answers so far; P4.1's embeddings come later.
FEATURES = ("answers",)
FAMILIES = ("logistic", "random_forest", "mlp", "xgboost")
#: The compiled tree state a random forest needs, beyond skops's default trusted types.
TRUSTED_SKLEARN_TYPES = ("sklearn.tree._tree.Tree",)

_SETTINGS_KEYS = {
    "adapter_version",
    "features",
    "pipeline",
    "pipeline_version",
    "config_hash",
    "candidate",
    "estimator_kind",
    "estimator_file",
    "present",
    "questions",
    "columns",
    "question_columns",
    "keep",
    "prior",
    "versions",
    "python",
    "implementation_sha256",
}


def library_versions(family: str) -> dict[str, str]:
    """The libraries an estimator of ``family`` needs, at their installed versions."""
    names = ["numpy", "scipy", "scikit-learn"]
    names.append("xgboost" if family == "xgboost" else "skops")
    return {name: version(name) for name in names}


def _implementation_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    files = (
        "features.py",
        "classifiers.py",
        "pipelines/p3_structured.py",
        "adapters/classifier.py",
    )
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in files
        if (root / name).is_file()
    }


def write_p3(arm: Any, questions: tuple[str, ...], folder: Path, component_id: str) -> Component:
    """Save a fitted P3 into ``folder/<component_id>/`` and return its component.

    The returned component lists its file without a hash; :func:`va.package.write_package`
    hashes it. Only fitted parameters and the feature schema are written: never the training
    records, their ids, the narratives or out-of-fold arrays.
    """
    from va.pipelines.p3_structured import StructuredSupervised

    if not isinstance(arm, StructuredSupervised):
        raise PackageError("write_p3 takes a fitted P3 (StructuredSupervised)")
    if arm.model is None or arm.prior is None or arm.keep is None:
        raise PackageError("P3 must be fitted before it is saved")
    model = arm.model
    family = model.candidate.family
    directory = folder / component_id
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    if model.estimator is None:
        kind, name = "constant", None
    elif family == "xgboost":
        kind, name = "xgboost-json", f"{component_id}/estimator.json"
        model.estimator.save_model(folder / name)
    else:
        import skops.io as sio  # loads torch: see the module docstring

        kind, name = "skops", f"{component_id}/estimator.skops"
        sio.dump(model.estimator, folder / name)
        unknown = set(sio.get_untrusted_types(file=folder / name)) - set(TRUSTED_SKLEARN_TYPES)
        if unknown:
            raise PackageError(f"the estimator needs a type audit before it is saved: {unknown}")
    if name:
        (folder / name).chmod(0o600)  # XGBoost and skops write with the default mode
    settings = {
        "adapter_version": ADAPTER_VERSION,
        "features": "answers",
        "pipeline": arm.id,
        "pipeline_version": arm.version,
        "config_hash": arm.config_hash,
        "candidate": asdict(model.candidate),
        "estimator_kind": kind,
        "estimator_file": name,
        "present": list(model.present),
        "questions": list(questions),
        "columns": list(arm.columns),
        "question_columns": [int(i) for i in arm.question_columns],
        "keep": [bool(k) for k in arm.keep],
        "prior": [float(p) for p in arm.prior],
        "versions": library_versions(family),
        "python": ".".join(platform.python_version_tuple()[:2]),
        "implementation_sha256": _implementation_hashes(),
    }
    return Component(
        id=component_id,
        kind=KIND,
        files={name: ""} if name else {},
        settings=settings,
        reads=("main",),
    )


def _fail(component: Component, message: str) -> PackageError:
    return PackageError(f"component {component.id!r} ({KIND}): {message}")


def check(package: Package, component: Component) -> None:
    """Everything about the component that can be checked without loading the estimator."""
    s = component.settings
    unknown = sorted(set(s) - _SETTINGS_KEYS)
    missing = sorted(_SETTINGS_KEYS - set(s))
    if unknown or missing:
        raise _fail(component, f"settings have unknown keys {unknown} or lack {missing}")
    if s["adapter_version"] != ADAPTER_VERSION:
        raise _fail(
            component,
            f"made for adapter version {s['adapter_version']}; this tool has {ADAPTER_VERSION}",
        )
    if s["features"] not in FEATURES:
        raise _fail(component, f"features {s['features']!r} are not one of {list(FEATURES)}")
    from va.pipelines.p3_structured import StructuredSupervised

    if s["pipeline"] != StructuredSupervised.id or s["pipeline_version"] != (
        StructuredSupervised.version
    ):
        raise _fail(
            component,
            f"made by {s['pipeline']} {s['pipeline_version']}; this tool has "
            f"{StructuredSupervised.id} {StructuredSupervised.version}",
        )
    candidate = s["candidate"]
    if not isinstance(candidate, dict) or candidate.get("family") not in FAMILIES:
        raise _fail(component, "the candidate's family is not one P3 searches")
    family = candidate["family"]
    expected = {
        "constant": None,
        "xgboost-json": f"{component.id}/estimator.json",
        "skops": f"{component.id}/estimator.skops",
    }
    kind = s["estimator_kind"]
    if kind not in expected or s["estimator_file"] != expected[kind]:
        raise _fail(component, f"estimator kind {kind!r} and file {s['estimator_file']!r} differ")
    if (kind == "xgboost-json") != (family == "xgboost"):
        raise _fail(component, f"a {family} estimator cannot be stored as {kind}")
    if kind == "constant" and len(s["present"]) != 1:
        raise _fail(component, "a constant estimator stands for exactly one cause")
    listed = {s["estimator_file"]} if s["estimator_file"] else set()
    if set(component.files) != listed:
        raise _fail(component, f"lists files {sorted(component.files)}, expected {sorted(listed)}")
    if kind != "constant" and s["versions"] != library_versions(family):
        raise _fail(
            component,
            f"saved with {s['versions']}; this tool has {library_versions(family)}. A package "
            "must be used with the library versions it was saved with",
        )
    python = ".".join(platform.python_version_tuple()[:2])
    if s["python"] != python:
        raise _fail(component, f"saved with Python {s['python']}; this tool runs {python}")
    causes = set(package.label_space.causes)
    present = s["present"]
    if not present or not set(present) <= causes or len(set(present)) != len(present):
        raise _fail(component, "the fitted causes are not distinct causes of the label space")
    columns, question_columns, keep = s["columns"], s["question_columns"], s["keep"]
    if len(keep) != len(columns) or not any(keep):
        raise _fail(component, "the feature mask does not fit the feature columns")
    if not all(isinstance(i, int) and 0 <= i < len(columns) for i in question_columns):
        raise _fail(component, "the question columns are not feature column positions")
    prior = np.asarray(s["prior"], dtype=float)
    if (
        prior.shape != (len(package.label_space),)
        or not np.isfinite(prior).all()
        or np.any(prior < 0)
        or not np.isclose(prior.sum(), 1.0)
    ):
        raise _fail(component, "the cause frequencies are not a distribution over the label space")
    questions = tuple(s["questions"])
    main = package.input("main")
    context = Columns().context
    header_questions = tuple(n for n in main.header if n not in context)
    if header_questions != questions:
        raise _fail(component, "its questions differ from the main input's question columns")


def load(package: Package, component: Component) -> Any:
    """The fitted P3, rebuilt from the package without refitting."""
    from va.classifiers import Candidate, FittedModel
    from va.pipelines.p3_structured import StructuredSupervised

    s = component.settings
    raw = s["candidate"]
    candidate = Candidate(raw["family"], raw["index"], tuple((k, v) for k, v in raw["params"]))
    estimator = None
    if s["estimator_kind"] == "xgboost-json":
        from xgboost import XGBClassifier

        estimator = XGBClassifier()
        estimator.load_model(package.path(component, s["estimator_file"]))
    elif s["estimator_kind"] == "skops":
        import skops.io as sio  # loads torch: see the module docstring

        path = package.path(component, s["estimator_file"])
        unknown = set(sio.get_untrusted_types(file=path)) - set(TRUSTED_SKLEARN_TYPES)
        if unknown:
            raise _fail(component, f"the estimator holds types that are not trusted: {unknown}")
        estimator = sio.load(path, trusted=list(TRUSTED_SKLEARN_TYPES))
    arm = StructuredSupervised(package.label_space, candidates=(candidate,))
    arm.columns = tuple(s["columns"])
    arm.question_columns = np.asarray(s["question_columns"], dtype=int)
    arm.keep = np.asarray(s["keep"], dtype=bool)
    arm.prior = np.asarray(s["prior"], dtype=float)
    arm.config_hash = s["config_hash"]
    arm.model = FittedModel(candidate, package.label_space.causes, tuple(s["present"]), estimator)
    arm._fitted = True
    return arm


def predict(package: Package, component: Component, dataset: Dataset) -> PredictionSet:
    """P3's probabilities for ``dataset``, from the stored model only."""
    arm = load(package, component)
    if tuple(dataset.questions) != tuple(component.settings["questions"]):
        raise _fail(component, "the records' questions differ from the stored questions")
    matrix = encode_answers(dataset)
    if tuple(matrix.columns) != arm.columns or not np.array_equal(
        matrix.question_columns, arm.question_columns
    ):
        raise _fail(component, "the records encode to other feature columns than the stored ones")
    return arm.predict(dataset, stage=Stage.PREDICT)


register_adapter(KIND, check)
