"""The ``classifier`` component kind: a fitted P3 or P4.1 classifier, used without refitting.

Two feature kinds:

* ``answers`` (P3): the coded answers, encoded as in training. The settings hold the encoded
  feature columns and which come from questions, the fit's feature mask and the questions in
  order; the encoded columns of new records must equal the stored ones exactly. A record that
  answered no question gets the stored cause frequencies.
* ``embedding`` (P4.1): the e5 vectors of the narratives, from the ``embedder`` component this one
  uses. A record without a narrative gets the stored cause frequencies, as in training.

Both store the chosen candidate, the causes the fit saw, the cause frequencies and the exact
library versions, and one estimator file:

* XGBoost in its own JSON format (``estimator.json``); the other families (regression, random
  forest, the neural net) through skops with a fixed list of trusted types (``estimator.skops``),
  never pickle. skops is imported only for those: importing it loads torch wherever torch is
  installed (see ``va/deployment.py``), and XGBoost must not share a process with torch.
* :func:`check` runs when a package is loaded: the adapter version, the pipeline's version, the
  feature kind and its settings, the estimator file and its kind, the exact library and Python
  versions, the stored arrays, the causes against the label space, and, for ``answers``, the
  questions against the input header in order; for ``embedding``, that the component uses one
  embedder of the same dimension.

The source files' hashes are stored for information only. Loading checks the adapter version and
the pipeline's own version instead, so a later fix elsewhere does not lock out every package.
:func:`save_estimator` and :func:`load_estimator` are shared with the ``combiner`` kind.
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
FEATURES = ("answers", "embedding")
FAMILIES = ("logistic", "random_forest", "mlp", "xgboost")
#: The compiled tree state a random forest needs, beyond skops's default trusted types.
TRUSTED_SKLEARN_TYPES = ("sklearn.tree._tree.Tree",)

_COMMON_KEYS = {
    "adapter_version",
    "features",
    "pipeline",
    "pipeline_version",
    "config_hash",
    "candidate",
    "estimator_kind",
    "estimator_file",
    "present",
    "prior",
    "versions",
    "python",
    "implementation_sha256",
}
_FEATURE_KEYS = {
    "answers": {"questions", "columns", "question_columns", "keep"},
    "embedding": {"dimension"},
}


def library_versions(family: str) -> dict[str, str]:
    """The libraries an estimator of ``family`` needs, at their installed versions."""
    names = ["numpy", "scipy", "scikit-learn"]
    names.append("xgboost" if family == "xgboost" else "skops")
    return {name: version(name) for name in names}


def python_version() -> str:
    return ".".join(platform.python_version_tuple()[:2])


def _implementation_hashes(files: tuple[str, ...]) -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in files
        if (root / name).is_file()
    }


def save_estimator(model: Any, folder: Path, component_id: str) -> tuple[str, str | None]:
    """Write a fitted model's estimator into ``folder/<component_id>/``: (kind, file name)."""
    directory = folder / component_id
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    if model.estimator is None:
        return "constant", None
    if model.candidate.family == "xgboost":
        name = f"{component_id}/estimator.json"
        model.estimator.save_model(folder / name)
        kind = "xgboost-json"
    else:
        import skops.io as sio  # loads torch: see the module docstring

        name = f"{component_id}/estimator.skops"
        sio.dump(model.estimator, folder / name)
        unknown = set(sio.get_untrusted_types(file=folder / name)) - set(TRUSTED_SKLEARN_TYPES)
        if unknown:
            raise PackageError(f"the estimator needs a type audit before it is saved: {unknown}")
        kind = "skops"
    (folder / name).chmod(0o600)  # XGBoost and skops write with the default mode
    return kind, name


def check_estimator(component: Component, s: dict[str, Any], label_space: Any, fail) -> str:
    """The checks every saved estimator shares; returns its family."""
    candidate = s["candidate"]
    if not isinstance(candidate, dict) or candidate.get("family") not in FAMILIES:
        raise fail(component, "the candidate's family is not one this tool can load")
    family = candidate["family"]
    expected = {
        "constant": None,
        "xgboost-json": f"{component.id}/estimator.json",
        "skops": f"{component.id}/estimator.skops",
    }
    kind = s["estimator_kind"]
    if kind not in expected or s["estimator_file"] != expected[kind]:
        raise fail(component, f"estimator kind {kind!r} and file {s['estimator_file']!r} differ")
    if (kind == "xgboost-json") != (family == "xgboost"):
        raise fail(component, f"a {family} estimator cannot be stored as {kind}")
    if kind == "constant" and len(s["present"]) != 1:
        raise fail(component, "a constant estimator stands for exactly one cause")
    listed = {s["estimator_file"]} if s["estimator_file"] else set()
    if set(component.files) != listed:
        raise fail(component, f"lists files {sorted(component.files)}, expected {sorted(listed)}")
    if kind != "constant" and s["versions"] != library_versions(family):
        raise fail(
            component,
            f"saved with {s['versions']}; this tool has {library_versions(family)}. A package "
            "must be used with the library versions it was saved with",
        )
    if s["python"] != python_version():
        raise fail(component, f"saved with Python {s['python']}; this tool runs {python_version()}")
    causes = set(label_space.causes)
    present = s["present"]
    if not present or not set(present) <= causes or len(set(present)) != len(present):
        raise fail(component, "the fitted causes are not distinct causes of the label space")
    return family


def load_estimator(package: Package, component: Component) -> Any:
    """The fitted model (a :class:`va.classifiers.FittedModel`) from the package."""
    from va.classifiers import Candidate, FittedModel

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
    return FittedModel(candidate, package.label_space.causes, tuple(s["present"]), estimator)


def _base_settings(arm: Any, features: str, kind: str, name: str | None) -> dict[str, Any]:
    family = arm.model.candidate.family
    return {
        "adapter_version": ADAPTER_VERSION,
        "features": features,
        "pipeline": arm.id,
        "pipeline_version": arm.version,
        "config_hash": arm.config_hash,
        "candidate": asdict(arm.model.candidate),
        "estimator_kind": kind,
        "estimator_file": name,
        "present": list(arm.model.present),
        "prior": [float(p) for p in arm.prior],
        "versions": library_versions(family),
        "python": python_version(),
    }


def write_p3(arm: Any, questions: tuple[str, ...], folder: Path, component_id: str) -> Component:
    """Save a fitted P3 into ``folder/<component_id>/`` and return its component.

    Only fitted parameters and the feature schema are written: never the training records, their
    ids, the narratives or out-of-fold arrays. :func:`va.package.write_package` hashes the file.
    """
    from va.pipelines.p3_structured import StructuredSupervised

    if not isinstance(arm, StructuredSupervised):
        raise PackageError("write_p3 takes a fitted P3 (StructuredSupervised)")
    if arm.model is None or arm.prior is None or arm.keep is None:
        raise PackageError("P3 must be fitted before it is saved")
    kind, name = save_estimator(arm.model, folder, component_id)
    settings = _base_settings(arm, "answers", kind, name)
    settings.update(
        {
            "questions": list(questions),
            "columns": list(arm.columns),
            "question_columns": [int(i) for i in arm.question_columns],
            "keep": [bool(k) for k in arm.keep],
            "implementation_sha256": _implementation_hashes(
                ("features.py", "classifiers.py", "pipelines/p3_structured.py")
            ),
        }
    )
    return Component(
        id=component_id,
        kind=KIND,
        files={name: ""} if name else {},
        settings=settings,
        reads=("main",),
    )


def write_p4_1(arm: Any, folder: Path, component_id: str, embedder_id: str) -> Component:
    """Save a fitted P4.1's classifier; it reads the vectors of component ``embedder_id``."""
    from va.pipelines.p4_1_embedding import FrozenEmbeddingClassifier

    if not isinstance(arm, FrozenEmbeddingClassifier):
        raise PackageError("write_p4_1 takes a fitted P4.1 (FrozenEmbeddingClassifier)")
    if arm.model is None or arm.prior is None:
        raise PackageError("P4.1 must be fitted before it is saved")
    kind, name = save_estimator(arm.model, folder, component_id)
    settings = _base_settings(arm, "embedding", kind, name)
    settings.update(
        {
            "dimension": int(arm.embedder.spec.dimension),
            "implementation_sha256": _implementation_hashes(
                ("classifiers.py", "pipelines/p4_1_embedding.py")
            ),
        }
    )
    return Component(
        id=component_id,
        kind=KIND,
        files={name: ""} if name else {},
        settings=settings,
        uses=(embedder_id,),
    )


def _fail(component: Component, message: str) -> PackageError:
    return PackageError(f"component {component.id!r} ({KIND}): {message}")


def _pipeline_class(features: str):
    if features == "answers":
        from va.pipelines.p3_structured import StructuredSupervised

        return StructuredSupervised
    from va.pipelines.p4_1_embedding import FrozenEmbeddingClassifier

    return FrozenEmbeddingClassifier


def check(package: Package, component: Component) -> None:
    """Everything about the component that can be checked without loading the estimator."""
    s = component.settings
    features = s.get("features")
    if features not in FEATURES:
        raise _fail(component, f"features {features!r} are not one of {list(FEATURES)}")
    keys = _COMMON_KEYS | _FEATURE_KEYS[features]
    unknown, missing = sorted(set(s) - keys), sorted(keys - set(s))
    if unknown or missing:
        raise _fail(component, f"settings have unknown keys {unknown} or lack {missing}")
    if s["adapter_version"] != ADAPTER_VERSION:
        raise _fail(
            component,
            f"made for adapter version {s['adapter_version']}; this tool has {ADAPTER_VERSION}",
        )
    pipeline = _pipeline_class(features)
    if s["pipeline"] != pipeline.id or s["pipeline_version"] != pipeline.version:
        raise _fail(
            component,
            f"made by {s['pipeline']} {s['pipeline_version']}; this tool has "
            f"{pipeline.id} {pipeline.version}",
        )
    check_estimator(component, s, package.label_space, _fail)
    prior = np.asarray(s["prior"], dtype=float)
    if (
        prior.shape != (len(package.label_space),)
        or not np.isfinite(prior).all()
        or np.any(prior < 0)
        or not np.isclose(prior.sum(), 1.0)
    ):
        raise _fail(component, "the cause frequencies are not a distribution over the label space")
    if features == "answers":
        columns, question_columns, keep = s["columns"], s["question_columns"], s["keep"]
        if len(keep) != len(columns) or not any(keep):
            raise _fail(component, "the feature mask does not fit the feature columns")
        if not all(isinstance(i, int) and 0 <= i < len(columns) for i in question_columns):
            raise _fail(component, "the question columns are not feature column positions")
        if component.uses or component.reads != ("main",):
            raise _fail(component, "a classifier on the answers reads the main input only")
        context = Columns().context
        header_questions = tuple(n for n in package.input("main").header if n not in context)
        if header_questions != tuple(s["questions"]):
            raise _fail(component, "its questions differ from the main input's question columns")
    else:
        if component.reads or len(component.uses) != 1:
            raise _fail(component, "a classifier on embeddings uses exactly one embedder")
        source = package.component(component.uses[0])
        if source.kind != "embedder":
            raise _fail(component, f"it uses {source.id!r}, which is not an embedder")
        if s["dimension"] != source.settings["spec"]["dimension"]:
            raise _fail(component, "its dimension differs from the embedder's")


def load(package: Package, component: Component) -> Any:
    """The fitted P3, rebuilt from the package without refitting (``answers`` only)."""
    from va.pipelines.p3_structured import StructuredSupervised

    s = component.settings
    model = load_estimator(package, component)
    arm = StructuredSupervised(package.label_space, candidates=(model.candidate,))
    arm.columns = tuple(s["columns"])
    arm.question_columns = np.asarray(s["question_columns"], dtype=int)
    arm.keep = np.asarray(s["keep"], dtype=bool)
    arm.prior = np.asarray(s["prior"], dtype=float)
    arm.config_hash = s["config_hash"]
    arm.model = model
    arm._fitted = True
    return arm


def predict(package: Package, component: Component, dataset: Dataset) -> PredictionSet:
    """P3's probabilities for ``dataset``, from the stored model only."""
    if component.settings["features"] != "answers":
        raise _fail(component, "predict() is for the answers; use predict_embedding()")
    arm = load(package, component)
    if tuple(dataset.questions) != tuple(component.settings["questions"]):
        raise _fail(component, "the records' questions differ from the stored questions")
    matrix = encode_answers(dataset)
    if tuple(matrix.columns) != arm.columns or not np.array_equal(
        matrix.question_columns, arm.question_columns
    ):
        raise _fail(component, "the records encode to other feature columns than the stored ones")
    return arm.predict(dataset, stage=Stage.PREDICT)


def predict_embedding(package: Package, component: Component, embeddings: Any) -> np.ndarray:
    """P4.1's probabilities, one row per record of ``embeddings.record_ids``: the stored model
    where the record has a narrative, the stored cause frequencies where it has none."""
    if component.settings["features"] != "embedding":
        raise _fail(component, "predict_embedding() is for embeddings")
    model = load_estimator(package, component)
    prior = np.asarray(component.settings["prior"], dtype=float)
    probs = np.tile(prior, (len(embeddings.record_ids), 1))
    if len(embeddings.with_text):
        if embeddings.vectors.shape[1] != component.settings["dimension"]:
            raise _fail(component, "the vectors' dimension differs from the stored one")
        row = {r: i for i, r in enumerate(embeddings.record_ids)}
        rows = [row[r] for r in embeddings.with_text]
        probs[rows] = model.predict_proba(embeddings.vectors)
    return probs


register_adapter(KIND, check)
