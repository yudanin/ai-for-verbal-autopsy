"""The ``combiner`` component kind: P6.1's final combiner over its inputs' probabilities.

The component ``uses`` its input components in the order the combiner was trained on; each gives
one probability vector over the label space, and the combiner reads them side by side, as
``LearnedFusion._features`` does. The combiner is either soft voting (nothing fitted) or one of
P3's four families, saved and loaded as the ``classifier`` kind saves and loads its estimator
(:func:`va.adapters.classifier.save_estimator`).

:func:`check` runs when a package is loaded: the adapter and pipeline versions, the inputs (each a
component that gives probabilities over the label space, in the stored order), and, for a trained
combiner, every check the ``classifier`` kind makes on a saved estimator.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from va.adapters.classifier import (
    _implementation_hashes,
    check_estimator,
    library_versions,
    load_estimator,
    python_version,
    save_estimator,
)
from va.package import Component, Package, PackageError, register_adapter

KIND = "combiner"
ADAPTER_VERSION = 1
#: Component kinds whose output is a probability vector over the label space.
PROBABILITY_KINDS = ("classifier", "hosted-prompt", "combiner")
_KEYS = {
    "adapter_version",
    "pipeline",
    "pipeline_version",
    "config_hash",
    "combiner",
    "candidate",
    "estimator_kind",
    "estimator_file",
    "present",
    "inputs",
    "versions",
    "python",
    "implementation_sha256",
}


def _fail(component: Component, message: str) -> PackageError:
    return PackageError(f"component {component.id!r} ({KIND}): {message}")


def write_fusion(
    arm: Any, folder: Path, component_id: str, input_ids: tuple[str, ...]
) -> Component:
    """Save a fitted P6.1 option's combiner; ``input_ids`` are its inputs' components, in order."""
    from va.pipelines.p6_1_fusion import SOFT_VOTE_FAMILY, LearnedFusion

    if not isinstance(arm, LearnedFusion) or arm.chosen is None:
        raise PackageError("write_fusion takes a fitted P6.1 option (LearnedFusion)")
    if len(input_ids) != len(arm.inputs):
        raise PackageError(f"{arm.id} combines {len(arm.inputs)} inputs, given {len(input_ids)}")
    soft = arm.chosen.family == SOFT_VOTE_FAMILY
    if soft:
        (folder / component_id).mkdir(parents=True, exist_ok=False, mode=0o700)
        kind, name, family = "soft-vote", None, SOFT_VOTE_FAMILY
        present: list[str] = list(arm.label_space.causes)
    else:
        kind, name = save_estimator(arm.model, folder, component_id)
        family = arm.chosen.family
        present = list(arm.model.present)
    return Component(
        id=component_id,
        kind=KIND,
        files={name: ""} if name else {},
        settings={
            "adapter_version": ADAPTER_VERSION,
            "pipeline": arm.id,
            "pipeline_version": arm.version,
            "config_hash": arm.config_hash,
            "combiner": "soft-vote" if soft else "trained",
            "candidate": asdict(arm.chosen),
            "estimator_kind": kind,
            "estimator_file": name,
            "present": present,
            "inputs": [item.name for item in arm.inputs],
            "versions": {} if soft else library_versions(family),
            "python": python_version(),
            "implementation_sha256": _implementation_hashes(
                ("classifiers.py", "pipelines/p6_1_fusion.py")
            ),
        },
        uses=tuple(input_ids),
    )


def check(package: Package, component: Component) -> None:
    from va.pipelines.p6_1_fusion import LearnedFusion

    s = component.settings
    unknown, missing = sorted(set(s) - _KEYS), sorted(_KEYS - set(s))
    if unknown or missing:
        raise _fail(component, f"settings have unknown keys {unknown} or lack {missing}")
    if s["adapter_version"] != ADAPTER_VERSION:
        raise _fail(component, f"made for adapter version {s['adapter_version']}")
    if s["pipeline_version"] != LearnedFusion.version:
        raise _fail(
            component,
            f"made by version {s['pipeline_version']}; this tool has {LearnedFusion.version}",
        )
    if component.reads or not component.uses:
        raise _fail(component, "a combiner reads no input file and uses at least one component")
    if len(s["inputs"]) != len(component.uses):
        raise _fail(component, "it lists another number of inputs than it uses")
    for used in component.uses:
        kind = package.component(used).kind
        if kind not in PROBABILITY_KINDS:
            raise _fail(component, f"its input {used!r} ({kind}) gives no probabilities")
    if s["combiner"] == "soft-vote":
        if s["estimator_kind"] != "soft-vote" or s["estimator_file"] is not None or component.files:
            raise _fail(component, "soft voting has no estimator")
        if s["python"] != python_version():
            raise _fail(component, f"saved with Python {s['python']}")
    elif s["combiner"] == "trained":
        check_estimator(component, s, package.label_space, _fail)
    else:
        raise _fail(component, f"combiner {s['combiner']!r} is not soft-vote or trained")


def predict(package: Package, component: Component, inputs: list[np.ndarray]) -> np.ndarray:
    """The combined probabilities. ``inputs`` are the used components' probabilities, in the
    component's ``uses`` order, each with one row per record and one column per cause."""
    n_causes = len(package.label_space)
    if len(inputs) != len(component.uses):
        raise _fail(component, f"needs {len(component.uses)} inputs, given {len(inputs)}")
    shapes = {np.asarray(block).shape for block in inputs}
    if len(shapes) != 1 or next(iter(shapes))[1] != n_causes:
        raise _fail(component, f"its inputs must all be (records, {n_causes}); got {shapes}")
    features = np.hstack([np.asarray(block, dtype=float) for block in inputs])
    if component.settings["combiner"] == "soft-vote":
        parts = features.reshape(len(features), len(inputs), n_causes)
        averaged = parts.mean(axis=1)
        return averaged / averaged.sum(axis=1, keepdims=True)
    return load_estimator(package, component).predict_proba(features)


register_adapter(KIND, check)
