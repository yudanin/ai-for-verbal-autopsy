"""Saved P3 inference, run in processes of its own.

The cases are in ``tests/deployment_cases.py``, which pytest does not collect by itself. They
import skops, and ``skops.io`` builds its trusted-type list with scikit-learn's
``all_estimators()``, which imports ``sklearn.externals.array_api_compat.torch`` and so torch,
wherever torch is installed. ``va.classifiers`` refuses to fit XGBoost once torch is loaded (the two
crash together), so in the main test process every later XGBoost fit would fail. Run in a child
process, torch never reaches the rest of the suite.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest

from va.paths import REPO_ROOT

CASES = REPO_ROOT / "tests" / "deployment_cases.py"

needs_deploy = pytest.mark.skipif(
    importlib.util.find_spec("skops") is None, reason="needs the deploy extra (skops)"
)


def _python(*args: str, timeout: int) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(REPO_ROOT / "src"), str(REPO_ROOT / "tests"), os.environ.get("PYTHONPATH", "")]
        ),
    }
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@needs_deploy
def test_the_saved_model_cases_pass_in_their_own_process():
    result = _python("-m", "pytest", "-q", "-p", "no:cacheprovider", str(CASES), timeout=900)
    assert result.returncode == 0, result.stdout[-8000:] + result.stderr[-4000:]


#: Fits a one-candidate XGBoost P3, saves it, loads it and predicts, all in one fresh process, and
#: prints whether torch was imported along the way.
_XGBOOST_ROUND_TRIP = """
import sys, tempfile
from pathlib import Path
from twin_fixture import write_data_file
from va.classifiers import Candidate
from va.deployment import export_p3, predict_p3
from va.folds import FoldConfig, build_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.pipelines.base import SELECTION_FOLDS, FitContext
from va.pipelines.p3_structured import StructuredSupervised

space = get_label_space("rakai_study34")
tmp = Path(tempfile.mkdtemp())
data = write_data_file(tmp / "training.csv")
dataset = load_dataset(data, space)
ids = dataset.labelled_ids
config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=space.id)
folds = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
train = tuple(r.record_id for r in folds.rows if not r.holdout)
selection = tuple((folds.outer_train(k), folds.outer_test(k)) for k in range(3))
arm = StructuredSupervised(space, candidates=(Candidate("xgboost", 0, (("n_estimators", 5),)),))
arm.fit(dataset.subset(train), [dataset.truth[r] for r in train],
        context=FitContext(fold_id="deployment-fit", extras={SELECTION_FOLDS: selection}))
model = export_p3(arm, dataset.questions, tmp / "model")
predict_p3(model, data, tmp / "predictions")
print("estimator:", sorted(p.name for p in model.iterdir()))
print("torch loaded:", "torch" in sys.modules)
"""


@needs_deploy
def test_an_xgboost_model_is_saved_loaded_and_used_without_importing_torch():
    result = _python("-c", _XGBOOST_ROUND_TRIP, timeout=300)
    assert result.returncode == 0, result.stderr[-4000:]
    assert "estimator.json" in result.stdout
    assert "torch loaded: False" in result.stdout
