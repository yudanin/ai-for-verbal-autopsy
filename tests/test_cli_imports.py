"""``va`` must start without the optional extras it does not need.

The engine-adapter CI job installs only the dev extra: P1 and P2 run from machines without
scikit-learn. Any module ``va.cli`` imports at start-up that needs scikit-learn breaks every
``va`` command there, ``va openva`` and ``va convert who2016`` included.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

CHILD = """
import importlib.abc
import sys


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ("sklearn", "xgboost", "torch"):
            raise ModuleNotFoundError(f"No module named {name!r}")


sys.meta_path.insert(0, Block())
sys.path.insert(0, sys.argv[1])
import va.cli  # noqa: E402,F401
"""


def test_va_cli_imports_without_sklearn_xgboost_or_torch():
    done = subprocess.run(
        [sys.executable, "-c", CHILD, str(SRC)], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
