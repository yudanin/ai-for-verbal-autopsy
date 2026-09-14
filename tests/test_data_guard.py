"""The data guard blocks what DATA_POLICY.md says, and reads what git commits.

The script is the only enforcement of the data policy, so it is tested like code: copied into
a throwaway git repository and run in both of its modes.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from va.folds import PUBLIC_LABEL_SPACES

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check-no-data.sh"
PUBLIC = "phmrc_adult_gs34"
META = "version: 1\nhash: abc\nconfig:\n  n_outer: 5\n  label_space: {label}\n"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash"
)


def _env(**extra: str) -> dict[str, str]:
    # A hook or CI step can export GIT_DIR or GIT_INDEX_FILE, which would point git at the
    # real repository instead of the throwaway one. Drop them, and ignore the user's config.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_AUTHOR_NAME="test",
        GIT_AUTHOR_EMAIL="test@example.com",
        GIT_COMMITTER_NAME="test",
        GIT_COMMITTER_EMAIL="test@example.com",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        **extra,
    )
    return env


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, env=_env())
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / "check-no-data.sh")
    return tmp_path


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, env=_env(), capture_output=True)


def _guard(cwd, mode="--staged", **env):
    result = subprocess.run(
        ["bash", str(cwd / "scripts" / "check-no-data.sh"), mode],
        cwd=cwd,
        env=_env(**env),
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stdout + result.stderr


def _stage(repo, path, content):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content.encode() if isinstance(content, str) else content)
    _git(repo, "add", "--", path)


def _both_modes(repo):
    return _guard(repo, "--staged")[0], _guard(repo, "--tracked")[0]


def test_the_allow_list_is_the_same_in_the_script_and_in_python():
    match = re.search(r'^PUBLIC_LABEL_SPACES="([^"]*)"', SCRIPT.read_text(), re.MULTILINE)
    assert match, "PUBLIC_LABEL_SPACES not found in the guard script"
    assert set(match.group(1).split()) == set(PUBLIC_LABEL_SPACES)


def test_code_and_label_spaces_pass(repo):
    _stage(repo, "label_spaces/phmrc_adult_gs34.yaml", "id: x\ncauses: [a]\n")
    _stage(repo, "src/va/module.py", "x = 1\n")
    assert _both_modes(repo) == (0, 0)


@pytest.mark.parametrize(
    "name",
    [
        "extract.csv",
        "notes/EXPORT.CSV",
        "run.rds",
        "session.RData",
        "bundle.tar.xz",
        "store.h5",
        "records.sqlite",
        "résumé.parquet",
        'we"ird.json',
    ],
)
def test_a_data_file_outside_the_allowed_directories_is_blocked(repo, name):
    _stage(repo, name, "a,b\n1,2\n")
    code, out = _guard(repo)
    assert code == 1 and "BLOCKED" in out
    assert _guard(repo, "--tracked")[0] == 1


def test_the_staged_copy_is_checked_not_the_working_copy(repo):
    _stage(repo, "data/fixtures/tiny.csv", b"x" * (256 * 1024 + 1))
    (repo / "data/fixtures/tiny.csv").write_bytes(b"a\n")  # shrunk after `git add`
    code, out = _guard(repo)
    assert code == 1 and "bytes" in out


def test_a_small_fixture_passes(repo):
    _stage(repo, "data/fixtures/tiny.csv", "a\n1\n")
    assert _both_modes(repo) == (0, 0)


def test_a_fold_file_for_a_public_label_space_passes(repo):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _stage(repo, "data/folds/folds_v1.csv", "record_id,group\nr1,r1\n")
    assert _both_modes(repo) == (0, 0)


def test_a_full_size_public_fold_file_passes_but_not_above_1_mb(repo):
    """A PHMRC adult fold file is about 360 KB, above the 256 KB fixture limit; fold files
    get 1 MB, because for them the allow-list is the control, not size."""
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _stage(repo, "data/folds/folds_v1.csv", b"r," * (360 * 1024 // 2))
    assert _both_modes(repo) == (0, 0)

    _stage(repo, "data/folds/folds_v1.csv", b"r," * (1024 * 1024 // 2 + 1))
    code, out = _guard(repo)
    assert code == 1 and "Fold files must stay below" in out


@pytest.mark.parametrize("label", ["null", "rhsp_study35"])
def test_a_fold_file_for_any_other_label_space_is_blocked(repo, label):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=label))
    _stage(repo, "data/folds/folds_v1.csv", "record_id,group\nr1,r1\n")
    code, out = _guard(repo)
    assert code == 1 and "public label spaces" in out
    assert _guard(repo, "--tracked")[0] == 1


def test_a_fold_file_without_a_meta_file_is_blocked(repo):
    _stage(repo, "data/folds/folds_v1.csv", "record_id\nr1\n")
    assert _both_modes(repo) == (1, 1)


def test_the_staged_meta_decides_not_the_working_copy(repo):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label="rhsp_study35"))
    _stage(repo, "data/folds/folds_v1.csv", "record_id\nr1\n")
    (repo / "data/folds/folds_v1.meta.yaml").write_text(META.format(label=PUBLIC))
    assert _guard(repo)[0] == 1


def test_a_committed_public_meta_covers_a_newly_staged_fold_file(repo):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _git(repo, "commit", "-qm", "meta")
    _stage(repo, "data/folds/folds_v1.csv", "record_id\nr1\n")
    assert _guard(repo)[0] == 0


def test_the_folds_readme_is_allowed(repo):
    _stage(repo, "data/folds/README.md", "# Fold files\n")
    assert _both_modes(repo) == (0, 0)


def test_the_guard_fails_closed_outside_a_repository(tmp_path):
    outside = tmp_path / "not-a-repo"
    (outside / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, outside / "scripts" / "check-no-data.sh")
    code, out = _guard(outside, GIT_CEILING_DIRECTORIES=str(tmp_path))
    assert code != 0
    assert "data guard: ok" not in out


def test_an_unknown_mode_is_refused(repo):
    code, out = _guard(repo, "--everything")
    assert code == 2 and "usage" in out
