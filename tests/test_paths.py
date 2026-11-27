"""Where output may land: this checkout is found by its marker, and no git working tree at all
takes record-level data."""

from __future__ import annotations

from pathlib import Path

import pytest

from va.paths import (
    REPO_ROOT,
    InsideRepositoryError,
    git_work_tree_of,
    inside_repository,
    refuse_inside_repository,
)


def test_the_repository_root_is_the_folder_that_holds_the_project_file():
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert (REPO_ROOT / "src" / "va").is_dir()
    assert inside_repository(REPO_ROOT / "results" / "anything")


def test_a_path_outside_version_control_is_accepted(tmp_path):
    target = tmp_path / "results" / "run"
    assert refuse_inside_repository(target, "A prediction set") == target.resolve()


def test_output_inside_another_git_working_tree_is_refused(tmp_path):
    """A second clone, a worktree, or the user's own notes repository has its own hooks and CI,
    which this repository's data guard never runs. The policy is no repository at all."""
    other = tmp_path / "notes"
    (other / ".git").mkdir(parents=True)
    target = other / "results" / "folds.csv"
    with pytest.raises(InsideRepositoryError, match="git working tree"):
        refuse_inside_repository(target, "A fold file")
    assert git_work_tree_of(target) == other
    # A linked worktree keeps a .git file, not a folder, and is refused the same way.
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    with pytest.raises(InsideRepositoryError, match="git working tree"):
        refuse_inside_repository(linked / "out.csv", "A fold file")


def test_this_repository_is_named_in_its_own_message(tmp_path):
    """Inside this checkout the message points at DATA_POLICY.md, not at a stranger's repo."""
    with pytest.raises(InsideRepositoryError, match="is inside the repository"):
        refuse_inside_repository(REPO_ROOT / "results" / "no", "A prediction set")
    assert git_work_tree_of(Path(__file__)) is not None
