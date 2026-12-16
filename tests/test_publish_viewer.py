"""scripts/publish_viewer.sh against a local bare repository standing in for GitHub.

The --batched mode's last step makes the commit through GitHub's API; for a remote that is not
on GitHub it pushes the commit with git instead, which is the path these tests take.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "publish_viewer.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash"
)


def git(*args, cwd, env=None):
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def setup(tmp_path):
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    origin = tmp_path / "origin.git"
    git("init", "-q", "--bare", str(origin), cwd=tmp_path, env=env)
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, repo / "scripts" / "publish_viewer.sh")
    git("init", "-q", cwd=repo, env=env)
    git("remote", "add", "origin", str(origin), cwd=repo, env=env)
    site = tmp_path / "site"
    (site / "records").mkdir(parents=True)
    (site / "index.html").write_text("<html></html>\n")
    (site / ".nojekyll").write_text("")
    (site / "data.enc").write_bytes(os.urandom(30_000))
    for name in "abcde":
        (site / "records" / f"{name}.enc").write_bytes(os.urandom(40_000))
    return repo, origin, site, env


def site_tree(site, env, tmp_path):
    index = tmp_path / "check.idx"
    e = {**env, "GIT_INDEX_FILE": str(index)}
    scratch = tmp_path / "scratch.git"
    if not scratch.exists():
        git("init", "-q", "--bare", str(scratch), cwd=tmp_path, env=env)
    git(f"--git-dir={scratch}", f"--work-tree={site}", "add", "-A", "-f", ".", cwd=site, env=e)
    return git(f"--git-dir={scratch}", "write-tree", cwd=site, env=e)


def run(repo, site, env, *mode, **extra):
    return subprocess.run(
        ["bash", "scripts/publish_viewer.sh", str(site), *mode],
        cwd=repo,
        env={**env, **extra},
        capture_output=True,
        text=True,
    )


def test_batched_publishes_the_site_tree_in_several_pushes_and_removes_the_upload_branch(
    setup, tmp_path
):
    repo, origin, site, env = setup
    done = run(repo, site, env, "--batched", PUBLISH_BATCH_KB="50", PUBLISH_TRIES="1")
    assert done.returncode == 0, done.stderr
    assert "part 4:" in done.stdout  # 8 files of 0-40 KB at 50 KB a push
    live = git("rev-parse", "gh-pages^{tree}", cwd=origin, env=env)
    assert live == site_tree(site, env, tmp_path)
    assert git("rev-list", "--count", "gh-pages", cwd=origin, env=env) == "1"  # no parent
    assert git("branch", "--list", "gh-pages-upload", cwd=origin, env=env) == ""
    assert git("rev-parse", "gh-pages", cwd=repo, env=env) == git(
        "rev-parse", "gh-pages", cwd=origin, env=env
    )


def test_batched_carries_on_from_an_upload_branch_left_by_a_stopped_run(setup, tmp_path):
    repo, origin, site, env = setup
    # A stopped run: the upload branch holds part of the site already.
    index = tmp_path / "part.idx"
    e = {**env, "GIT_INDEX_FILE": str(index)}
    gd = git("rev-parse", "--absolute-git-dir", cwd=repo, env=env)
    git(f"--git-dir={gd}", f"--work-tree={site}", "add", "-f", "records/a.enc", cwd=site, env=e)
    part = git(f"--git-dir={gd}", "write-tree", cwd=site, env=e)
    commit = git(f"--git-dir={gd}", "commit-tree", part, "-m", "Upload part 1", cwd=site, env=e)
    git("push", "-q", "origin", f"{commit}:refs/heads/gh-pages-upload", cwd=repo, env=env)
    done = run(repo, site, env, "--batched", PUBLISH_TRIES="1")
    assert done.returncode == 0, done.stderr
    assert f"carrying on from gh-pages-upload at {commit[:7]}" in done.stdout
    assert git("rev-parse", "gh-pages^{tree}", cwd=origin, env=env) == site_tree(
        site, env, tmp_path
    )
    assert git("branch", "--list", "gh-pages-upload", cwd=origin, env=env) == ""


def test_the_plain_push_and_the_dry_run_still_work_and_an_unknown_mode_is_refused(setup, tmp_path):
    repo, origin, site, env = setup
    dry = run(repo, site, env, "--dry-run")
    assert dry.returncode == 0 and "nothing pushed" in dry.stdout
    assert git("branch", "--list", "gh-pages", cwd=origin, env=env) == ""
    done = run(repo, site, env)
    assert done.returncode == 0, done.stderr
    assert git("rev-parse", "gh-pages^{tree}", cwd=origin, env=env) == site_tree(
        site, env, tmp_path
    )
    assert run(repo, site, env, "--batch").returncode == 2


def test_an_open_site_with_data_json_publishes_and_a_site_with_both_summaries_is_refused(
    setup, tmp_path
):
    """Decision viewer-open-summaries: an open build has data.json instead of data.enc."""
    repo, origin, site, env = setup
    (site / "data.enc").rename(site / "data.json")
    done = run(repo, site, env)
    assert done.returncode == 0, done.stderr
    assert git("rev-parse", "gh-pages^{tree}", cwd=origin, env=env) == site_tree(
        site, env, tmp_path
    )
    (site / "data.enc").write_bytes(b"x")
    both = run(repo, site, env)
    assert both.returncode == 1 and "both data.enc and data.json" in both.stderr
    (site / "data.enc").unlink()
    (site / "data.json").unlink()
    neither = run(repo, site, env)
    assert neither.returncode == 1 and "neither data.enc nor data.json" in neither.stderr
