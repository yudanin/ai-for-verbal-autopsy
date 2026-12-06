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

from va.folds import META_KEYS, PUBLIC_LABEL_SPACES, FoldConfig

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check-no-data.sh"
PUBLIC = "phmrc_adult_gs34"
# A meta file in write_folds form, for a scheme with two outer folds, as FOLD_CSV has.
META = (
    "version: 2\nhash: abc\nconfig:\n  n_outer: 2\n  n_inner: 5\n  holdout_fraction: 0.2\n"
    "  seed: 0\n  public_strata: false\n  label_space: {label}\n"
)
FOLD_CSV = "record_id,group,stratum_code,holdout,outer,inner_o0,inner_o1\nr1,r1,0,0,0,,0\n"
FOLD_ROW = b"r1,r1,0,0,0,,0\n"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash"
)


def _env(**extra: str) -> dict[str, str]:
    # A hook or CI step can export GIT_DIR or GIT_INDEX_FILE, which would point git at the
    # real repository instead of the throwaway one. Drop them, and ignore the user's config.
    # VA_GUARD_PYTHON is dropped too: a test that wants the guard to read fold files sets it.
    env = {
        k: v for k, v in os.environ.items() if not k.startswith("GIT_") and k != "VA_GUARD_PYTHON"
    }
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
        errors="replace",  # the guard prints paths, which need not be valid UTF-8
    )
    return result.returncode, result.stdout + result.stderr


def _stage(repo, path, content):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content.encode() if isinstance(content, str) else content)
    _git(repo, "add", "--", path)


def _both_modes(repo):
    return _guard(repo, "--staged")[0], _guard(repo, "--tracked")[0]


def _script_words(name):
    match = re.search(rf'^{name}="([^"]*)"', SCRIPT.read_text(), re.MULTILINE)
    assert match, f"{name} not found in the guard script"
    return match.group(1).split()


BUILD_FILES = (
    "va-csv-explainer/package.json",
    "va-csv-explainer/package-lock.json",
    "va-csv-explainer/tsconfig.json",
)


@pytest.mark.parametrize("path", BUILD_FILES)
def test_the_web_ui_build_files_pass_at_their_exact_paths_and_the_policy_names_them(repo, path):
    _stage(repo, path, "{}\n")
    assert _both_modes(repo) == (0, 0)
    assert f"`{path}`" in (ROOT / "DATA_POLICY.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "path",
    [
        "va-csv-explainer/data.json",
        "va-csv-explainer/lib/package.json",
        "va-csv-explainer/package.jsonl",
        "va-csv-explainer/Package.json",
        "va-csv-explainer/xpackage.json",
        "va-csv-explainer/samples/example.csv",
        "package.json",
        "tsconfig.json",
        "web/va-csv-explainer/package.json",
        "va-csv-explainer/package.json va-csv-explainer/package-lock.json",
    ],
)
def test_no_other_data_shaped_file_passes_because_of_the_build_files(repo, path):
    _stage(repo, path, "{}\n")
    assert _both_modes(repo) == (1, 1)


@pytest.mark.parametrize("size, code", [(256 * 1024 - 1, 0), (256 * 1024, 1)])
def test_a_build_file_passes_only_below_256_kb(repo, size, code):
    _stage(repo, "va-csv-explainer/package-lock.json", b"x" * size)
    assert _both_modes(repo) == (code, code)


def test_the_allow_list_is_the_same_in_the_script_and_in_python():
    assert set(_script_words("PUBLIC_LABEL_SPACES")) == set(PUBLIC_LABEL_SPACES)


def test_the_meta_keys_are_the_same_in_the_script_and_in_python():
    """The guard's idea of a meta file must be what write_folds writes and read_folds reads."""
    assert set(_script_words("META_KEYS")) == set(META_KEYS)
    assert _script_words("CONFIG_KEYS") == list(FoldConfig().as_dict())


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
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
    assert _both_modes(repo) == (0, 0)


def test_a_full_size_public_fold_file_passes_but_not_above_1_mb(repo):
    """A PHMRC adult fold file is about 200-350 KB, depending on the record ids, so it can be
    above the 256 KB fixture limit. Fold files get 1 MB, because for them the allow-list is the
    control, not size."""
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV.encode() + FOLD_ROW * (360 * 1024 // 15))
    assert _both_modes(repo) == (0, 0)

    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV.encode() + FOLD_ROW * (1024 * 1024 // 15))
    code, out = _guard(repo)
    assert code == 1 and "Fold files must stay below" in out


@pytest.mark.parametrize("label", ["null", "private_study35"])
def test_a_fold_file_for_any_other_label_space_is_blocked(repo, label):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=label))
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
    code, out = _guard(repo)
    assert code == 1 and "public label space" in out
    assert _guard(repo, "--tracked")[0] == 1


def test_a_fold_file_without_a_meta_file_is_blocked(repo):
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
    assert _both_modes(repo) == (1, 1)


def test_the_staged_meta_decides_not_the_working_copy(repo):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label="private_study35"))
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
    (repo / "data/folds/folds_v1.meta.yaml").write_text(META.format(label=PUBLIC))
    assert _guard(repo)[0] == 1


def test_a_committed_public_meta_covers_a_newly_staged_fold_file(repo):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _git(repo, "commit", "-qm", "meta")
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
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


def test_a_fold_file_at_exactly_the_limit_is_blocked(repo):
    """The limits say "below", so a file exactly at the limit does not pass."""
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    body = FOLD_CSV.encode()
    _stage(repo, "data/folds/folds_v1.csv", body + b"x" * (1024 * 1024 - len(body)))
    code, out = _guard(repo)
    assert code == 1 and "(1048576 bytes)" in out


def test_a_fixture_at_exactly_the_limit_is_blocked(repo):
    _stage(repo, "data/fixtures/edge.csv", b"x" * (256 * 1024))
    code, out = _guard(repo)
    assert code == 1 and "(262144 bytes)" in out


@pytest.mark.parametrize("size, code", [(64 * 1024 - 1, 0), (64 * 1024, 1)])
def test_a_meta_file_passes_only_below_64_kb(repo, size, code):
    base = META.format(label=PUBLIC) + "stratum_names:\n- "
    _stage(repo, "data/folds/folds_v1.meta.yaml", base + "A" * (size - len(base) - 1) + "\n")
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
    assert _both_modes(repo) == (code, code)


@pytest.mark.parametrize(
    "name",
    [
        "data/folds/extract.csv",
        "data/folds/notes.txt",
        "data/folds/folds_v1.meta.yml",
        "data/folds/sub/folds_v1.csv",
    ],
)
def test_only_fold_files_by_name_may_live_under_data_folds(repo, name):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _stage(repo, name, FOLD_CSV)
    code, out = _guard(repo)
    assert code == 1 and "Only folds_vN.csv" in out


def test_a_fold_csv_with_other_columns_is_blocked(repo):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _stage(
        repo,
        "data/folds/folds_v1.csv",
        "record_id,group,stratum_code,holdout,outer,inner_o0,age,cause,narrative\n"
        "r1,r1,0,0,0,,40,TB,cough for months\n",
    )
    code, out = _guard(repo)
    assert code == 1 and "exactly the columns" in out


def test_only_the_config_block_label_space_counts(repo):
    meta = f"label_space: {PUBLIC}\n" + META.format(label="private_study35")
    _stage(repo, "data/folds/folds_v1.meta.yaml", meta)
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
    assert _guard(repo)[0] == 1


def test_staging_the_removal_of_a_meta_file_rechecks_its_fold_file(repo):
    """The hook and CI must agree: removing the meta leaves the CSV without one."""
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
    _git(repo, "commit", "-qm", "folds")
    _git(repo, "rm", "-q", "--cached", "data/folds/folds_v1.meta.yaml")
    code, out = _guard(repo)
    assert code == 1 and "folds_v1.csv" in out
    assert _guard(repo, "--tracked")[0] == 1


def test_a_data_file_renamed_out_of_an_allowed_directory_is_blocked(repo):
    _stage(repo, "data/fixtures/small.csv", "a\n1\n")
    _git(repo, "commit", "-qm", "fixture")
    _git(repo, "mv", "data/fixtures/small.csv", "extract.csv")
    code, out = _guard(repo)
    assert code == 1 and "extract.csv" in out


def test_a_path_that_is_not_valid_utf8_is_blocked_under_a_utf8_locale(repo):
    """The guard matches path bytes (LC_ALL=C); under a UTF-8 locale an invalid byte would
    otherwise stop the extension regex from matching."""
    name = os.fsdecode(b"bad\xff.csv")
    try:
        (repo / name).write_bytes(b"a\n1\n")
    except (OSError, UnicodeError):
        pytest.skip("this filesystem does not allow file names that are not UTF-8")
    _git(repo, "add", "--", name)
    code, out = _guard(repo, LC_ALL="C.UTF-8", LANG="C.UTF-8")
    assert code == 1 and "BLOCKED" in out


def test_the_hook_checks_staged_files_and_ci_checks_tracked_files():
    """One script, two modes: the hook must check what is staged, CI what is tracked."""
    hook = (ROOT / ".githooks" / "pre-commit").read_text()
    assert re.search(r'check-no-data\.sh"?\s+--staged\s*$', hook, re.MULTILINE)
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert re.search(r"^\s+run: bash scripts/check-no-data\.sh --tracked\s*$", ci, re.MULTILINE)


@pytest.mark.parametrize("read_check", [False, True], ids=["line checks", "with read check"])
@pytest.mark.parametrize("crlf_meta", [False, True], ids=["LF meta", "CRLF meta"])
@pytest.mark.parametrize("public_strata", [True, False], ids=["names written", "names withheld"])
def test_real_write_folds_output_passes_in_both_modes(repo, public_strata, crlf_meta, read_check):
    """The guard's idea of a fold file must match what write_folds writes, with the stratum
    names written or withheld, or the one fold file the policy allows could never be committed.
    csv.writer ends every CSV line with CRLF; the meta file has CRLF line ends when write_folds
    runs on Windows. Thin strata and a mixed group give the quoted keys and the wrapped quoted
    ids that real meta files contain. With a project Python, the hook's read check must pass it
    too."""
    import sys

    from va.folds import build_folds, write_folds

    causes = ["AIDS", "Malaria", "TB", "Stroke", "Pneumonia"]
    ids = [f"Adult{i}" for i in range(1, 301)]
    strata = [causes[i % len(causes)] for i in range(len(ids))]
    strata[-2:] = ["Epilepsy", "Epilepsy"]  # a thin stratum: thin_strata gets quoted keys
    groups = list(ids)
    # A mixed group whose id YAML must quote, with spaces past column 80, so yaml.safe_dump
    # wraps it onto more than one line.
    groups[0] = groups[1] = "partner: 12 # household of " + " ".join(["member"] * 15)
    config = FoldConfig(public_strata=public_strata, label_space=PUBLIC)
    assignment = build_folds(ids, strata, groups=groups, config=config)
    _, meta_path = write_folds(assignment, repo / "data" / "folds" / "folds_v1.csv")
    assert assignment.thin_strata() and assignment.mixed_groups
    assert "'" in meta_path.read_text()
    mixed = meta_path.read_text().split("mixed_groups:")[1].split("stratum_names")[0]
    assert "\n  " in mixed  # the quoted id spans more than one line
    if crlf_meta:
        meta_path.write_bytes(meta_path.read_bytes().replace(b"\n", b"\r\n"))
    _git(repo, "add", "--", "data/folds/folds_v1.csv", "data/folds/folds_v1.meta.yaml")
    python = {"VA_GUARD_PYTHON": sys.executable, "PYTHONPATH": str(ROOT / "src")}
    env = python if read_check else {}
    code, out = _guard(repo, **env)
    assert code == 0 and ("line by line only" in out) is not read_check
    assert _guard(repo, "--tracked", **env)[0] == 0


@pytest.mark.parametrize(
    "meta",
    [
        META.format(label=PUBLIC) + "notes:\n  - partner-1: Tuberculosis, 34 y, cough\n",
        # A second config block that names no label space: only the repeat can refuse it.
        META.format(label=PUBLIC) + "config:\n  n_outer: 3\n",
        # PyYAML keeps the last of two config entries; this one declares no label space.
        META.format(label=PUBLIC) + "config: {label_space: null}\n",
        "version: 2\nconfig: {n_outer: 2, n_inner: 5, holdout_fraction: 0.2, seed: 0, "
        f"public_strata: false, label_space: {PUBLIC}}}\n",
        META.format(label=PUBLIC) + "hash: def\n",
        META.format(label=PUBLIC) + "  seed: 1\n",
        # PyYAML reads a block string: config is text, and names no label space.
        META.format(label=PUBLIC).replace("config:\n", "config: |\n"),
        # The same data in another spelling: the guard accepts only write_folds' form.
        META.format(label=PUBLIC).replace("\n  ", "\n    "),
        META.format(label=PUBLIC) + "  notes: partner-1\n",
        META.format(label=PUBLIC).replace("  seed: 0\n", ""),
        META.format(label=PUBLIC + " # public"),
        META.format(label=PUBLIC) + "-notes: partner-1\n",
        "---\n" + META.format(label=PUBLIC),
        "version: 2\nhash: abc\n",
        META.format(label=PUBLIC).replace("version: 2\nhash: abc\n", ""),
        META.format(label=PUBLIC).replace("hash: abc\n", ""),
        META.format(label=PUBLIC).replace("version: 2\n", ""),
        META.format(label=PUBLIC).replace("  seed: 0\n", "  seed: 0 # partner extract, 2026\n"),
        "version: 2\nconfig:\n  n_outer: 5\n    label_space: phmrc_adult_gs34\n",
        "version: 2\nconfig:\n  n_outer: 5\nthin_strata:\n  label_space: phmrc_adult_gs34\n",
    ],
    ids=[
        "unknown key",
        "two config blocks",
        "a second config in flow style",
        "config in flow style",
        "a repeated top-level key",
        "a repeated config key",
        "config as a block string",
        "config indented by four spaces",
        "a config key write_folds never writes",
        "a config key missing",
        "a comment after the label space",
        "a top-level key starting with a dash",
        "a document marker",
        "no config block",
        "only a config block",
        "no hash",
        "no version",
        "a comment on the seed line",
        "nested label_space",
        "label_space outside config",
    ],
)
def test_a_meta_file_not_in_write_folds_form_is_blocked(repo, meta):
    _stage(repo, "data/folds/folds_v1.meta.yaml", meta)
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
    assert _both_modes(repo) == (1, 1)


def test_a_meta_file_without_its_fold_file_is_blocked(repo):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    code, out = _guard(repo)
    assert code == 1 and "no data/folds/folds_v1.csv beside it" in out


def test_an_oversized_meta_file_is_blocked(repo):
    names = "stratum_names:\n" + "- AIDS\n" * 10_000
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC) + names)
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV)
    code, out = _guard(repo)
    assert code == 1 and "stays below 65536" in out


@pytest.mark.parametrize(
    "header",
    [
        "record_id,group,stratum_code,holdout,outer,inner_o7,inner_o8",
        "record_id,group,stratum_code,holdout,outer,inner_o1,inner_o0",
        "record_id,group,stratum_code,holdout,outer,inner_o0",
        # Three inner columns, but the meta file says two outer folds.
        "record_id,group,stratum_code,holdout,outer,inner_o0,inner_o1,inner_o2",
    ],
)
def test_a_fold_csv_whose_inner_columns_are_not_in_order_is_blocked(repo, header):
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _stage(repo, "data/folds/folds_v1.csv", header + "\nr1,r1,0,0,0,,\n")
    code, out = _guard(repo)
    assert code == 1 and "exactly the columns" in out


@pytest.mark.parametrize(
    "row",
    [
        "r2,r2,0,0,0,,0,cough for three months\n",
        "r2,r2,0,0,0,\n",
        '"r,2",r2,0,0,0,,0\n',
        # Seven comma-separated fields on each line, so only the quote gives it away: a CSV
        # reader sees one cell holding a line break and a line of text.
        'r2,r2,0,0,0,,"0\ncough,for,three,months,in,the,chest"\n',
    ],
    ids=["an extra unnamed cell", "a missing cell", "a quoted cell", "a quoted line of text"],
)
def test_a_fold_csv_row_not_in_write_folds_form_is_blocked(repo, row):
    """The header alone does not stop a column from travelling: a row can carry more cells."""
    _stage(repo, "data/folds/folds_v1.meta.yaml", META.format(label=PUBLIC))
    _stage(repo, "data/folds/folds_v1.csv", FOLD_CSV + row)
    code, out = _guard(repo)
    assert code == 1 and "one cell per column" in out
    assert _guard(repo, "--tracked")[0] == 1


def test_a_fold_file_name_needs_a_version_number(repo):
    _stage(repo, "data/folds/folds_v.meta.yaml", META.format(label=PUBLIC))
    _stage(repo, "data/folds/folds_v.csv", FOLD_CSV)
    code, out = _guard(repo)
    assert code == 1 and "Only folds_vN.csv" in out


def test_a_fold_file_with_one_outer_fold_is_blocked(repo):
    """FoldConfig refuses n_outer below 2, so no write_folds output has it."""
    meta = META.format(label=PUBLIC).replace("n_outer: 2", "n_outer: 1")
    _stage(repo, "data/folds/folds_v1.meta.yaml", meta)
    header = "record_id,group,stratum_code,holdout,outer,inner_o0"
    _stage(repo, "data/folds/folds_v1.csv", header + "\nr1,r1,0,0,0,\n")
    code, out = _guard(repo)
    assert code == 1 and "no usable n_outer" in out


def test_staged_fold_files_are_also_read_as_pyyaml_reads_them(repo):
    """DATA_POLICY.md: the line checks cannot follow a quoted meta value that spans lines, so the
    hook also reads staged fold files with read_folds when a Python that can import va is found."""
    import sys

    _stage_hidden_config(repo)

    code, out = _guard(repo)
    assert code == 0 and "line by line only" in out

    python = {"VA_GUARD_PYTHON": sys.executable, "PYTHONPATH": str(ROOT / "src")}
    code, out = _guard(repo, **python)
    assert code == 1 and "read_folds refuses it" in out
    assert _guard(repo, "--tracked", **python)[0] == 0  # CI's test job reads tracked fold files


def _stage_hidden_config(root):
    """Stage real write_folds output whose meta file hides the config block inside a quoted value
    that spans lines: the line checks see a public config block, and PyYAML sees no config."""
    from va.folds import build_folds, write_folds

    causes = ["AIDS", "Malaria", "TB", "Stroke", "Pneumonia"]
    ids = [f"Adult{i}" for i in range(1, 301)]
    strata = [causes[i % len(causes)] for i in range(len(ids))]
    config = FoldConfig(public_strata=True, label_space=PUBLIC)
    _, meta_path = write_folds(
        build_folds(ids, strata, config=config), root / "data" / "folds" / "folds_v1.csv"
    )
    lines = meta_path.read_text().splitlines()
    start = lines.index("config:")
    hidden = (
        lines[:start]
        + ["stratum_names_note: 'swallowed"]
        + lines[start : start + 7]
        + ["thin_strata: end'"]
        + [line for line in lines[start + 7 :] if not line.startswith("thin_strata")]
    )
    meta_path.write_text("\n".join(hidden) + "\n")
    _git(root, "add", "--", "data/folds/folds_v1.csv", "data/folds/folds_v1.meta.yaml")


def _python_wrapper(path, *, fail_reads=False, output="", extra_path=None):
    """A stand-in project Python. With ``fail_reads`` it passes the guard's import probe but,
    when asked to read a fold file, prints ``output`` and exits 1. ``extra_path`` goes after any
    PYTHONPATH the caller sets, the way an installed package would."""
    import sys

    path.parent.mkdir(parents=True, exist_ok=True)
    path_env = f'PYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}{extra_path}" ' if extra_path else ""
    run = f'{path_env}exec "{sys.executable}" "$@"'
    if fail_reads:
        body = (
            f"if [ \"$2\" = \"import va.folds\" ]; then {run}; fi\nprintf '%s' '{output}'\nexit 1"
        )
    else:
        body = run
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize("venv_in", ["main checkout", "worktree", "both"])
def test_the_guard_finds_a_project_python_from_a_worktree(repo, tmp_path_factory, venv_in):
    """The guard looks for the worktree's own .venv first, then the main checkout's
    (DATA_POLICY.md). With both present, a failing main-checkout Python must not be used."""
    _git(repo, "add", "--", "scripts/check-no-data.sh")
    _git(repo, "commit", "-qm", "guard")
    worktree = tmp_path_factory.mktemp("worktree") / "checkout"
    _git(repo, "worktree", "add", "-q", "--detach", str(worktree))
    _stage_hidden_config(worktree)
    if venv_in in ("worktree", "both"):
        _python_wrapper(worktree / ".venv" / "bin" / "python")
    if venv_in in ("main checkout", "both"):
        _python_wrapper(repo / ".venv" / "bin" / "python", fail_reads=venv_in == "both")
    code, out = _guard(worktree, PYTHONPATH=str(ROOT / "src"))
    assert code == 1 and "read_folds refuses it" in out


def test_va_guard_python_comes_before_the_repositorys_venv(repo, tmp_path_factory):
    _stage_hidden_config(repo)
    _python_wrapper(repo / ".venv" / "bin" / "python", fail_reads=True)
    python = _python_wrapper(tmp_path_factory.mktemp("python") / "python")
    code, out = _guard(repo, VA_GUARD_PYTHON=str(python), PYTHONPATH=str(ROOT / "src"))
    assert code == 1 and "read_folds refuses it" in out
    assert "cannot import va" not in out  # the note is only for a VA_GUARD_PYTHON not used


@pytest.mark.parametrize(
    "stub_init, stub_folds",
    [("", ""), ("raise ImportError('an installed va that cannot load')\n", None)],
    ids=["installed va without the read function", "installed va that cannot be imported"],
)
def test_the_read_check_imports_the_checkouts_own_src(
    repo, tmp_path_factory, stub_init, stub_folds
):
    """A worktree borrows the main checkout's .venv, whose installed va can be another branch's
    code. The import probe and the read must both use the checkout's own src/ first
    (DATA_POLICY.md)."""
    stub = tmp_path_factory.mktemp("stub")
    (stub / "va").mkdir()
    (stub / "va" / "__init__.py").write_text(stub_init)
    if stub_folds is not None:
        (stub / "va" / "folds.py").write_text(stub_folds)
    (repo / "src").symlink_to(ROOT / "src", target_is_directory=True)
    _stage_hidden_config(repo)
    python = _python_wrapper(tmp_path_factory.mktemp("python") / "python", extra_path=stub)
    code, out = _guard(repo, VA_GUARD_PYTHON=str(python), PYTHONPATH="")
    assert code == 1 and "read_folds refuses it" in out


@pytest.mark.parametrize(
    "output", ["", "   ", "\t"], ids=["no output", "blank output", "tab output"]
)
def test_the_read_check_fails_closed_when_its_python_fails_silently(repo, tmp_path_factory, output):
    """The guard fails closed: a reader that dies without a message must block the file, and say
    why."""
    from va.folds import build_folds, write_folds

    ids = [f"Adult{i}" for i in range(1, 301)]
    strata = [["AIDS", "Malaria", "TB"][i % 3] for i in range(len(ids))]
    config = FoldConfig(public_strata=True, label_space=PUBLIC)
    write_folds(build_folds(ids, strata, config=config), repo / "data" / "folds" / "folds_v1.csv")
    _git(repo, "add", "--", "data/folds/folds_v1.csv", "data/folds/folds_v1.meta.yaml")
    wrapper = tmp_path_factory.mktemp("python") / "python"
    python = _python_wrapper(wrapper, fail_reads=True, output=output)
    code, out = _guard(repo, VA_GUARD_PYTHON=str(python), PYTHONPATH=str(ROOT / "src"))
    assert code == 1 and "failed without a message" in out


def test_an_unusable_va_guard_python_is_named(repo):
    """An unusable VA_GUARD_PYTHON is skipped, and the guard says so (DATA_POLICY.md)."""
    _stage_hidden_config(repo)
    code, out = _guard(repo, VA_GUARD_PYTHON="/no/such/python", PYTHONPATH=str(ROOT / "src"))
    assert "VA_GUARD_PYTHON (/no/such/python) cannot import va" in out
    assert code == 0 and "line by line only" in out


def test_va_guard_python_may_name_a_command_on_path(repo, tmp_path_factory):
    """VA_GUARD_PYTHON=python3 is a usual way to name a Python, so the guard resolves a bare name
    on PATH (DATA_POLICY.md)."""
    _stage_hidden_config(repo)
    bin_dir = tmp_path_factory.mktemp("bin")
    _python_wrapper(bin_dir / "guard-python")
    code, out = _guard(
        repo,
        VA_GUARD_PYTHON="guard-python",
        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        PYTHONPATH=str(ROOT / "src"),
    )
    assert code == 1 and "read_folds refuses it" in out
    assert "cannot import va" not in out


def test_an_unusable_va_guard_python_is_named_when_the_venv_reads(repo):
    """The note is not only for the case where no Python is found: the .venv still reads."""
    _stage_hidden_config(repo)
    _python_wrapper(repo / ".venv" / "bin" / "python")
    code, out = _guard(repo, VA_GUARD_PYTHON="/no/such/python", PYTHONPATH=str(ROOT / "src"))
    assert "VA_GUARD_PYTHON (/no/such/python) cannot import va" in out
    assert code == 1 and "read_folds refuses it" in out


def test_fitted_model_archive_is_blocked(repo):
    _stage(repo, "model.skops", b"synthetic model stand-in")
    assert _both_modes(repo) == (1, 1)
