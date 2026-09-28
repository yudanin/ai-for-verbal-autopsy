"""The openVA engine adapter (src/va/engines/openva.py).

CI has no Docker and no R, so these tests replace ``docker`` with :class:`FakeDocker`, which does
what the container would: read ``config.json``, write the three output files. The last test runs
the real image, only when ``VA_DOCKER_TESTS=1`` and the image is built from the current scripts.
"""

from __future__ import annotations

import csv
import functools
import json
import os
import subprocess
from pathlib import Path

import pytest

from va.cli import main
from va.engines import openva
from va.engines.openva import (
    SCRIPT_LABEL,
    EngineConfig,
    EngineError,
    EngineNotConverged,
    InSilicoVASettings,
    InterVA5Settings,
    docker_run_command,
    load_engine_output,
    run_engine,
)
from va.paths import REPO_ROOT

CAUSES = ("HIV/AIDS related death", "Malaria", "Stroke")
IDS = ("R1", "R2", "R3", "R4")


class FakeDocker:
    """Stands in for ``docker image inspect`` and ``docker run`` of the engine image."""

    def __init__(
        self,
        *,
        label: str | None = None,
        image_missing: bool = False,
        converged: bool = True,
        drop: tuple[str, ...] = (),
        extra_id: str | None = None,
        exit_code: int = 0,
        claim_dropped: tuple[str, ...] | None = None,
    ) -> None:
        self.label = openva.scripts_sha256() if label is None else label
        self.image_missing = image_missing
        self.converged = converged
        self.drop = drop
        self.extra_id = extra_id
        self.exit_code = exit_code
        self.claim_dropped = claim_dropped
        self.calls: list[list[str]] = []

    def __call__(self, command, **kwargs) -> subprocess.CompletedProcess:
        command = list(command)
        self.calls.append(command)
        if command[:3] == ["docker", "image", "inspect"]:
            if self.image_missing:
                return subprocess.CompletedProcess(command, 1, "", "No such image")
            info = {
                "Id": "sha256:fake",
                "Os": "linux",
                "Architecture": "arm64",
                "Config": {"Labels": {SCRIPT_LABEL: self.label}},
            }
            return subprocess.CompletedProcess(command, 0, json.dumps(info), "")
        assert command[:2] == ["docker", "run"], command
        mount = next(part for part in command if part.startswith("type=bind,"))
        work = Path(mount.split("source=", 1)[1].rsplit(",target=", 1)[0])
        config = json.loads((work / "config.json").read_text(encoding="utf-8"))
        if self.exit_code:
            return subprocess.CompletedProcess(
                command, self.exit_code, "", "ERROR: the engine failed"
            )

        host = lambda p: work / p.removeprefix(f"{openva.CONTAINER_WORK}/")  # noqa: E731
        with host(config["input"]).open(encoding="utf-8", newline="") as fh:
            ids = [row[0] for row in list(csv.reader(fh))[1:]]
        out = host(config["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        kept = [r for r in ids if r not in self.drop] + ([self.extra_id] if self.extra_id else [])
        with (out / "probabilities.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(("ID", *CAUSES))
            for i, record_id in enumerate(kept):
                writer.writerow((record_id, "0.5", "0.25", "0.25") if i else (record_id, 0, 0, 0))
        dropped = self.claim_dropped if self.claim_dropped is not None else self.drop
        with (out / "dropped_ids.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(("ID",))
            writer.writerows((r,) for r in dropped)
        session = {
            "model": config["model"],
            "settings": config.get("interva5") or config.get("insilicova"),
            "versions": {"R": "4.5.1", "openVA": "1.2.0", "java": "21"},
            "counts": {"input_records": len(ids), "output_records": len(kept)},
            "convergence": None,
            "seconds": 1.5,
        }
        if config["model"] == openva.INSILICOVA:
            session["convergence"] = {
                "test": "heidel",
                "conv_csmf": 0.02,
                "causes_tested": 3,
                "causes_failed": [] if self.converged else ["Malaria"],
                "converged": self.converged,
            }
        (out / "r_session.json").write_text(json.dumps(session), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "done", "")


def test_the_not_converged_message_names_the_test_each_cause_failed(tmp_path):
    convergence = {
        "causes_tested": 3,
        "conv_csmf": 0.02,
        "causes_failed": ["Malaria", "Stroke", "TB", "Falls"],
        "causes": [
            {
                "cause": "Malaria",
                "stationary": False,
                "pvalue": 0.012,
                "pvalue_adjusted": 0.036,
                "halfwidth_passed": True,
            },
            {
                "cause": "Stroke",
                "stationary": True,
                "pvalue": 0.4,
                "halfwidth_passed": False,
                "mean": 0.02,
                "halfwidth": 0.005,
            },
            {"cause": "Falls", "stationary": True, "halfwidth_passed": False},
        ],
    }
    message = openva._not_converged_message({"r_session": {"convergence": convergence}}, tmp_path)
    assert "4 of 3 causes" in message  # the counts are the record's, not recomputed
    assert "Malaria: not stationary, p=0.012 (Holm-adjusted 0.036)" in message
    assert "Stroke: half-width too wide, 25% of the mean" in message
    assert "Falls: no half-width result" in message
    assert "TB" in message  # no row for it: the name alone, as older runs record

    older = {"causes_tested": 2, "conv_csmf": 0.02, "causes_failed": ["Malaria"]}
    assert "(Malaria)" in openva._not_converged_message(
        {"r_session": {"convergence": older}}, tmp_path
    )


@pytest.fixture
def indicators(tmp_path) -> Path:
    path = tmp_path / "who2016_indicators.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(("ID", "i004a", "i019b", "i459o"))
        for record_id in IDS:
            writer.writerow((record_id, "y", ".", "n"))
    return path


def _run(indicators, tmp_path, config=None, fake=None, **kwargs):
    fake = fake or FakeDocker()
    output = run_engine(
        indicators,
        config or EngineConfig.for_interva5(),
        tmp_path / "run",
        runner=fake,
        platform_name="darwin",
        **kwargs,
    )
    return output, fake


# -- settings ---------------------------------------------------------------------------


def test_insilicova_defaults_are_the_ones_codeva_sets():
    assert (InSilicoVASettings().burnin, InSilicoVASettings().thin) == (5000, 20)
    short = InSilicoVASettings(nsim=4000)
    assert (short.burnin, short.thin) == (2000, 10)
    assert InterVA5Settings() == InterVA5Settings(hiv="h", malaria="h")


@pytest.mark.parametrize(
    "make",
    [
        lambda: InterVA5Settings(hiv="x"),
        lambda: InSilicoVASettings(nsim=0),
        lambda: InSilicoVASettings(nsim=1000, burnin=1000),
        lambda: InSilicoVASettings(thin=0),
        lambda: InSilicoVASettings(nsim=100, burnin=90, thin=20),
        lambda: InSilicoVASettings(seed=True),
        lambda: InSilicoVASettings(conv_csmf=1.0),
        lambda: EngineConfig(model="InterVA5", insilicova=InSilicoVASettings()),
        lambda: EngineConfig(model="Tariff"),
    ],
)
def test_invalid_settings_are_refused(make):
    with pytest.raises(EngineError):
        make()


def test_the_config_hash_changes_with_every_setting_and_with_the_scripts():
    base = EngineConfig.for_insilicova()
    hashes = {
        base.hash("s"),
        base.hash("other scripts"),
        EngineConfig.for_insilicova(seed=2).hash("s"),
        EngineConfig.for_insilicova(nsim=20000).hash("s"),
        EngineConfig.for_insilicova(conv_csmf=0.01).hash("s"),
        EngineConfig.for_interva5().hash("s"),
        EngineConfig.for_interva5(hiv="l").hash("s"),
    }
    assert len(hashes) == 7
    assert EngineConfig.for_insilicova().hash("s") == base.hash("s")


# -- the docker command, on each platform -----------------------------------------------


def test_the_container_has_no_network_and_one_bind_mount():
    work = Path("/tmp/run")
    command = docker_run_command("img", work, ["script.R"], platform_name="darwin")
    assert command[:2] == ["docker", "run"]
    assert command[command.index("--network") + 1] == "none"
    assert f"type=bind,source={work},target=/work" in command
    assert "-v" not in command and "--volume" not in command
    assert command[-2:] == ["img", "script.R"]
    assert "--user" not in command


def test_a_windows_path_is_passed_whole_to_the_mount():
    source = r"C:\Users\nilesh\va runs\p1"
    command = docker_run_command("img", Path(source), ["script.R"], platform_name="win32")
    assert f"type=bind,source={source},target=/work" in command
    assert "--user" not in command


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="no user ids on this platform")
def test_linux_runs_the_container_as_the_calling_user():
    command = docker_run_command("img", Path("/tmp/run"), ["script.R"], platform_name="linux")
    assert command[command.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"


def test_a_path_with_a_comma_is_refused():
    with pytest.raises(EngineError, match="comma"):
        docker_run_command("img", Path("/tmp/a,b"), ["script.R"], platform_name="darwin")


# -- a run ------------------------------------------------------------------------------


def test_a_run_returns_every_record_and_records_what_ran(indicators, tmp_path):
    output, fake = _run(indicators, tmp_path)
    assert fake.calls[0][:3] == ["docker", "image", "inspect"]
    assert output.record_ids == IDS
    assert output.causes == CAUSES
    assert output.probs.shape == (4, 3)
    assert output.converged is None
    meta = output.meta
    assert meta["config"] == {
        "model": "InterVA5",
        "interva5": {"hiv": "h", "malaria": "h", "seed": 1},
    }
    assert meta["config_hash"] == EngineConfig.for_interva5().hash(openva.scripts_sha256())
    assert meta["image"]["id"] == "sha256:fake"
    assert meta["r_session"]["versions"]["openVA"] == "1.2.0"
    assert meta["output"]["zero_sum_rows"] == 1
    assert meta["input"]["records"] == 4
    work = tmp_path / "run"
    assert (
        json.loads((work / "config.json").read_text())["input"]
        == "/work/input/who2016_indicators.csv"
    )
    assert (work / "engine.log").exists()
    engine_json = (work / "engine.json").read_text(encoding="utf-8")
    assert not any(f'"{record_id}"' in engine_json for record_id in IDS)


def test_a_run_reads_back_and_detects_a_changed_output(indicators, tmp_path):
    output, _ = _run(indicators, tmp_path)
    again = load_engine_output(output.work_dir)
    assert again.record_ids == output.record_ids
    assert (again.probs == output.probs).all()
    probabilities = output.work_dir / "output" / "probabilities.csv"
    probabilities.write_text(probabilities.read_text() + "R9,1,0,0\n", encoding="utf-8")
    with pytest.raises(EngineError, match="changed after the run"):
        load_engine_output(output.work_dir)


def test_dropped_records_are_reported(indicators, tmp_path):
    output, _ = _run(indicators, tmp_path, fake=FakeDocker(drop=("R3",)))
    assert output.dropped == ("R3",)
    assert "R3" not in output.record_ids
    assert output.meta["output"]["dropped_records"] == 1


@pytest.mark.parametrize(
    "fake, message",
    [
        (FakeDocker(extra_id="R99"), "not in the input"),
        (FakeDocker(drop=("R3",), claim_dropped=()), "dropped records does not match"),
        (FakeDocker(exit_code=1), "exited with status 1"),
        (FakeDocker(label="an older build"), "rebuild it"),
        (FakeDocker(image_missing=True), "va openva build"),
    ],
)
def test_a_bad_engine_run_is_refused(indicators, tmp_path, fake, message):
    with pytest.raises(EngineError, match=message):
        _run(indicators, tmp_path, fake=fake)


# -- convergence ------------------------------------------------------------------------


def test_an_unconverged_insilicova_run_is_refused_and_cannot_be_read_back(indicators, tmp_path):
    config = EngineConfig.for_insilicova(nsim=4000)
    with pytest.raises(EngineNotConverged, match="did not converge"):
        _run(indicators, tmp_path, config=config, fake=FakeDocker(converged=False))
    work = tmp_path / "run"
    assert json.loads((work / "engine.json").read_text())["converged"] is False
    with pytest.raises(EngineNotConverged):
        load_engine_output(work)
    assert load_engine_output(work, require_convergence=False).converged is False


def test_an_unconverged_run_can_be_kept_when_asked(indicators, tmp_path):
    config = EngineConfig.for_insilicova(nsim=4000)
    output, _ = _run(
        indicators,
        tmp_path,
        config=config,
        fake=FakeDocker(converged=False),
        require_convergence=False,
    )
    assert output.converged is False


def test_a_converged_insilicova_run_passes_its_seed(indicators, tmp_path):
    config = EngineConfig.for_insilicova(nsim=4000, seed=7)
    output, _ = _run(indicators, tmp_path, config=config)
    assert output.converged is True
    written = json.loads((tmp_path / "run" / "config.json").read_text())
    assert written["insilicova"]["seed"] == 7


# -- the work folder --------------------------------------------------------------------


def test_the_work_folder_is_never_inside_the_repository(indicators):
    with pytest.raises(ValueError, match="inside the repository"):
        run_engine(
            indicators, EngineConfig.for_interva5(), REPO_ROOT / "engine-run", runner=FakeDocker()
        )


def test_an_earlier_run_is_replaced_only_when_asked(indicators, tmp_path):
    _run(indicators, tmp_path)
    with pytest.raises(EngineError, match="not empty"):
        _run(indicators, tmp_path)
    _run(indicators, tmp_path, overwrite=True)


def test_a_folder_that_is_not_an_engine_run_is_never_deleted(indicators, tmp_path):
    work = tmp_path / "run"
    work.mkdir()
    (work / "data.csv").write_text("precious", encoding="utf-8")
    with pytest.raises(EngineError, match="does not look like an engine run"):
        _run(indicators, tmp_path, overwrite=True)
    assert (work / "data.csv").read_text(encoding="utf-8") == "precious"


# -- the scripts and the image recipe ---------------------------------------------------


def test_the_r_runner_passes_the_seed_to_codeva_and_checks_convergence():
    script = (openva.ENGINE_DIR / "run_openva.R").read_text(encoding="utf-8")
    code = "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("#"))
    # Both generators take the seed: the Java sampler through codeVA(), and R's own, which
    # InSilicoVA's R code draws from before the sampler starts (docs/decisions.md,
    # insilicova-seed, addendum of 2026-09-28). Before that addendum this test asserted the
    # opposite, and the same seed gave different answers on PHMRC data.
    assert "set.seed(as.integer(settings$seed))" in code
    assert "seed = as.integer(settings$seed)" in code
    assert openva.InterVA5Settings().seed == 1
    with pytest.raises(openva.EngineError, match="seed"):
        openva.InterVA5Settings(seed="1")  # type: ignore[arg-type]
    assert "do.call(codeVA, arguments)" in code
    # The chain is never extended behind the caller's back: the script passes what the
    # configuration says, and the configuration's default is off (PHMRC mode turns it on, see
    # tests/test_openva_phmrc.py and docs/decisions.md insilicova-auto-length-on-phmrc).
    assert "auto.length = auto_length" in code
    assert "auto_length <- isTRUE(settings$auto_length)" in code
    assert openva.InSilicoVASettings().auto_length is False
    assert "auto_length" not in openva.EngineConfig.for_insilicova().as_dict()["insilicova"]
    assert "coda::heidel.diag(one)" in code and "csmf.diag" not in code
    assert "coda::spectrum0.ar(y)$spec" in code  # the half-width of a rescued cause, as coda's
    # Stationarity after Holm across the causes tested in the fit; half-width as heidel.diag
    # decides it (docs/decisions.md, insilicova-convergence, addendum of 2026-09-28).
    assert 'stats::p.adjust(pvalues, method = "holm")' in code
    assert "stationarity_alpha <- 0.05" in code
    assert "passed <- stationary & halfwidth_ok" in code
    # csmf.diag returns the per-cause table only when verbose is TRUE; with FALSE it returns
    # one number, and reading its columns fails.
    assert "halfwidth_eps <- 0.1" in code
    # The heap is set before the JVM starts and passed to insilico too; it is a resource, not a
    # setting, so it is written to config.json but never hashed.
    assert 'options(java.parameters = paste0("-Xmx", java_heap))' in code
    assert 'java_option = paste0("-Xmx", java_heap)' in code
    assert "java_heap" not in json.dumps(openva.EngineConfig.for_insilicova().as_dict())


def test_the_image_copies_every_script_the_hash_covers():
    dockerfile = (openva.ENGINE_DIR / "Dockerfile").read_text(encoding="utf-8")
    copy = next(line for line in dockerfile.splitlines() if line.startswith("COPY "))
    assert set(openva.SCRIPTS) <= set(copy.split())
    assert SCRIPT_LABEL in dockerfile


def test_engine_scripts_are_checked_out_with_lf_line_endings():
    attributes = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.R text eol=lf" in attributes
    assert "Dockerfile text eol=lf" in attributes


# -- the command ------------------------------------------------------------------------


def test_va_openva_run_prints_what_ran(indicators, tmp_path, monkeypatch, capsys):
    fake = FakeDocker()
    monkeypatch.setattr(
        openva,
        "run_engine",
        functools.partial(openva.run_engine, runner=fake, platform_name="darwin"),
    )
    code = main(
        [
            "openva",
            "run",
            "--model",
            "insilicova",
            "--indicators",
            str(indicators),
            "--out",
            str(tmp_path / "run"),
            "--nsim",
            "4000",
            "--seed",
            "3",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "InSilicoVA: 4 of 4 records returned" in out
    assert "convergence: converged" in out
    assert json.loads((tmp_path / "run" / "config.json").read_text())["insilicova"]["seed"] == 3


def test_va_openva_run_fails_on_an_unconverged_chain(indicators, tmp_path, monkeypatch, capsys):
    fake = FakeDocker(converged=False)
    monkeypatch.setattr(
        openva,
        "run_engine",
        functools.partial(openva.run_engine, runner=fake, platform_name="darwin"),
    )
    args = [
        "openva",
        "run",
        "--model",
        "insilicova",
        "--indicators",
        str(indicators),
        "--out",
        str(tmp_path / "run"),
        "--nsim",
        "4000",
    ]
    assert main(args) == 1
    assert "did not converge" in capsys.readouterr().err
    assert main([*args, "--overwrite", "--allow-unconverged"]) == 0


# -- the real image, when asked for ----------------------------------------------------


@pytest.mark.skipif(os.environ.get("VA_DOCKER_TESTS") != "1", reason="set VA_DOCKER_TESTS=1")
def test_the_real_image_passes_the_smoke_test(tmp_path):
    if not openva.docker_available():
        pytest.skip("the docker daemon is not running")
    try:
        info = openva.image_info()
    except EngineError:
        pytest.skip("the engine image is not built; run `va openva build`")
    if info["script_sha256"] != openva.scripts_sha256():
        pytest.skip("the engine image is older than the scripts; run `va openva build`")
    assert main(["openva", "smoke", "--out", str(tmp_path / "smoke")]) == 0


def test_imprecise_only_accepts_exactly_a_named_half_width_failure():
    """The allowance behind --allow-imprecise: every failed cause must be named, stationary,
    and failing the half-width test with a recorded half-width."""
    row = {"cause": "Pneumonia", "stationary": True, "halfwidth_passed": False, "halfwidth": 0.003}
    good = {"causes_failed": ["Pneumonia"], "causes": [row]}
    assert openva.imprecise_only(good, ["Pneumonia"]) == ["Pneumonia"]
    assert openva.imprecise_only(good, []) is None
    assert openva.imprecise_only(good, ["Malaria"]) is None
    assert openva.imprecise_only({"causes_failed": [], "causes": [row]}, ["Pneumonia"]) is None
    unstable = {**good, "causes": [{**row, "stationary": False}]}
    assert openva.imprecise_only(unstable, ["Pneumonia"]) is None
    no_width = {**good, "causes": [{**row, "halfwidth": None}]}
    assert openva.imprecise_only(no_width, ["Pneumonia"]) is None
    two = {"causes_failed": ["Pneumonia", "Falls"], "causes": [row, {**row, "cause": "Falls"}]}
    assert openva.imprecise_only(two, ["Pneumonia"]) is None
    assert openva.imprecise_only(two, ["Pneumonia", "Falls"]) == ["Pneumonia", "Falls"]
    # Runs recorded before the per-cause table existed are never accepted this way.
    assert openva.imprecise_only({"causes_failed": ["Pneumonia"]}, ["Pneumonia"]) is None


def test_reuse_reads_a_matching_finished_run_back_instead_of_running(indicators, tmp_path):
    """Fits are seeded, so a finished run of the same configuration on the same inputs would come
    out identical: with reuse it is read back and Docker is not called. Any change to the
    configuration or the inputs runs again."""
    first, _ = _run(indicators, tmp_path)
    fake = FakeDocker()
    again = run_engine(
        indicators, EngineConfig.for_interva5(), tmp_path / "run", runner=fake, reuse=True
    )
    assert fake.calls == []
    assert again.record_ids == first.record_ids and (again.probs == first.probs).all()

    other = FakeDocker()
    run_engine(
        indicators,
        EngineConfig.for_interva5(malaria="l"),
        tmp_path / "run",
        runner=other,
        reuse=True,
        overwrite=True,
    )
    assert any(call[:2] == ["docker", "run"] for call in other.calls)

    changed = tmp_path / "changed.csv"
    changed.write_text(
        indicators.read_text(encoding="utf-8").replace("y", "n", 1), encoding="utf-8"
    )
    third = FakeDocker()
    run_engine(
        changed,
        EngineConfig.for_interva5(),
        tmp_path / "run",
        runner=third,
        reuse=True,
        overwrite=True,
    )
    assert any(call[:2] == ["docker", "run"] for call in third.calls)
