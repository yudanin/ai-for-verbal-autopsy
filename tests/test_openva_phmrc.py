"""P1 and P2 on the PHMRC questionnaire: trained per fold, through openVA's PHMRC mode.

The engine is replaced by a stand-in that behaves the way openVA's PHMRC mode does — it answers
with the training data's own cause names, and it refuses to be given a record twice — so these
tests check the arm, the frames it writes and the boundary it must not cross, without Docker.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import va.engines.openva as openva
from va.contract import Stage, validate
from va.cv import run_arm
from va.folds import FoldConfig, build_folds
from va.labels import get_label_space
from va.pipelines.base import FitContext, PipelineError
from va.pipelines.openva_phmrc import (
    ID_COLUMN,
    InSilicoVAPhmrcPipeline,
    InterVA5PhmrcPipeline,
    read_questionnaire,
)

SPACE = get_label_space("phmrc_adult_gs34")
CAUSES = ("AIDS", "Malaria", "Stroke", "TB")
#: A questionnaire column, a gold-standard column and a narrative stem: only the first is an answer.
HEADER = ("site", "a2_01", "a2_02", "gs_text34", "va34", "word_fever", "newid")


def write_questionnaire(path: Path, n: int = 40) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(HEADER)
        for i in range(n):
            cause = CAUSES[i % len(CAUSES)]
            writer.writerow(("site-a", i % 3, i % 5, cause, i, "fever", f"r{i:03d}"))
    return path


class FakePhmrcEngine:
    """Stands in for the image: answers with the training frame's causes, a row per test record."""

    def __init__(
        self,
        *,
        converged: bool = True,
        drop: tuple[str, ...] = (),
        extensions: int = 0,
        imprecise: bool = False,
    ) -> None:
        self.label = openva.scripts_sha256()
        self.converged = converged
        #: When not converged: Malaria fails the half-width test alone (stationarity passes),
        #: which is what --allow-imprecise may accept; otherwise it fails stationarity.
        self.imprecise = imprecise
        self.extensions = extensions
        self.drop = drop
        self.configs: list[dict] = []
        self.frames: list[tuple[list[str], list[str]]] = []

    def __call__(self, command, **kwargs) -> subprocess.CompletedProcess:
        command = list(command)
        if command[:3] == ["docker", "image", "inspect"]:
            info = {
                "Id": "sha256:fake",
                "Os": "linux",
                "Architecture": "arm64",
                "Config": {"Labels": {openva.SCRIPT_LABEL: self.label}},
            }
            return subprocess.CompletedProcess(command, 0, json.dumps(info), "")
        mount = next(part for part in command if part.startswith("type=bind,"))
        work = Path(mount.split("source=", 1)[1].rsplit(",target=", 1)[0])
        config = json.loads((work / "config.json").read_text(encoding="utf-8"))
        self.configs.append(config)

        def host(path: str) -> Path:
            return work / path.removeprefix(f"{openva.CONTAINER_WORK}/")

        def read(path: Path) -> tuple[list[str], list[list[str]]]:
            with path.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            return rows[0], rows[1:]

        test_header, test_rows = read(host(config["input"]))
        train_header, train_rows = read(host(config["train"]))
        self.frames.append(([r[0] for r in train_rows], [r[0] for r in test_rows]))
        assert test_header[0] == ID_COLUMN and train_header[0] == ID_COLUMN
        assert config["cause_column"] in train_header and config["cause_column"] in test_header
        assert train_header == test_header, "phmrc_adult_convert stops unless they match"
        cause_at_test = test_header.index(config["cause_column"])
        withheld = {row[cause_at_test] for row in test_rows}
        assert withheld == {"(withheld)"}, f"a label reached the engine: {withheld}"
        # openVA answers over the causes the training records hold, in their own names.
        cause_at = train_header.index(config["cause_column"])
        causes = sorted({row[cause_at] for row in train_rows})
        kept = [row[0] for row in test_rows if row[0] not in self.drop]
        out = host(config["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        with (out / "probabilities.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(("ID", *causes))
            share = [f"{1 / len(causes):.17g}"] * len(causes)
            for record in kept:
                writer.writerow((record, *share))
        with (out / "dropped_ids.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(("ID",))
            writer.writerows((r,) for r in self.drop)
        session = {
            "model": config["model"],
            "data_type": config.get("data_type"),
            "phmrc": {"training_records": len(train_rows), "cutoff": config["cutoff"]},
            "settings": config.get("interva5") or config.get("insilicova"),
            "versions": {"R": "4.5.1", "openVA": "1.2.0", "java": "21"},
            "counts": {"input_records": len(test_rows), "output_records": len(kept)},
            "convergence": (
                {
                    "test": "heidel",
                    "conv_csmf": 0.02,
                    "causes_tested": len(causes),
                    "causes_failed": [] if self.converged else ["Malaria"],
                    "causes": [
                        {
                            "cause": "Malaria",
                            "stationary": self.converged or self.imprecise,
                            "pvalue": 0.4 if (self.converged or self.imprecise) else 0.01,
                            "pvalue_adjusted": 1.0 if (self.converged or self.imprecise) else 0.03,
                            "halfwidth_passed": self.converged,
                            "mean": 0.03,
                            "halfwidth": 0.004,
                        }
                    ],
                    "converged": self.converged,
                    "auto_length": config["insilicova"].get("auto_length", False),
                    "chain_extensions": self.extensions,
                    "nsim_effective": config["insilicova"]["nsim"] * 2**self.extensions,
                }
                if config["model"] == openva.INSILICOVA
                else None
            ),
            "seconds": 2.0,
        }
        (out / "r_session.json").write_text(json.dumps(session), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "done", "")


@pytest.fixture
def questionnaire(tmp_path):
    return read_questionnaire(write_questionnaire(tmp_path / "phmrc_adult.csv"))


class Records:
    """The runner hands a pipeline a Dataset; these arms read only its record ids."""

    def __init__(self, record_ids):
        self.record_ids = tuple(record_ids)


def make_arm(questionnaire, tmp_path, fake=None, *, model=openva.INTERVA5, **kwargs):
    cls = InterVA5PhmrcPipeline if model == openva.INTERVA5 else InSilicoVAPhmrcPipeline
    return cls(
        SPACE,
        questionnaire=questionnaire,
        config=openva.EngineConfig.for_phmrc(model, **kwargs),
        work_root=tmp_path / "work",
        runner=fake or FakePhmrcEngine(),
    )


# -- what the questionnaire keeps, and what it never passes on ---------------------------


def test_the_questionnaire_drops_the_labels_and_the_narrative_stems(questionnaire):
    assert ID_COLUMN not in questionnaire.columns
    assert questionnaire.columns == ("site", "a2_01", "a2_02")
    assert questionnaire.left_out == {"gold standard": 2, "narrative word stems": 1}
    assert len(questionnaire) == 40
    assert questionnaire.as_dict()["columns_left_out"] == questionnaire.left_out


def test_a_questionnaire_without_its_id_column_is_refused(tmp_path):
    path = tmp_path / "no_id.csv"
    path.write_text("site,a2_01\nsite-a,1\n", encoding="utf-8")
    with pytest.raises(PipelineError, match="has no 'newid' column"):
        read_questionnaire(path)


def test_a_repeated_record_id_is_refused(tmp_path):
    path = tmp_path / "twice.csv"
    path.write_text("newid,a2_01\nr1,1\nr1,2\n", encoding="utf-8")
    with pytest.raises(PipelineError, match="appears twice"):
        read_questionnaire(path)


# -- the arm ------------------------------------------------------------------------------


def test_p1_on_phmrc_declares_that_it_trains(questionnaire, tmp_path):
    arm = make_arm(questionnaire, tmp_path)
    assert (arm.id, arm.capabilities.trains, arm.capabilities.is_conventional) == ("P1", True, True)
    config = arm.config()
    assert config["engine"]["data_type"] == "PHMRC"
    assert config["engine"]["cutoff"] == "default"
    assert config["cause_map"].startswith("none")
    assert config["questionnaire"]["columns_left_out"]["gold standard"] == 2


def test_a_who2016_configuration_is_refused(questionnaire, tmp_path):
    with pytest.raises(PipelineError, match="needs a PHMRC engine configuration"):
        InterVA5PhmrcPipeline(
            SPACE,
            questionnaire=questionnaire,
            config=openva.EngineConfig.for_interva5(),
            work_root=tmp_path / "work",
        )


def test_predicting_before_fitting_is_refused(questionnaire, tmp_path):
    arm = make_arm(questionnaire, tmp_path)
    with pytest.raises(PipelineError, match="called before fit"):
        arm.predict(Records(["r000"]), stage=Stage.OUTER)


def test_the_fit_and_the_scored_records_never_share_a_record(questionnaire, tmp_path):
    """The engine converts both frames together, so the adapter must refuse a run whose training
    frame holds a record it is about to be scored on."""
    fake = FakePhmrcEngine()
    arm = make_arm(questionnaire, tmp_path, fake)
    ids = [f"r{i:03d}" for i in range(20)]
    arm.fit(Records(ids), [CAUSES[i % 4] for i in range(20)], context=FitContext(fold_id="outer-0"))
    with pytest.raises(openva.EngineError, match="in both the training and the input file"):
        arm.predict(Records(ids[:5]), stage=Stage.OUTER, fold_id="outer-0")


def test_one_fit_and_predict_writes_two_frames_and_answers_in_the_label_space(
    questionnaire, tmp_path
):
    fake = FakePhmrcEngine()
    arm = make_arm(questionnaire, tmp_path, fake)
    train = [f"r{i:03d}" for i in range(30)]
    test = [f"r{i:03d}" for i in range(30, 40)]
    arm.fit(
        Records(train),
        [CAUSES[i % 4] for i in range(30)],
        context=FitContext(fold_id="outer-0"),
    )
    predictions = arm.predict(Records(test), stage=Stage.OUTER, fold_id="outer-0")
    validate(predictions, SPACE)
    assert predictions.probs.sum(axis=1) == pytest.approx(np.ones(len(test)))
    # The engine answered over four causes; the other 30 of the label space are zero.
    assert int((predictions.probs[0] > 0).sum()) == len(CAUSES)
    train_ids, test_ids = fake.frames[0]
    assert train_ids == train and test_ids == test
    assert fake.configs[0]["data_type"] == "PHMRC"
    assert fake.configs[0]["phmrc_type"] == "adult"
    [run] = arm.fold_runs
    assert (run.training_records, run.scored_records, run.records_without_a_row) == (30, 10, 0)


def test_a_record_the_engine_drops_gets_the_fits_training_cause_frequencies(
    questionnaire, tmp_path
):
    fake = FakePhmrcEngine(drop=("r035",))
    arm = make_arm(questionnaire, tmp_path, fake)
    train = [f"r{i:03d}" for i in range(30)]
    labels = ["AIDS"] * 24 + ["Malaria"] * 6
    arm.fit(Records(train), labels, context=FitContext(fold_id="outer-0"))
    predictions = arm.predict(
        Records([f"r{i:03d}" for i in range(30, 40)]), stage=Stage.OUTER, fold_id="outer-0"
    )
    row = predictions.probs[predictions.record_ids.index("r035")]
    assert row[SPACE.causes.index("AIDS")] == pytest.approx(0.8)
    assert row[SPACE.causes.index("Malaria")] == pytest.approx(0.2)
    assert arm.fold_runs[-1].records_without_a_row == 1


def test_a_cause_outside_the_label_space_is_refused(questionnaire, tmp_path):
    arm = make_arm(questionnaire, tmp_path)
    with pytest.raises(PipelineError, match="outside its label space"):
        arm.fit(Records(["r000"]), ["Not A Cause"], context=FitContext(fold_id="outer-0"))


def test_a_record_the_questionnaire_does_not_hold_is_refused(questionnaire, tmp_path):
    arm = make_arm(questionnaire, tmp_path)
    with pytest.raises(PipelineError, match="no answers for 1 of the 1 training records"):
        arm.fit(Records(["nobody"]), ["AIDS"], context=FitContext(fold_id="outer-0"))


def test_p2_carries_each_folds_convergence(questionnaire, tmp_path):
    fake = FakePhmrcEngine(converged=False)
    arm = make_arm(
        questionnaire,
        tmp_path,
        fake,
        model=openva.INSILICOVA,
        nsim=100,
        burnin=10,
        thin=1,
        seed=1,
        conv_csmf=0.02,
    )
    arm.require_convergence = False
    arm._require_convergence = False
    arm.fit(
        Records([f"r{i:03d}" for i in range(30)]),
        [CAUSES[i % 4] for i in range(30)],
        context=FitContext(fold_id="outer-0"),
    )
    arm.predict(Records([f"r{i:03d}" for i in range(30, 40)]), stage=Stage.OUTER, fold_id="outer-0")
    assert arm.converged is False
    assert arm.fold_runs[-1].converged is False


# -- through the runner -------------------------------------------------------------------


def test_the_runner_fits_the_arm_once_per_fold_and_for_the_holdout(questionnaire, tmp_path):
    """31 engine runs for a 5x5 scheme: one per outer fold, 25 for the out-of-fold matrix, one
    for the holdout. That count is the cost of a trained conventional arm, and it is checked."""
    ids = [f"r{i:03d}" for i in range(40)]
    truth = {r: CAUSES[i % len(CAUSES)] for i, r in enumerate(ids)}
    config = FoldConfig(n_outer=2, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    assignment = build_folds(ids, [truth[r] for r in ids], config=config)

    class Data:
        """The slice of Dataset these arms and the runner actually touch."""

        label_space = SPACE
        questions = ()
        out_of_scope = 0

        def __init__(self, record_ids=tuple(ids)):
            self.record_ids = tuple(record_ids)
            self.truth = truth

        @property
        def labelled_ids(self):
            return self.record_ids

        def subset(self, wanted):
            return Data(wanted)

        def blind(self):
            return self

    fake = FakePhmrcEngine()
    runs = []

    def make():
        arm = make_arm(questionnaire, tmp_path / f"run{len(runs)}", fake)
        runs.append(arm)
        return arm

    run = run_arm(make, Data(), assignment)
    assert run.model_id == "P1"
    for predictions in run.sets():
        validate(predictions, SPACE)
    # 2 outer fits + 2x2 inner fits + 1 holdout fit = 7 engine runs for this small scheme.
    assert len(fake.frames) == 7
    for train_ids, test_ids in fake.frames:
        assert not set(train_ids) & set(test_ids), "no fit may see a record it is scored on"


def test_va_run_p1_on_a_questionnaire_stores_the_run_and_every_fit(tmp_path, monkeypatch, capsys):
    """Through the CLI: the fold file drives the fits, the log records each one, and the message
    says the arm trained — because on this input it does."""
    import va.cli
    import va.pipelines.openva_phmrc as arm_module
    from twin_fixture import rows, write_data_file
    from va.folds import write_folds

    rakai = get_label_space("rakai_study34")
    records = rows()
    data = write_data_file(tmp_path / "data.csv", records)
    dataset = __import__("va.ingest", fromlist=["load_dataset"]).load_dataset(data, rakai)
    ids = dataset.labelled_ids
    assignment = build_folds(
        ids,
        [dataset.truth[r] for r in ids],
        config=FoldConfig(n_outer=2, n_inner=2, holdout_fraction=0.2, label_space=rakai.id),
    )
    folds, _ = write_folds(assignment, tmp_path / "folds_v1.csv")

    # A questionnaire keyed by the same record ids. The fake engine does not convert it, so its
    # columns need only be answers rather than labels or word stems.
    questionnaire = tmp_path / "questionnaire.csv"
    with questionnaire.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(("newid", "a2_01", "gs_text34", "word_fever"))
        for record in dataset.record_ids:
            writer.writerow((record, 1, "should not be read", "fever"))

    fake = FakePhmrcEngine()
    real = arm_module.run_engine
    monkeypatch.setattr(arm_module, "run_engine", lambda *a, **k: real(*a, **{**k, "runner": fake}))
    code = va.cli.main(
        [
            "run",
            "p1",
            "--data",
            str(data),
            "--label-space",
            rakai.id,
            "--folds",
            str(folds),
            "--results",
            str(tmp_path / "results"),
            "--work",
            str(tmp_path / "work"),
            "--phmrc-questionnaire",
            str(questionnaire),
        ]
    )
    assert code == 0, capsys.readouterr().err
    printed = capsys.readouterr().out
    assert "stored P1" in printed and "TRAINED" in printed
    [log_path] = (tmp_path / "results").glob("P1/*/*/p1.json")
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["config"]["engine"]["data_type"] == "PHMRC"
    assert log["config"]["cause_map"].startswith("none")
    assert log["engine_fits"] == len(log["folds"]) == 7  # 2 outer + 2x2 inner + 1 holdout
    assert {f["stage"] for f in log["folds"]} == {"outer", "oof", "holdout"}
    # No label crossed into the engine, and no fit saw a record it scored.
    for train_ids, test_ids in fake.frames:
        assert not set(train_ids) & set(test_ids)


def test_the_sampler_may_extend_its_chain_on_phmrc_and_the_fold_records_what_it_used():
    """No fixed chain length converges on every fold here, so PHMRC mode uses openVA's own
    auto.length. Each fold therefore has its own effective chain, and the log has to say so."""
    config = openva.EngineConfig.for_phmrc(
        openva.INSILICOVA, nsim=10000, burnin=5000, thin=20, seed=1, conv_csmf=0.02
    )
    assert config.as_dict()["insilicova"]["auto_length"] is True

    # A WHO 2016 configuration keeps one stated chain, and its dict gains no key, so runs stored
    # before this setting existed keep their configuration hash.
    who = openva.EngineConfig.for_insilicova(nsim=10000, burnin=5000, thin=20, seed=1)
    assert "auto_length" not in who.as_dict()["insilicova"]
    assert who.hash("s" * 64) == openva.EngineConfig.for_insilicova(
        nsim=10000, burnin=5000, thin=20, seed=1
    ).hash("s" * 64)


def test_a_fold_reports_the_chain_the_sampler_actually_ran(questionnaire, tmp_path):
    fake = FakePhmrcEngine(extensions=2)
    arm = make_arm(
        questionnaire,
        tmp_path,
        fake,
        model=openva.INSILICOVA,
        nsim=10000,
        burnin=5000,
        thin=20,
        seed=1,
        conv_csmf=0.02,
    )
    arm.fit(
        Records([f"r{i:03d}" for i in range(30)]),
        [CAUSES[i % 4] for i in range(30)],
        context=FitContext(fold_id="outer-0"),
    )
    arm.predict(Records([f"r{i:03d}" for i in range(30, 40)]), stage=Stage.OUTER, fold_id="outer-0")
    logged = arm.fold_runs[-1].as_dict()
    assert logged["chain_extensions"] == 2
    assert logged["nsim_effective"] == 40000  # doubled twice, which is openVA's limit


def _fit_and_predict(arm):
    ids = [f"r{i:03d}" for i in range(20)]
    arm.fit(Records(ids), [CAUSES[i % 4] for i in range(20)], context=FitContext(fold_id="outer-0"))
    return arm.predict(
        Records([f"r{i:03d}" for i in range(20, 25)]), stage=Stage.OUTER, fold_id="outer-0"
    )


def test_a_named_imprecise_cause_is_accepted_and_recorded(questionnaire, tmp_path):
    """--allow-imprecise: a fit in which the named cause alone fails the half-width test, with
    its stationarity passing, is accepted and says so in its fold record; the arm counts as
    converged. Without the allowance the same fit refuses the run."""
    from va.engines.openva import EngineNotConverged

    def make(allow, where):
        return InSilicoVAPhmrcPipeline(
            SPACE,
            questionnaire=questionnaire,
            config=openva.EngineConfig.for_phmrc("InSilicoVA", nsim=200),
            work_root=tmp_path / where,
            runner=FakePhmrcEngine(converged=False, imprecise=True),
            allow_imprecise=("Malaria",) if allow else (),
        )

    with pytest.raises(EngineNotConverged, match="Malaria: half-width too wide"):
        _fit_and_predict(make(False, "refused"))

    arm = make(True, "allowed")
    _fit_and_predict(arm)
    assert arm.converged is True
    [fold_run] = arm.fold_runs
    assert fold_run.converged is False  # the check's own verdict is kept
    assert fold_run.imprecise_causes == ("Malaria",)
    assert fold_run.as_dict()["imprecise_causes"] == ["Malaria"]
    assert arm.config()["allow_imprecise"] == ["Malaria"]
    # The allowance is part of the arm's identity: a run accepted under it has its own hash.
    assert make(True, "a").config_hash != make(False, "b").config_hash
    # And the record reads back only under the same allowance.
    from va.engines.openva import load_engine_output

    with pytest.raises(EngineNotConverged):
        load_engine_output(fold_run.work_dir)
    assert load_engine_output(
        fold_run.work_dir, allow_imprecise=("Malaria",)
    ).accepted_imprecise == ("Malaria",)


def test_the_allowance_does_not_cover_a_stationarity_failure(questionnaire, tmp_path):
    from va.engines.openva import EngineNotConverged

    arm = InSilicoVAPhmrcPipeline(
        SPACE,
        questionnaire=questionnaire,
        config=openva.EngineConfig.for_phmrc("InSilicoVA", nsim=200),
        work_root=tmp_path / "work",
        runner=FakePhmrcEngine(converged=False, imprecise=False),
        allow_imprecise=("Malaria",),
    )
    with pytest.raises(EngineNotConverged, match="not stationary"):
        _fit_and_predict(arm)


def test_a_refused_fit_is_accepted_under_a_later_allowance_without_sampling_again(
    questionnaire, tmp_path
):
    """--reuse after a refusal: the fit's record is judged afresh under the allowance, and the
    engine is not run again for it."""
    from va.engines.openva import EngineNotConverged

    fake = FakePhmrcEngine(converged=False, imprecise=True)

    def make(allow, reuse):
        return InSilicoVAPhmrcPipeline(
            SPACE,
            questionnaire=questionnaire,
            config=openva.EngineConfig.for_phmrc("InSilicoVA", nsim=200),
            work_root=tmp_path / "work",
            runner=fake,
            allow_imprecise=("Malaria",) if allow else (),
            overwrite=True,
            reuse=reuse,
        )

    with pytest.raises(EngineNotConverged):
        _fit_and_predict(make(False, False))
    runs_before = sum(1 for c in fake.configs)

    arm = make(True, True)
    _fit_and_predict(arm)
    assert sum(1 for c in fake.configs) == runs_before  # nothing sampled again
    [fold_run] = arm.fold_runs
    assert fold_run.reused is True and fold_run.imprecise_causes == ("Malaria",)
    assert fold_run.as_dict()["reused"] is True
