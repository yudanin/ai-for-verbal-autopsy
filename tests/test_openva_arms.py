"""P1 and P2: one engine run, mapped to the study's causes and sliced into the folds."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from twin_fixture import write_data_file
from va.contract import Stage, validate
from va.cv import run_arm
from va.engines.openva import EngineOutput
from va.folds import FoldConfig, build_folds, write_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.pipelines.base import PipelineError
from va.pipelines.openva_base import (
    CAUSE_MAP_DIR,
    CAUSE_MAP_FILE,
    CauseMap,
    config_hash_for,
    map_probabilities,
)
from va.pipelines.p1_openva import InterVA5Pipeline
from va.pipelines.p2_insilicova import InSilicoVAPipeline

SPACE = get_label_space("rakai_study34")
SHIPPED = CauseMap.load()
TB, HIV = "Pulmonary tuberculosis", "HIV/AIDS related death"
NEONATAL = "Neonatal sepsis"


def engine_output(record_ids, causes, probs, *, dropped=(), meta=None):
    return EngineOutput(
        work_dir=Path("/nowhere"),
        record_ids=tuple(record_ids),
        causes=tuple(causes),
        probs=np.asarray(probs, dtype=float),
        dropped=tuple(dropped),
        meta={
            "converged": None,
            "config_hash": "engine00",
            "scripts_sha256": "s" * 64,
            **(meta or {}),
        },
    )


def small_map(tmp_path, mapping, out_of_population=(NEONATAL,), label_space="rakai_study34"):
    path = tmp_path / CAUSE_MAP_FILE
    path.write_text(
        yaml.safe_dump(
            {
                "id": "test_map",
                "version": "0.0.1",
                "verified": False,
                "to_label_space": {"id": label_space},
                "map": mapping,
                "out_of_study_population": list(out_of_population),
            }
        ),
        encoding="utf-8",
    )
    return CauseMap.load(CAUSE_MAP_FILE, tmp_path)


def test_causes_that_share_a_target_are_added_and_the_row_is_renormalised(tmp_path):
    cause_map = small_map(tmp_path, {TB: "HIV/AIDS/TB", HIV: "HIV/AIDS/TB", "Malaria": "Malaria"})
    output = engine_output(["r1"], [TB, HIV, "Malaria", NEONATAL], [[0.2, 0.3, 0.4, 0.1]])
    mapped, report = map_probabilities(output, cause_map, SPACE)
    row = mapped[0]
    assert row.sum() == pytest.approx(1.0)
    # 0.5 of 0.9 surviving mass is HIV/AIDS/TB; the neonatal 0.1 is dropped, not spread.
    assert row[SPACE.causes.index("HIV/AIDS/TB")] == pytest.approx(0.5 / 0.9)
    assert row[SPACE.causes.index("Malaria")] == pytest.approx(0.4 / 0.9)
    assert report.out_of_population_mass_max == pytest.approx(0.1)
    assert (report.records, report.without_probability) == (1, 0)


def test_a_cause_outside_the_study_population_on_top_is_counted_not_only_averaged(tmp_path):
    """Mean dropped mass hides the shape of the loss: a few records can have a neonatal cause as
    their single most probable answer while the average stays small."""
    cause_map = small_map(tmp_path, {TB: "HIV/AIDS/TB", "Malaria": "Malaria"})
    output = engine_output(
        ["r1", "r2", "r3"],
        [TB, "Malaria", NEONATAL],
        [[0.1, 0.1, 0.8], [0.9, 0.05, 0.05], [0.4, 0.5, 0.1]],
    )
    _, report = map_probabilities(output, cause_map, SPACE)
    assert report.out_of_population_top_records == 1
    assert report.out_of_population_mass_mean == pytest.approx(0.95 / 3)
    assert report.as_dict()["out_of_population_top_records"] == 1


def test_a_map_that_does_not_name_its_label_space_or_contradicts_itself_is_refused(tmp_path):
    def write(content):
        path = tmp_path / CAUSE_MAP_FILE
        path.write_text(yaml.safe_dump(content), encoding="utf-8")
        return path

    write({"id": "m", "version": "0.0.1", "verified": False, "map": {TB: "HIV/AIDS/TB"}})
    with pytest.raises(PipelineError, match="does not say which label space"):
        CauseMap.load(CAUSE_MAP_FILE, tmp_path)

    write(
        {
            "id": "m",
            "version": "0.0.1",
            "verified": False,
            "to_label_space": {"id": SPACE.id},
            "map": {TB: "HIV/AIDS/TB", NEONATAL: "Malaria"},
            "out_of_study_population": [NEONATAL],
        }
    )
    with pytest.raises(PipelineError, match="both maps and drops"):
        CauseMap.load(CAUSE_MAP_FILE, tmp_path)


def test_a_record_with_no_probability_gets_the_runs_cause_fractions(tmp_path):
    cause_map = small_map(tmp_path, {TB: "HIV/AIDS/TB", "Malaria": "Malaria"})
    output = engine_output(
        ["r1", "r2", "empty"],
        [TB, "Malaria", NEONATAL],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    )
    arm = InterVA5Pipeline.from_engine(output, cause_map, SPACE)
    assert arm.report.without_probability == 1
    row = arm.predict(_Records(["empty"]), stage=Stage.OUTER, fold_id="outer-0").probs[0]
    fractions = arm.predict(
        _Records(["r1", "r2"]), stage=Stage.OUTER, fold_id="outer-0"
    ).probs.mean(axis=0)
    assert row == pytest.approx(fractions)
    assert row.sum() == pytest.approx(1.0)


def test_a_record_the_engine_never_returned_also_gets_the_cause_fractions(tmp_path):
    cause_map = small_map(tmp_path, {TB: "HIV/AIDS/TB", "Malaria": "Malaria"})
    output = engine_output(["r1"], [TB, "Malaria"], [[0.25, 0.75]], dropped=("gone",))
    arm = InterVA5Pipeline.from_engine(output, cause_map, SPACE)
    assert arm.records_without_a_row(("r1", "gone")) == ("gone",)
    assert arm.report.dropped_by_engine == 1
    predictions = arm.predict(_Records(["gone"]), stage=Stage.HOLDOUT)
    validate(predictions, SPACE)
    assert predictions.probs[0].sum() == pytest.approx(1.0)


def test_an_engine_cause_the_map_does_not_cover_is_refused(tmp_path):
    cause_map = small_map(tmp_path, {TB: "HIV/AIDS/TB"})
    output = engine_output(["r1"], [TB, "Dengue fever"], [[0.5, 0.5]])
    with pytest.raises(PipelineError, match="does not cover"):
        map_probabilities(output, cause_map, SPACE)


def test_a_map_is_refused_when_it_targets_another_label_space(tmp_path):
    other = small_map(tmp_path, {TB: "HIV/AIDS/TB"}, label_space="phmrc_adult_gs34")
    with pytest.raises(PipelineError, match="not to 'rakai_study34'"):
        other.check_against(SPACE)
    wrong = small_map(tmp_path, {TB: "Tuberculosis"})
    with pytest.raises(PipelineError, match="not in rakai_study34"):
        wrong.check_against(SPACE)


def test_p1_does_not_train_and_refuses_labels(tmp_path):
    cause_map = small_map(tmp_path, {TB: "HIV/AIDS/TB"})
    arm = InterVA5Pipeline.from_engine(engine_output(["r1"], [TB], [[1.0]]), cause_map, SPACE)
    assert (arm.capabilities.trains, arm.capabilities.is_conventional) == (False, True)
    with pytest.raises(PipelineError, match="trains=False"):
        arm.fit(_Records(["r1"]), ["Malaria"])


def test_the_config_hash_follows_the_engine_and_the_map(tmp_path):
    first = small_map(tmp_path, {TB: "HIV/AIDS/TB"})
    other_dir = tmp_path / "b"
    other_dir.mkdir()
    second = small_map(other_dir, {TB: "Other and unspecified infectious diseases"})
    output = engine_output(["r1"], [TB], [[1.0]])
    other_engine = engine_output(["r1"], [TB], [[1.0]], meta={"config_hash": "engine99"})
    assert config_hash_for(output, first, "P1", "0.1.0") != config_hash_for(
        output, second, "P1", "0.1.0"
    )
    assert config_hash_for(output, first, "P1", "0.1.0") != config_hash_for(
        other_engine, first, "P1", "0.1.0"
    )
    assert config_hash_for(output, first, "P1", "0.1.0") == config_hash_for(
        output, first, "P1", "0.1.0"
    )


def test_the_shipped_map_covers_interva5_and_stays_inside_the_study_causes():
    assert (CAUSE_MAP_DIR / CAUSE_MAP_FILE).exists()
    SHIPPED.check_against(SPACE)
    assert len(SHIPPED.map) + len(SHIPPED.out_of_study_population) == 61
    assert not set(SHIPPED.map) & set(SHIPPED.out_of_study_population)
    assert set(SHIPPED.map.values()) == set(SPACE.causes)
    assert SHIPPED.verified is True  # checked against S1 and S3 on 2026-09-16
    source = SHIPPED.source
    assert source["s1_table"]["doi"].endswith(".s001") and source["s3_table"]["doi"].endswith(
        ".s003"
    )


PHMRC_MAP_FILE = "who2016_to_phmrc_adult_gs34.yaml"


def test_the_phmrc_map_covers_interva5_and_says_what_it_cannot_reach():
    """The PHMRC map has the same duty as the Rakai one — cover all 61 engine causes — but the two
    lists cross-cut, so six study causes have no engine cause at all. That is a limit of P1 and P2
    on this data, and the file has to say so rather than leave it to be discovered in a score."""
    phmrc = get_label_space("phmrc_adult_gs34")
    cause_map = CauseMap.load(PHMRC_MAP_FILE)
    cause_map.check_against(phmrc)
    assert len(cause_map.map) + len(cause_map.out_of_study_population) == 61
    assert not set(cause_map.map) & set(cause_map.out_of_study_population)
    assert cause_map.verified is False  # nobody has checked it against the published table yet

    unreachable = sorted(set(phmrc.causes) - set(cause_map.map.values()))
    assert unreachable == [
        "Cervical Cancer",
        "Colorectal Cancer",
        "Esophageal Cancer",
        "Leukemia/Lymphomas",
        "Prostate Cancer",
        "Stomach Cancer",
    ]
    stated = yaml.safe_load((CAUSE_MAP_DIR / PHMRC_MAP_FILE).read_text(encoding="utf-8"))
    spans = stated["one_engine_cause_spanning_several_study_causes"]
    covered = {c for row in spans["rows"] for c in row["would_cover"]}
    assert set(unreachable) <= covered, "every unreachable cause must be explained in the file"
    assert "5.2%" in spans["consequence"]
    # The map's source is the published table, and the deviations from it are each named.
    assert cause_map.source["table"]["number"] == 2
    assert {row["cause"] for row in stated["deviations_from_the_table"]["rows"]} <= set(
        cause_map.map
    )


def test_both_shipped_maps_use_the_same_dropped_causes_for_adults():
    """Both label spaces are adults 15+, so both maps drop the same neonatal and stillbirth
    causes. A difference between them would mean one of the two is wrong."""
    phmrc = CauseMap.load(PHMRC_MAP_FILE)
    assert set(phmrc.out_of_study_population) >= set(SHIPPED.out_of_study_population)
    only_phmrc = set(phmrc.out_of_study_population) - set(SHIPPED.out_of_study_population)
    # The Rakai study maps congenital malformation to a maternal cause; PHMRC's adult list has no
    # home for it at all, so this map drops it. docs/cause-maps.md explains both.
    assert only_phmrc == {"Congenital malformation"}


def test_one_engine_run_fills_every_fold_and_the_holdout(tmp_path):
    data = write_data_file(tmp_path / "data.csv")
    dataset = load_dataset(data, SPACE)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    assignment = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
    rng = np.random.default_rng(0)
    causes = [TB, HIV, "Malaria", NEONATAL]
    probs = rng.random((len(dataset.record_ids), len(causes)))
    cause_map = small_map(
        tmp_path,
        {TB: "HIV/AIDS/TB", HIV: "HIV/AIDS/TB", "Malaria": "Malaria"},
    )
    output = engine_output(dataset.record_ids, causes, probs)
    run = run_arm(
        lambda: InterVA5Pipeline.from_engine(output, cause_map, SPACE), dataset, assignment
    )
    assert run.model_id == "P1"
    for predictions in run.sets():
        validate(predictions, SPACE)
        assert predictions.probs.sum(axis=1) == pytest.approx(np.ones(len(predictions)))
    # Every labelled record is scored once by the outer folds, from the one engine run.
    scored = [r for part in run.outer for r in part.record_ids]
    assert sorted(scored) == sorted(set(ids) - set(assignment.holdout_ids))


def _p1_run(tmp_path, monkeypatch, *, skip_a_labelled_record=False):
    """Scaffold a `va run p1`: a twin data file, folds, an indicator file and a fake engine.

    With `skip_a_labelled_record` the engine answers for every record but one, as a stale
    indicator file would. Returns the dataset and the command line, so a test can add flags
    and call main itself.
    """
    import va.engines.openva as openva

    data = write_data_file(tmp_path / "data.csv")
    dataset = load_dataset(data, SPACE)
    ids = dataset.labelled_ids
    assignment = build_folds(
        ids,
        [dataset.truth[r] for r in ids],
        config=FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id),
    )
    folds, _ = write_folds(assignment, tmp_path / "folds_v1.csv")
    left_out = {ids[0]} if skip_a_labelled_record else set()
    indicators = tmp_path / "who2016_indicators.csv"
    rows = "".join(f"{r}\n" for r in dataset.record_ids if r not in left_out)
    indicators.write_text(f"ID\n{rows}", encoding="utf-8")
    shipped_causes = sorted(SHIPPED.map) + list(SHIPPED.out_of_study_population)
    answered = tuple(r for r in dataset.record_ids if r not in left_out)
    dropped = tuple(sorted(left_out))
    probs = np.full((len(answered), len(shipped_causes)), 1.0 / len(shipped_causes))

    def fake_run_engine(indicator_file, config, work_dir, **kwargs):
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        return engine_output(
            answered,
            shipped_causes,
            probs,
            dropped=dropped,
            meta={
                "config": config.as_dict(),
                "config_hash": "engine00",
                "image": {"name": "va-openva:local"},
                "input": {"records": len(dataset.record_ids)},
                "output": {
                    "records": len(answered),
                    "dropped_records": len(dropped),
                    "causes": len(shipped_causes),
                    "zero_sum_rows": 0,
                    "rows_not_summing_to_one": 0,
                    "non_finite_rows": 0,
                },
                "r_session": {"versions": {"R": "4.5.1"}, "seconds": 1.0},
            },
        )

    monkeypatch.setattr(openva, "run_engine", fake_run_engine)
    arguments = [
        "run",
        "p1",
        "--data",
        str(data),
        "--label-space",
        SPACE.id,
        "--folds",
        str(folds),
        "--results",
        str(tmp_path / "results"),
        "--work",
        str(tmp_path / "work"),
        "--indicators",
        str(indicators),
    ]
    return dataset, arguments


def test_va_run_p1_stores_the_run_and_logs_the_mapping(tmp_path, monkeypatch, capsys):
    from va.cli import main

    dataset, arguments = _p1_run(tmp_path, monkeypatch)
    assert main(arguments) == 0
    printed = capsys.readouterr().out
    assert "stored P1" in printed and "UNVERIFIED" not in printed
    [log_path] = (tmp_path / "results").glob("P1/*/*/p1.json")
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["config"]["cause_map"]["hash"] == SHIPPED.hash
    assert log["mapping"]["records"] == len(dataset.record_ids)
    assert log["labelled_records_without_a_row_of_their_own"] == 0

    # The same run over a map no one has checked must say so.
    import va.pipelines.openva_base as base

    unchecked = dataclasses.replace(SHIPPED, verified=False)
    monkeypatch.setattr(base.CauseMap, "load", classmethod(lambda cls, *a, **k: unchecked))
    assert main([*arguments, "--overwrite"]) == 0
    assert "UNVERIFIED cause map" in capsys.readouterr().out


def test_an_indicator_file_that_misses_labelled_records_is_refused(tmp_path, monkeypatch, capsys):
    """A stale or foreign indicator file leaves records for the fallback to answer. That is a
    silent loss of a whole arm's worth of prediction, so the run stops before the engine starts,
    unless it is allowed."""
    from va.cli import main

    _, arguments = _p1_run(tmp_path, monkeypatch, skip_a_labelled_record=True)
    assert main(arguments) == 1
    assert "may come from another data file" in capsys.readouterr().err

    assert main([*arguments, "--allow-missing-records"]) == 0
    printed = capsys.readouterr().out
    assert "stored P1" in printed
    [log_path] = (tmp_path / "results").glob("P1/*/*/p1.json")
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["labelled_records_without_a_row_of_their_own"] == 1


class _Records:
    """The runner hands a pipeline a Dataset; P1 reads only its record ids."""

    def __init__(self, record_ids):
        self.record_ids = tuple(record_ids)


def test_the_documented_table_lists_exactly_what_the_map_does():
    text = (CAUSE_MAP_DIR.parent / "docs" / "cause-maps.md").read_text(encoding="utf-8")
    for source, target in SHIPPED.map.items():
        row = next((line for line in text.splitlines() if line.startswith(f"| {target} |")), None)
        assert row is not None, f"no row for {target}"
        assert f"`{source}`" in row, f"{source} is not documented under {target}"
    for dropped in SHIPPED.out_of_study_population:
        assert f"- `{dropped}`" in text, dropped
    assert "verified: true" in text


def test_p1_and_p2_share_the_map_but_never_the_configuration(tmp_path):
    cause_map = small_map(tmp_path, {TB: "HIV/AIDS/TB"})
    interva = engine_output(["r1"], [TB], [[1.0]])
    insilico = engine_output(["r1"], [TB], [[1.0]], meta={"config_hash": "insilico1"})
    p1 = InterVA5Pipeline.from_engine(interva, cause_map, SPACE)
    p2 = InSilicoVAPipeline.from_engine(insilico, cause_map, SPACE)
    assert (p1.id, p2.id) == ("P1", "P2")
    assert p1.config_hash != p2.config_hash
    assert (p2.capabilities.trains, p2.capabilities.is_conventional) == (False, True)
    # The same engine output under two arms still differs, because the arm is in the hash.
    same = InSilicoVAPipeline.from_engine(interva, cause_map, SPACE)
    assert same.config_hash != p1.config_hash


def test_p2_carries_the_engines_convergence_result(tmp_path):
    cause_map = small_map(tmp_path, {TB: "HIV/AIDS/TB"})
    converged = engine_output(["r1"], [TB], [[1.0]], meta={"converged": True})
    failed = engine_output(["r1"], [TB], [[1.0]], meta={"converged": False})
    assert InSilicoVAPipeline.from_engine(converged, cause_map, SPACE).converged is True
    assert InSilicoVAPipeline.from_engine(failed, cause_map, SPACE).converged is False
    # InterVA-5 draws no samples, so it reports nothing either way.
    assert (
        InterVA5Pipeline.from_engine(
            engine_output(["r1"], [TB], [[1.0]]), cause_map, SPACE
        ).converged
        is None
    )


def test_va_run_p2_stores_the_sampler_settings_and_the_convergence_result(
    tmp_path, monkeypatch, capsys
):
    import va.engines.openva as openva
    from va.cli import main

    data = write_data_file(tmp_path / "data.csv")
    dataset = load_dataset(data, SPACE)
    ids = dataset.labelled_ids
    assignment = build_folds(
        ids,
        [dataset.truth[r] for r in ids],
        config=FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id),
    )
    folds, _ = write_folds(assignment, tmp_path / "folds_v1.csv")
    indicators = tmp_path / "who2016_indicators.csv"
    indicators.write_text("ID\n" + "".join(f"{r}\n" for r in dataset.record_ids), encoding="utf-8")
    causes = sorted(SHIPPED.map) + list(SHIPPED.out_of_study_population)
    probs = np.full((len(dataset.record_ids), len(causes)), 1.0 / len(causes))
    seen = {}

    def fake_run_engine(indicator_file, config, work_dir, **kwargs):
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        seen["settings"] = config.as_dict()
        seen["require_convergence"] = kwargs.get("require_convergence")
        return engine_output(
            dataset.record_ids,
            causes,
            probs,
            meta={
                "converged": False,
                "config": config.as_dict(),
                "config_hash": "insilico1",
                "image": {"name": "va-openva:local"},
                "input": {"records": len(dataset.record_ids)},
                "output": {
                    "records": len(dataset.record_ids),
                    "dropped_records": 0,
                    "causes": len(causes),
                    "zero_sum_rows": 0,
                    "rows_not_summing_to_one": 0,
                    "non_finite_rows": 0,
                },
                "r_session": {
                    "versions": {"R": "4.5.1"},
                    "seconds": 2.0,
                    "convergence": {
                        "test": "heidel",
                        "conv_csmf": 0.02,
                        "causes_tested": 11,
                        "causes_failed": ["Malaria"],
                    },
                },
            },
        )

    monkeypatch.setattr(openva, "run_engine", fake_run_engine)
    arguments = [
        "run",
        "p2",
        "--data",
        str(data),
        "--label-space",
        SPACE.id,
        "--folds",
        str(folds),
        "--results",
        str(tmp_path / "results"),
        "--work",
        str(tmp_path / "work"),
        "--indicators",
        str(indicators),
        "--nsim",
        "4000",
        "--seed",
        "7",
        "--allow-unconverged",
    ]
    assert main(arguments) == 0
    printed = capsys.readouterr().out
    assert "stored P2" in printed
    assert "STORED WITHOUT CONVERGENCE" in printed
    assert seen["require_convergence"] is False  # --allow-unconverged was given
    assert seen["settings"]["insilicova"]["nsim"] == 4000
    assert seen["settings"]["insilicova"]["seed"] == 7
    [log_path] = (tmp_path / "results").glob("P2/*/*/p2.json")
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["convergence"]["converged"] is False
    assert log["convergence"]["causes_failed"] == ["Malaria"]
    assert log["config"]["cause_map"]["hash"] == SHIPPED.hash


def test_va_run_p2_asks_the_engine_for_convergence_unless_told_otherwise(
    tmp_path, monkeypatch, capsys
):
    import va.engines.openva as openva
    from va.cli import main

    seen = {}

    def fake_run_engine(indicator_file, config, work_dir, **kwargs):
        seen["require_convergence"] = kwargs.get("require_convergence")
        raise openva.EngineNotConverged("the draws did not converge")

    monkeypatch.setattr(openva, "run_engine", fake_run_engine)
    data = write_data_file(tmp_path / "data.csv")
    dataset = load_dataset(data, SPACE)
    ids = dataset.labelled_ids
    assignment = build_folds(
        ids,
        [dataset.truth[r] for r in ids],
        config=FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id),
    )
    folds, _ = write_folds(assignment, tmp_path / "folds_v1.csv")
    indicators = tmp_path / "who2016_indicators.csv"
    indicators.write_text("ID\n" + "".join(f"{r}\n" for r in dataset.record_ids), encoding="utf-8")
    code = main(
        [
            "run",
            "p2",
            "--data",
            str(data),
            "--label-space",
            SPACE.id,
            "--folds",
            str(folds),
            "--results",
            str(tmp_path / "results"),
            "--work",
            str(tmp_path / "work"),
            "--indicators",
            str(indicators),
        ]
    )
    assert code == 1
    assert "did not converge" in capsys.readouterr().err
    assert seen["require_convergence"] is True
    assert not (tmp_path / "results").exists()
