"""Fold construction: the artifact that makes A6 - A3 a paired difference.

The invariants here are the ones no metric would catch if they were violated. A near-
duplicate split across the fold boundary raises every arm's score and looks like success.
"""

from __future__ import annotations

import numpy as np
import pytest

from va.folds import (
    NOT_APPLICABLE,
    FoldConfig,
    FoldError,
    build_folds,
    coverage_report,
    read_folds,
    validate_folds,
    write_folds,
)

CAUSES = ["AIDS", "Malaria", "TB", "Stroke", "Pneumonia", "Rare1", "Rare2"]
WEIGHTS = [0.30, 0.20, 0.20, 0.15, 0.10, 0.03, 0.02]


def make_population(n=876, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"r{i:04d}" for i in range(n)]
    strata = list(rng.choice(CAUSES, size=n, p=WEIGHTS))
    return ids, strata


# -- partitioning ----------------------------------------------------------------


def test_every_record_lands_in_exactly_one_place():
    ids, strata = make_population()
    assignment = build_folds(ids, strata)

    assert len(assignment) == len(ids)
    holdout = set(assignment.holdout_ids)
    covered = set(holdout)
    for outer in range(assignment.config.n_outer):
        test = set(assignment.outer_test(outer))
        assert not (test & holdout), "an outer fold reaches into the sequestered holdout"
        assert not (test & (covered - holdout)), "a record is in two outer folds"
        covered |= test
    assert covered == set(ids)


def test_outer_train_and_test_are_complementary():
    ids, strata = make_population()
    assignment = build_folds(ids, strata)
    scored = set(ids) - set(assignment.holdout_ids)
    for outer in range(assignment.config.n_outer):
        test = set(assignment.outer_test(outer))
        train = set(assignment.outer_train(outer))
        assert test | train == scored
        assert not (test & train)


def test_inner_folds_partition_each_outer_training_set():
    ids, strata = make_population()
    assignment = build_folds(ids, strata)
    for outer in range(assignment.config.n_outer):
        train = set(assignment.outer_train(outer))
        seen: set[str] = set()
        for inner in range(assignment.config.n_inner):
            held = set(assignment.inner_test(outer, inner))
            assert not (held & seen), "a record is held out by two inner folds"
            assert held <= train, "an inner fold reaches outside its outer training set"
            assert not (held & set(assignment.inner_train(outer, inner)))
            seen |= held
        assert seen == train


def test_holdout_is_about_the_requested_size_and_can_be_switched_off():
    ids, strata = make_population()
    assignment = build_folds(ids, strata, config=FoldConfig(holdout_fraction=0.2))
    assert 0.17 < len(assignment.holdout_ids) / len(ids) < 0.23

    none = build_folds(ids, strata, config=FoldConfig(holdout_fraction=0.0))
    assert none.holdout_ids == ()


def test_holdout_records_carry_no_fold_assignment():
    ids, strata = make_population()
    assignment = build_folds(ids, strata)
    for row in assignment.rows:
        if row.holdout:
            assert row.outer == NOT_APPLICABLE
            assert set(row.inner) == {NOT_APPLICABLE}


# -- duplicates ------------------------------------------------------------------


def test_a_duplicate_group_is_never_split():
    ids, strata = make_population(n=400)
    # Pair adjacent records into groups: 200 groups of 2.
    groups = [f"g{i // 2:04d}" for i in range(len(ids))]
    strata = [strata[(i // 2) * 2] for i in range(len(ids))]  # a pair shares its cause
    assignment = build_folds(ids, strata, groups=groups)

    placement: dict[str, tuple[bool, int]] = {}
    for row in assignment.rows:
        here = (row.holdout, row.outer)
        if row.group in placement:
            assert placement[row.group] == here, f"group {row.group} was split"
        placement[row.group] = here


def test_a_split_group_is_rejected_by_the_validator():
    ids, strata = make_population(n=100)
    assignment = build_folds(ids, strata, config=FoldConfig(holdout_fraction=0.0))
    rows = list(assignment.rows)
    # Force two records into one group while leaving them in different outer folds.
    other = next(i for i, r in enumerate(rows) if r.outer != rows[0].outer)
    from dataclasses import replace

    rows[other] = replace(rows[other], group=rows[0].group)
    broken = replace(assignment, rows=tuple(rows))
    with pytest.raises(FoldError, match="split across folds"):
        validate_folds(broken)


def test_a_mixed_stratum_group_takes_its_most_common_stratum():
    ids = [f"r{i}" for i in range(6)]
    strata = ["AIDS", "AIDS", "TB", "Malaria", "Malaria", "Malaria"]
    groups = ["g0", "g0", "g0", "g1", "g1", "g1"]
    assignment = build_folds(
        ids, strata, groups=groups, config=FoldConfig(n_outer=2, n_inner=2, holdout_fraction=0.0)
    )
    placement = {r.group: (r.holdout, r.outer) for r in assignment.rows}
    assert len(set(placement.values())) <= 2  # both groups placed, neither split


# -- stratification --------------------------------------------------------------


def test_causes_are_spread_evenly_across_outer_folds():
    ids, strata = make_population()
    assignment = build_folds(ids, strata)
    for _code, per_fold in assignment.stratum_counts().items():
        counts = [per_fold.get(o, 0) for o in range(assignment.config.n_outer)]
        assert max(counts) - min(counts) <= 1, f"stratification is uneven: {counts}"


def test_thin_strata_are_reported_rather_than_hidden():
    ids = [f"r{i}" for i in range(40)]
    strata = ["Common"] * 37 + ["VeryRare"] * 3
    assignment = build_folds(ids, strata, config=FoldConfig(holdout_fraction=0.0))
    thin = assignment.thin_strata()
    assert thin, "a cause with 3 records cannot reach 5 folds; that must be reported"
    rare_code = next(r.stratum_code for r in assignment.rows if r.record_id == "r39")
    assert rare_code in thin


def test_coverage_report_names_strata_only_when_they_are_public():
    ids, strata = make_population(n=200)
    public = build_folds(ids, strata, config=FoldConfig(public_strata=True))
    assert "AIDS" in coverage_report(public)

    private = build_folds(ids, strata, config=FoldConfig(public_strata=False))
    report = coverage_report(private)
    assert "AIDS" not in report
    assert "stratum 0" in report


# -- determinism and the hash ----------------------------------------------------


def test_the_same_seed_gives_the_same_scheme():
    ids, strata = make_population()
    first = build_folds(ids, strata, config=FoldConfig(seed=7))
    second = build_folds(ids, strata, config=FoldConfig(seed=7))
    assert first.hash == second.hash
    assert first.rows == second.rows


def test_a_different_seed_gives_a_different_scheme():
    ids, strata = make_population()
    assert (
        build_folds(ids, strata, config=FoldConfig(seed=7)).hash
        != build_folds(ids, strata, config=FoldConfig(seed=8)).hash
    )


def test_input_order_does_not_change_the_scheme():
    ids, strata = make_population(n=300)
    pairs = list(zip(ids, strata, strict=True))
    shuffled = list(reversed(pairs))
    a = build_folds([i for i, _ in pairs], [s for _, s in pairs])
    b = build_folds([i for i, _ in shuffled], [s for _, s in shuffled])
    assert {r.record_id: r.outer for r in a.rows} == {r.record_id: r.outer for r in b.rows}


def test_changing_a_knob_changes_the_hash():
    ids, strata = make_population()
    base = build_folds(ids, strata, config=FoldConfig(n_inner=5))
    other = build_folds(ids, strata, config=FoldConfig(n_inner=4))
    assert base.hash != other.hash


# -- the file ---------------------------------------------------------------------


def test_write_and_read_round_trip(tmp_path):
    ids, strata = make_population(n=300)
    assignment = build_folds(ids, strata, config=FoldConfig(public_strata=True))
    csv_path, meta_path = write_folds(assignment, tmp_path / "folds_v1.csv")

    assert csv_path.exists() and meta_path.exists()
    back = read_folds(csv_path)
    assert back.hash == assignment.hash
    assert back.rows == assignment.rows


def test_a_tampered_fold_file_is_caught(tmp_path):
    ids, strata = make_population(n=120)
    assignment = build_folds(ids, strata)
    csv_path, _ = write_folds(assignment, tmp_path / "folds_v1.csv")

    lines = csv_path.read_text().splitlines()
    fields = lines[1].split(",")
    fields[4] = "0" if fields[4] != "0" else "1"  # move one record to another outer fold
    lines[1] = ",".join(fields)
    csv_path.write_text("\n".join(lines) + "\n")

    with pytest.raises(FoldError, match="no longer comparable"):
        read_folds(csv_path)


def test_the_file_never_carries_a_cause_name(tmp_path):
    ids, strata = make_population(n=120)
    assignment = build_folds(ids, strata, config=FoldConfig(public_strata=False))
    csv_path, meta_path = write_folds(assignment, tmp_path / "folds_v1.csv")

    body = csv_path.read_text()
    for cause in CAUSES:
        assert cause not in body, "the fold CSV must never hold a cause name"
    meta = meta_path.read_text()
    assert "AIDS" not in meta
    assert "DATA_POLICY" in meta


def test_public_strata_writes_the_map(tmp_path):
    ids, strata = make_population(n=120)
    assignment = build_folds(ids, strata, config=FoldConfig(public_strata=True))
    _, meta_path = write_folds(assignment, tmp_path / "folds_v1.csv")
    assert "AIDS" in meta_path.read_text()


def test_reading_without_a_meta_file_is_refused(tmp_path):
    ids, strata = make_population(n=60)
    csv_path, meta_path = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    meta_path.unlink()
    with pytest.raises(FoldError, match="hash cannot be checked"):
        read_folds(csv_path)


# -- input validation --------------------------------------------------------------


def test_duplicate_record_ids_are_refused():
    with pytest.raises(FoldError, match="duplicate record ids"):
        build_folds(["a", "a", "b"], ["X", "X", "Y"])


def test_mismatched_lengths_are_refused():
    with pytest.raises(FoldError, match="record ids for"):
        build_folds(["a", "b"], ["X"])


def test_an_empty_population_is_refused():
    with pytest.raises(FoldError, match="no records"):
        build_folds([], [])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_outer": 1}, "n_outer"),
        ({"n_inner": 1}, "n_inner"),
        ({"holdout_fraction": 1.0}, "holdout_fraction"),
        ({"holdout_fraction": -0.1}, "holdout_fraction"),
    ],
)
def test_impossible_configurations_are_refused(kwargs, message):
    with pytest.raises(FoldError, match=message):
        FoldConfig(**kwargs)


def test_asking_for_a_fold_that_does_not_exist_is_refused():
    ids, strata = make_population(n=60)
    assignment = build_folds(ids, strata)
    with pytest.raises(FoldError, match="outer fold 9"):
        assignment.outer_test(9)
    with pytest.raises(FoldError, match="inner fold 9"):
        assignment.inner_test(0, 9)
