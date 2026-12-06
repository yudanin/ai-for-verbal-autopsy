"""Fold construction: the artifact that makes A6 - A3 a paired difference.

The invariants here are the ones no metric would catch if they were violated. A near-
duplicate split across the fold boundary raises every arm's score and looks like success.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from va.folds import (
    META_KEYS,
    NOT_APPLICABLE,
    FoldConfig,
    FoldError,
    build_folds,
    coverage_report,
    fold_file_commit_problem,
    read_folds,
    validate_folds,
    write_folds,
)

#: A label space on the allow-list, so public_strata=True is accepted.
PUBLIC = "phmrc_adult_gs34"

#: Causes of the PUBLIC label space, so a scheme may declare it; the last two are rare.
CAUSES = ["AIDS", "Malaria", "TB", "Stroke", "Pneumonia", "Epilepsy", "Drowning"]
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
    # 6 groups, so 2 outer x 2 inner folds are all fillable; a smaller population is not a
    # valid scheme and validate_folds now says so.
    ids = [f"r{i}" for i in range(18)]
    strata = ["AIDS", "AIDS", "TB"] + ["Malaria"] * 15
    groups = ["g0", "g0", "g0"] + [f"g{1 + i // 3}" for i in range(15)]
    assignment = build_folds(
        ids, strata, groups=groups, config=FoldConfig(n_outer=2, n_inner=2, holdout_fraction=0.0)
    )
    placement = {r.group: (r.holdout, r.outer) for r in assignment.rows}
    assert len(placement) == 6  # every group placed exactly once
    assert assignment.mixed_groups == ("g0",)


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
    public = build_folds(ids, strata, config=FoldConfig(public_strata=True, label_space=PUBLIC))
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
    assert a.hash == b.hash  # rows are hashed in sorted record-id order


def test_changing_a_knob_changes_the_hash():
    ids, strata = make_population()
    base = build_folds(ids, strata, config=FoldConfig(n_inner=5))
    other = build_folds(ids, strata, config=FoldConfig(n_inner=4))
    assert base.hash != other.hash


# -- the file ---------------------------------------------------------------------


def test_write_and_read_round_trip(tmp_path):
    ids, strata = make_population(n=300)
    assignment = build_folds(ids, strata, config=FoldConfig(public_strata=True, label_space=PUBLIC))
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
    assignment = build_folds(ids, strata, config=FoldConfig(public_strata=True, label_space=PUBLIC))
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
        ({"n_outer": 5.0}, "n_outer must be an integer"),
        ({"n_inner": True}, "n_inner must be an integer"),
        ({"seed": -1}, "seed must be non-negative"),
        ({"holdout_fraction": "0.2"}, "holdout_fraction must be a number"),
        ({"public_strata": "yes"}, "public_strata must be true or false"),
        ({"label_space": 3}, "label_space must be"),
        ({"public_strata": True}, "public label space"),
        ({"public_strata": True, "label_space": "private_study35"}, "public label space"),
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


# -- inner-fold invariants ---------------------------------------------------------


def _rebuild(assignment, index, **changes):
    from dataclasses import replace

    rows = list(assignment.rows)
    rows[index] = replace(rows[index], **changes)
    return replace(assignment, rows=tuple(rows))


def test_a_group_split_across_inner_folds_is_rejected():
    """Outer-only group checking would let a twin sit in inner-train and inner-test."""
    ids, strata = make_population(n=200)
    groups = [f"g{i // 2:03d}" for i in range(len(ids))]
    strata = [strata[(i // 2) * 2] for i in range(len(ids))]
    assignment = build_folds(ids, strata, groups=groups)

    first = next(i for i, r in enumerate(assignment.rows) if not r.holdout)
    twin = next(
        i
        for i, r in enumerate(assignment.rows)
        if r.group == assignment.rows[first].group and i != first
    )
    inner = list(assignment.rows[twin].inner)
    other = next(o for o in range(assignment.config.n_outer) if inner[o] != NOT_APPLICABLE)
    inner[other] = (inner[other] + 1) % assignment.config.n_inner
    broken = _rebuild(assignment, twin, inner=tuple(inner))

    with pytest.raises(FoldError, match="split across folds"):
        validate_folds(broken)


def test_a_training_record_with_no_inner_assignment_is_rejected():
    ids, strata = make_population(n=120)
    assignment = build_folds(ids, strata)
    row = next(i for i, r in enumerate(assignment.rows) if not r.holdout)
    inner = list(assignment.rows[row].inner)
    other = next(o for o in range(assignment.config.n_outer) if inner[o] != NOT_APPLICABLE)
    inner[other] = NOT_APPLICABLE
    with pytest.raises(FoldError, match="outside 0.."):
        validate_folds(_rebuild(assignment, row, inner=tuple(inner)))


def test_an_out_of_range_inner_fold_is_rejected():
    ids, strata = make_population(n=120)
    assignment = build_folds(ids, strata)
    row = next(i for i, r in enumerate(assignment.rows) if not r.holdout)
    inner = list(assignment.rows[row].inner)
    other = next(o for o in range(assignment.config.n_outer) if inner[o] != NOT_APPLICABLE)
    inner[other] = 99
    with pytest.raises(FoldError, match="inner fold 99"):
        validate_folds(_rebuild(assignment, row, inner=tuple(inner)))


def test_a_holdout_row_carrying_inner_assignments_is_rejected():
    ids, strata = make_population(n=120)
    assignment = build_folds(ids, strata)
    row = next(i for i, r in enumerate(assignment.rows) if r.holdout)
    inner = list(assignment.rows[row].inner)
    inner[0] = 0
    with pytest.raises(FoldError, match="takes no part in the inner loop"):
        validate_folds(_rebuild(assignment, row, inner=tuple(inner)))


# -- hash coverage and mixed groups -------------------------------------------------


def test_the_hash_covers_the_stratum_name_map():
    from dataclasses import replace

    ids, strata = make_population(n=120)
    assignment = build_folds(ids, strata, config=FoldConfig(public_strata=True, label_space=PUBLIC))
    renamed = replace(assignment, stratum_names=("ZZZ",) + assignment.stratum_names[1:])
    assert renamed.hash != assignment.hash


def test_mixed_stratum_groups_are_recorded_and_reported():
    ids = [f"r{i}" for i in range(12)]
    strata = ["AIDS", "AIDS", "TB"] + ["Malaria"] * 9
    groups = ["g0", "g0", "g0"] + [f"g{i}" for i in range(1, 10)]
    assignment = build_folds(
        ids, strata, groups=groups, config=FoldConfig(n_outer=2, n_inner=2, holdout_fraction=0.0)
    )
    assert assignment.mixed_groups == ("g0",)
    assert "placed by majority" in coverage_report(assignment)


def test_a_mixed_group_tie_break_does_not_depend_on_input_order():
    """`Counter.most_common` breaks ties by insertion order — the caller's record order,
    which is the one thing `_shuffled` sorts to keep out of the result. A tied group must
    land in the same stratum bucket, and so the same fold, either way round."""
    ids = [f"r{i}" for i in range(20)]
    groups = ["g0", "g0"] + [f"g{i}" for i in range(1, 19)]
    filler = ["Alpha"] * 9 + ["Beta"] * 9
    config = FoldConfig(n_outer=2, n_inner=2, holdout_fraction=0.0)

    forward = build_folds(ids, ["Alpha", "Beta", *filler], groups=groups, config=config)
    backward = build_folds(ids, ["Beta", "Alpha", *filler], groups=groups, config=config)

    placement = lambda a: {r.group: r.outer for r in a.rows}  # noqa: E731
    assert placement(forward) == placement(backward)
    assert forward.mixed_groups == ("g0",) == backward.mixed_groups


# -- malformed files ----------------------------------------------------------------


def test_a_missing_column_raises_a_fold_error_not_a_key_error(tmp_path):
    ids, strata = make_population(n=60)
    csv_path, _ = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    lines = csv_path.read_text().splitlines()
    lines[0] = lines[0].replace("stratum_code", "stratum")
    csv_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(FoldError, match="missing column"):
        read_folds(csv_path)


def test_a_non_numeric_fold_value_raises_a_fold_error(tmp_path):
    ids, strata = make_population(n=60)
    csv_path, _ = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    lines = csv_path.read_text().splitlines()
    fields = lines[1].split(",")
    fields[2] = "not-a-number"
    lines[1] = ",".join(fields)
    csv_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(FoldError, match="line 2"):
        read_folds(csv_path)


# -- schemes the data cannot support ------------------------------------------------


def test_an_empty_outer_fold_is_refused():
    """An empty fold is not a small fold: a CV loop over it scores nothing and still
    reports a number."""
    with pytest.raises(FoldError, match="outer fold"):
        build_folds(
            [f"r{i}" for i in range(3)],
            ["A"] * 3,
            config=FoldConfig(n_outer=5, n_inner=2, holdout_fraction=0.0),
        )


def test_an_empty_inner_fold_is_refused():
    with pytest.raises(FoldError, match="inner fold"):
        build_folds(
            [f"r{i}" for i in range(4)],
            ["A"] * 4,
            config=FoldConfig(n_outer=2, n_inner=5, holdout_fraction=0.0),
        )


def test_the_continuous_deal_balances_fold_sizes_exactly():
    """Groups are dealt across strata without restarting, so sizes differ by at most one."""
    ids, strata = make_population(n=876)
    assignment = build_folds(ids, strata, config=FoldConfig(holdout_fraction=0.0))
    sizes = [len(assignment.outer_test(o)) for o in range(assignment.config.n_outer)]
    # One group per record here, so balance in groups is balance in records.
    assert max(sizes) - min(sizes) <= 1


def test_one_group_per_stratum_still_fills_every_fold():
    """A per-stratum random offset could put two strata in the same fold and leave one
    empty. A continuous deal cannot."""
    ids = [f"r{i}" for i in range(10)]
    strata = [f"cause{i}" for i in range(10)]
    assignment = build_folds(
        ids, strata, config=FoldConfig(n_outer=5, n_inner=2, holdout_fraction=0.0)
    )
    assert all(assignment.outer_test(o) for o in range(5))


# -- the meta file ------------------------------------------------------------------


@pytest.mark.parametrize(
    "line, shown",
    [("version: 3", "fold-file version 3,"), ("version: '2'", "fold-file version '2',")],
    ids=["a future version", "a version written as a string"],
)
def test_a_fold_file_of_another_version_is_refused(tmp_path, line, shown):
    """The message shows the version as read, so a string '2' does not read as version 2."""
    ids, strata = make_population(n=120)
    csv_path, meta_path = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    meta_path.write_text(meta_path.read_text().replace("version: 2", line))
    with pytest.raises(FoldError, match=shown):
        read_folds(csv_path)


def test_an_unreadable_meta_config_raises_a_fold_error(tmp_path):
    ids, strata = make_population(n=120)
    csv_path, meta_path = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    meta_path.write_text(meta_path.read_text().replace("n_outer:", "n_outers:"))
    with pytest.raises(FoldError, match="unreadable config block"):
        read_folds(csv_path)


def test_a_meta_missing_its_hash_raises_a_fold_error(tmp_path):
    ids, strata = make_population(n=120)
    csv_path, meta_path = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    kept = [ln for ln in meta_path.read_text().splitlines() if not ln.startswith("hash:")]
    meta_path.write_text("\n".join(kept) + "\n")
    with pytest.raises(FoldError, match="missing 'hash'"):
        read_folds(csv_path)


def test_write_folds_refuses_to_overwrite_a_scheme(tmp_path):
    """'Generated once' is enforced, not just documented: replacing a fold file already
    cited by a card would silently break every paired comparison made against it."""
    ids, strata = make_population(n=120)
    target = tmp_path / "folds_v1.csv"
    write_folds(build_folds(ids, strata, config=FoldConfig(seed=1)), target)

    with pytest.raises(FoldError, match="generated once"):
        write_folds(build_folds(ids, strata, config=FoldConfig(seed=2)), target)

    # Deliberate replacement stays possible, and a new version is the ordinary path.
    write_folds(build_folds(ids, strata, config=FoldConfig(seed=2)), target, overwrite=True)
    write_folds(build_folds(ids, strata, config=FoldConfig(seed=3)), tmp_path / "folds_v2.csv")


# -- documented defaults and the allow-list ------------------------------------------


def test_the_defaults_are_the_documented_ones():
    """HARNESS.md §2-§3: 5 outer folds, 5 inner folds per outer fold, a 20% holdout. A changed
    default is a changed scheme."""
    config = FoldConfig()
    assert config.n_outer == 5
    assert config.n_inner == 5
    assert config.holdout_fraction == 0.2
    assert config.public_strata is False
    assert config.label_space is None


def test_the_label_space_is_written_to_the_meta_file(tmp_path):
    """The data guard reads it there to decide whether the file may be committed."""
    ids, strata = make_population(n=120)
    config = FoldConfig(label_space=PUBLIC)
    _, meta_path = write_folds(build_folds(ids, strata, config=config), tmp_path / "folds_v1.csv")
    assert yaml.safe_load(meta_path.read_text())["config"]["label_space"] == PUBLIC


def test_the_hash_covers_mixed_groups(tmp_path):
    from dataclasses import replace

    ids, strata = make_population(n=120)
    assignment = build_folds(ids, strata)
    assert replace(assignment, mixed_groups=("invented",)).hash != assignment.hash

    csv_path, meta_path = write_folds(assignment, tmp_path / "folds_v1.csv")
    text = meta_path.read_text()
    assert "mixed_groups: []" in text
    meta_path.write_text(text.replace("mixed_groups: []", "mixed_groups:\n- invented"))
    with pytest.raises(FoldError, match="no longer comparable"):
        read_folds(csv_path)


def test_reading_and_writing_a_file_both_validate_the_scheme(tmp_path, monkeypatch):
    """write_folds refuses an invalid scheme, and read_folds re-checks one written anyway (by
    an older version of this code, say): a matching hash does not make a scheme valid."""
    from va import folds as folds_module

    ids, strata = make_population(n=120)
    assignment = build_folds(ids, strata)
    row = next(i for i, r in enumerate(assignment.rows) if r.holdout)
    broken = _rebuild(assignment, row, outer=0)
    with pytest.raises(FoldError, match="also carries an outer fold"):
        write_folds(broken, tmp_path / "refused.csv")

    with monkeypatch.context() as patch:
        patch.setattr(folds_module, "validate_folds", lambda a: a)
        csv_path, _ = write_folds(broken, tmp_path / "folds_v1.csv")
    with pytest.raises(FoldError, match="also carries an outer fold"):
        read_folds(csv_path)


def test_causes_missing_from_the_holdout_are_reported(tmp_path):
    """A cause with one or two records gets no holdout record; say so rather than let a
    holdout rate turn out undefined later."""
    ids = [f"r{i:03d}" for i in range(102)]
    strata = ["Common"] * 100 + ["Rare"] * 2
    assignment = build_folds(ids, strata)
    rare = next(r.stratum_code for r in assignment.rows if r.record_id == "r101")

    assert assignment.strata_missing_from_holdout() == [rare]
    assert "no record in the holdout" in coverage_report(assignment)
    _, meta_path = write_folds(assignment, tmp_path / "folds_v1.csv")
    assert yaml.safe_load(meta_path.read_text())["holdout_missing_strata"] == [rare]

    no_holdout = build_folds(ids, strata, config=FoldConfig(holdout_fraction=0.0))
    assert no_holdout.strata_missing_from_holdout() == []


def _replace_in(path, old, new):
    text = path.read_text()
    assert old in text, f"{old!r} not in {path.name}"
    path.write_text(text.replace(old, new))


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda csv, meta: _replace_in(meta, "n_outer: 5", "n_outer: 5.0"), "must be an integer"),
        (lambda csv, meta: meta.write_text("config: [unclosed\n"), "cannot read"),
        (lambda csv, meta: meta.write_bytes(b"version: 1\nhash: \xff\n"), "cannot read"),
        (lambda csv, meta: meta.write_text(meta.read_text() + "hash: abc\n"), "repeated key"),
        (lambda csv, meta: meta.write_text(meta.read_text() + "? [x, y]\n: 1\n"), "cannot read"),
        (lambda csv, meta: csv.unlink(), "cannot read"),
        (lambda csv, meta: csv.write_bytes(csv.read_bytes() + b"\xff\xfe\n"), "cannot read"),
        (
            lambda csv, meta: _replace_in(meta, "public_strata: false", "public_strata: maybe"),
            "public_strata must be true or false",
        ),
    ],
)
def test_a_damaged_fold_file_raises_a_fold_error(tmp_path, damage, message):
    """Every kind of damage surfaces as FoldError, so `va folds show` never prints a traceback."""
    ids, strata = make_population(n=120)
    csv_path, meta_path = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    damage(csv_path, meta_path)
    with pytest.raises(FoldError, match=message):
        read_folds(csv_path)


def test_a_holdout_flag_other_than_0_or_1_is_refused(tmp_path):
    ids, strata = make_population(n=60)
    csv_path, _ = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    lines = csv_path.read_text().splitlines()
    fields = lines[1].split(",")
    fields[3] = "2"
    lines[1] = ",".join(fields)
    csv_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(FoldError, match="holdout must be 0 or 1"):
        read_folds(csv_path)


def test_the_hash_covers_the_label_space_and_public_strata():
    from dataclasses import replace

    ids, strata = make_population(n=120)
    public = build_folds(ids, strata, config=FoldConfig(public_strata=True, label_space=PUBLIC))
    declared_only = replace(public, config=replace(public.config, public_strata=False))
    undeclared = replace(declared_only, config=replace(declared_only.config, label_space=None))
    assert len({public.hash, declared_only.hash, undeclared.hash}) == 3


def test_the_coverage_report_shows_each_stratum_holdout_count():
    ids, strata = make_population(n=300)
    assignment = build_folds(ids, strata)
    lines = coverage_report(assignment).splitlines()
    assert lines[1].split()[-1] == "holdout"
    held = assignment.holdout_counts()
    codes = {r.stratum_code for r in assignment.rows}
    for code in codes:
        row = next(line for line in lines if line.startswith(f"stratum {code} "))
        assert row.split()[-1] == str(held.get(code, 0))


def test_build_folds_refuses_strata_outside_the_declared_label_space():
    """The guard trusts the declared label space, so the strata must really be its causes."""
    ids = [f"r{i}" for i in range(40)]
    with pytest.raises(FoldError, match="not causes of label space"):
        build_folds(ids, ["AIDS"] * 20 + ["Rare1"] * 20, config=FoldConfig(label_space=PUBLIC))
    with pytest.raises(FoldError, match="cannot be loaded"):
        build_folds(ids, ["AIDS"] * 40, config=FoldConfig(label_space="no_such_space"))


def test_a_stratum_code_outside_the_name_map_is_refused(tmp_path):
    from dataclasses import replace

    ids, strata = make_population(n=120)
    config = FoldConfig(public_strata=True, label_space=PUBLIC)
    assignment = build_folds(ids, strata, config=config)
    # One name short: the highest code, exactly len(names), has no entry.
    truncated = replace(assignment, stratum_names=assignment.stratum_names[:-1])
    n_names = len(truncated.stratum_names)
    assert max(r.stratum_code for r in truncated.rows) == n_names
    with pytest.raises(FoldError, match=f"no entry in the {n_names}-name stratum map"):
        validate_folds(truncated)
    with pytest.raises(FoldError, match="stratum map"):
        write_folds(truncated, tmp_path / "folds_v1.csv")


def test_a_negative_stratum_code_is_refused():
    ids, strata = make_population(n=120)
    with pytest.raises(FoldError, match="negative stratum code"):
        validate_folds(_rebuild(build_folds(ids, strata), 0, stratum_code=-1))


def test_stratum_names_outside_the_declared_label_space_are_refused_on_write(tmp_path):
    """The guard trusts the declared label space, so a scheme assembled or edited without
    build_folds must not be written with foreign names either."""
    from dataclasses import replace

    ids, strata = make_population(n=120)
    config = FoldConfig(public_strata=True, label_space=PUBLIC)
    assignment = build_folds(ids, strata, config=config)
    foreign = tuple(f"private_cause_{i}" for i in range(len(assignment.stratum_names)))
    with pytest.raises(FoldError, match="not causes of label space"):
        write_folds(replace(assignment, stratum_names=foreign), tmp_path / "folds_v1.csv")


def test_a_fold_csv_with_an_extra_column_is_refused(tmp_path):
    ids, strata = make_population(n=60)
    csv_path, _ = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    lines = csv_path.read_text().splitlines()
    lines = [lines[0] + ",narrative"] + [line + ",cough for months" for line in lines[1:]]
    csv_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(FoldError, match="never has"):
        read_folds(csv_path)


def test_a_malformed_label_space_file_raises_a_fold_error(tmp_path, monkeypatch):
    from va import labels

    (tmp_path / "broken.yaml").write_text("id: broken\ncauses: [unclosed\n")
    monkeypatch.setattr(labels, "LABEL_SPACE_DIR", tmp_path)
    labels.get_label_space.cache_clear()
    try:
        with pytest.raises(FoldError, match="cannot be loaded"):
            build_folds(
                [f"r{i}" for i in range(40)], ["AIDS"] * 40, config=FoldConfig(label_space="broken")
            )
    finally:
        labels.get_label_space.cache_clear()


@pytest.mark.parametrize(
    "key, value",
    [
        ("n_records", 999),
        ("n_holdout", 999),
        ("thin_strata", {"0": [1]}),
        ("holdout_missing_strata", [0]),
    ],
)
def test_an_edited_meta_count_is_refused(tmp_path, key, value):
    """These counts are not hashed, so reading re-derives them and refuses an edited meta."""
    ids, strata = make_population(n=120)
    csv_path, meta_path = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    meta = yaml.safe_load(meta_path.read_text())
    assert meta[key] != value
    meta[key] = value
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False))
    with pytest.raises(FoldError, match="do not match"):
        read_folds(csv_path)


@pytest.mark.parametrize(
    "damage",
    [lambda line: line + ",cough for three months", lambda line: line.rsplit(",", 1)[0]],
    ids=["an extra unnamed cell", "a missing cell"],
)
def test_a_fold_csv_row_with_extra_or_missing_cells_is_refused(tmp_path, damage):
    """DictReader keeps surplus cells under None, where nothing reads them, and the hash still
    matches. The data guard refuses such a row, so reading must too."""
    ids, strata = make_population(n=60)
    csv_path, _ = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    lines = csv_path.read_text().splitlines()
    lines[1] = damage(lines[1])
    csv_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(FoldError, match="one cell per column"):
        read_folds(csv_path)


@pytest.mark.parametrize(
    "rename",
    [
        lambda header: header + ",group",
        lambda header: header.replace("holdout,outer", "outer,holdout"),
    ],
    ids=["a repeated column", "reordered columns"],
)
def test_a_fold_csv_header_must_be_the_exact_column_list(tmp_path, rename):
    """The same rule as the data guard: each column once, in write_folds' order."""
    ids, strata = make_population(n=60)
    csv_path, _ = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    lines = csv_path.read_text().splitlines()
    lines[0] = rename(lines[0])
    csv_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(FoldError, match="once, in that order"):
        read_folds(csv_path)


def test_a_meta_key_write_folds_never_writes_is_refused(tmp_path):
    ids, strata = make_population(n=60)
    csv_path, meta_path = write_folds(build_folds(ids, strata), tmp_path / "folds_v1.csv")
    meta = yaml.safe_load(meta_path.read_text())
    meta["notes"] = ["partner-1: Tuberculosis, 34 y"]
    meta_path.write_text(yaml.safe_dump(meta, sort_keys=False))
    with pytest.raises(FoldError, match="never writes"):
        read_folds(csv_path)


def test_write_folds_writes_exactly_the_meta_keys(tmp_path):
    """META_KEYS is all read_folds and the data guard accept, so it must be what write_folds
    writes, with the stratum names written and withheld."""
    ids, strata = make_population(n=60)
    written = set()
    for version, public in enumerate((True, False), start=1):
        config = FoldConfig(public_strata=public, label_space=PUBLIC)
        path = tmp_path / f"folds_v{version}.csv"
        _, meta_path = write_folds(build_folds(ids, strata, config=config), path)
        written |= set(yaml.safe_load(meta_path.read_text()))
    assert written == META_KEYS


@pytest.mark.parametrize(
    "reorder",
    [lambda names: tuple(reversed(names)), lambda names: (names[0],) * len(names)],
    ids=["reversed", "repeated"],
)
def test_stratum_names_must_be_distinct_and_sorted(tmp_path, reorder):
    """A stratum code is a position in the sorted list of distinct names, so any other list
    would write a wrong code-to-cause map into a public meta file."""
    from dataclasses import replace

    ids, strata = make_population(n=120)
    config = FoldConfig(public_strata=True, label_space=PUBLIC)
    assignment = build_folds(ids, strata, config=config)
    damaged = replace(assignment, stratum_names=reorder(assignment.stratum_names))
    with pytest.raises(FoldError, match="distinct and sorted"):
        validate_folds(damaged)
    with pytest.raises(FoldError, match="distinct and sorted"):
        write_folds(damaged, tmp_path / "folds_v1.csv")


def test_reading_a_scheme_whose_label_space_cannot_be_parsed_raises_a_fold_error(
    tmp_path, monkeypatch
):
    """build_folds has its own check; read_folds relies on validate_folds, so pin that path
    too, or `va folds show` ends in a traceback."""
    from va import labels

    ids, strata = make_population(n=120)
    config = FoldConfig(public_strata=True, label_space=PUBLIC)
    csv_path, _ = write_folds(build_folds(ids, strata, config=config), tmp_path / "folds_v1.csv")
    spaces = tmp_path / "spaces"
    spaces.mkdir()
    (spaces / f"{PUBLIC}.yaml").write_text(f"id: {PUBLIC}\ncauses: [unclosed\n")
    monkeypatch.setattr(labels, "LABEL_SPACE_DIR", spaces)
    labels.get_label_space.cache_clear()
    try:
        with pytest.raises(FoldError, match="cannot be loaded"):
            read_folds(csv_path)
    finally:
        labels.get_label_space.cache_clear()


def test_every_stratum_name_must_be_used_by_a_record(tmp_path):
    """build_folds names only the causes that occur. A sorted list with one more cause moves
    every later code onto the wrong cause, so a public meta file would map records wrongly."""
    from dataclasses import replace

    ids, strata = make_population(n=120)
    config = FoldConfig(public_strata=True, label_space=PUBLIC)
    assignment = build_folds(ids, strata, config=config)
    padded = tuple(sorted((*assignment.stratum_names, "Acute Myocardial Infarction")))
    damaged = replace(assignment, stratum_names=padded)
    with pytest.raises(FoldError, match="used by no record"):
        validate_folds(damaged)
    with pytest.raises(FoldError, match="used by no record"):
        write_folds(damaged, tmp_path / "folds_v1.csv")


def _fold_file_problems(directory):
    """Why each fold file in ``directory`` may not stay in the repository, read as PyYAML reads
    it. The data guard's line parser cannot follow a quoted meta value that spans lines."""
    return [
        f"{csv_path.name}: {problem}"
        for csv_path in sorted(directory.glob("*.csv"))
        if (problem := fold_file_commit_problem(csv_path))
    ]


def test_every_fold_file_in_the_repository_reads_back_as_public():
    """DATA_POLICY.md: CI runs this, so a fold file that gets past the guard's line parser still
    fails the build. CI runs after a push, so a failure here means the file has reached GitHub."""
    from pathlib import Path

    folds = Path(__file__).resolve().parents[1] / "data" / "folds"
    assert folds.is_dir(), f"{folds} is missing, so this test would check nothing"
    assert _fold_file_problems(folds) == []


def test_the_repository_fold_file_check_refuses_private_and_unreadable_files(tmp_path):
    ids, strata = make_population(n=120)
    config = FoldConfig(public_strata=True, label_space=PUBLIC)
    write_folds(build_folds(ids, strata, config=config), tmp_path / "folds_v1.csv")
    assert _fold_file_problems(tmp_path) == []

    write_folds(build_folds(ids, strata), tmp_path / "folds_v2.csv")  # declares no label space
    _, meta_path = write_folds(build_folds(ids, strata, config=config), tmp_path / "folds_v3.csv")
    meta_path.write_text(meta_path.read_text() + "hash: abc\n")  # PyYAML alone keeps the last
    problems = _fold_file_problems(tmp_path)
    assert [problem.split(":")[0] for problem in problems] == ["folds_v2.csv", "folds_v3.csv"]
    assert "not public" in problems[0] and "read_folds refuses it" in problems[1]


def test_the_fold_hash_of_a_fixed_scheme_is_pinned():
    """A cited hash must mean the same scheme for good. The scheme is written out row by row, so
    only a change to the hash payload moves this value. Such a change needs a new
    FOLD_FILE_VERSION, so an older file is refused by its version instead of being reported as
    changed (HARNESS.md §3). A change to where build_folds places records needs no new version:
    files already written still read back."""
    from va.folds import FOLD_FILE_VERSION, FoldAssignment, Row

    na = NOT_APPLICABLE
    # record, group, stratum code (AIDS, Malaria, TB), outer fold, inner folds; g0 is mixed
    table = [
        ("r0", "g0", 0, 0, (na, 0)),
        ("r1", "g0", 2, 0, (na, 0)),
        ("r2", "g2", 1, 1, (1, na)),
        ("r3", "g3", 0, 1, (1, na)),
        ("r4", "g4", 2, 0, (na, 1)),
        ("r5", "g5", 1, 0, (na, 1)),
        ("r6", "g6", 0, 1, (0, na)),
        ("r7", "g7", 2, 1, (1, na)),
        ("r8", "g8", 1, 1, (0, na)),
        ("r9", "g9", 0, 0, (na, 1)),
        ("r10", "g10", 2, 1, (0, na)),
        ("r11", "g11", 1, 0, (na, 0)),
    ]
    assignment = FoldAssignment(
        rows=tuple(Row(r, g, code, False, outer, inner) for r, g, code, outer, inner in table),
        config=FoldConfig(
            n_outer=2,
            n_inner=2,
            holdout_fraction=0.0,
            seed=0,
            public_strata=True,
            label_space=PUBLIC,
        ),
        stratum_names=("AIDS", "Malaria", "TB"),
        mixed_groups=("g0",),
    )
    validate_folds(assignment)  # a scheme the reader accepts, not only a hash input
    assert FOLD_FILE_VERSION == 2
    assert assignment.hash == "812850d40af8cabf"


@pytest.mark.parametrize(
    "mixed",
    [("g1", "g0"), ("g0", "g1", "g2"), ("g1",), ("g0", "g0", "g1")],
    ids=["reversed", "a group that is not mixed", "a mixed group left out", "a repeated entry"],
)
def test_mixed_groups_must_be_exactly_the_groups_with_several_strata(mixed):
    """Like the stratum names, the mixed-group list is written to the meta file and hashed, so it
    must be the one list the rows imply: sorted, and only the groups whose records disagree."""
    from dataclasses import replace

    ids = [f"r{i}" for i in range(18)]
    strata = ["AIDS", "AIDS", "TB", "Malaria", "Malaria", "TB"] + ["Malaria"] * 12
    groups = ["g0"] * 3 + ["g1"] * 3 + [f"g{2 + i // 3}" for i in range(12)]
    config = FoldConfig(n_outer=2, n_inner=2, holdout_fraction=0.0)
    assignment = build_folds(ids, strata, groups=groups, config=config)
    assert assignment.mixed_groups == ("g0", "g1")
    with pytest.raises(FoldError, match="mixed_groups"):
        validate_folds(replace(assignment, mixed_groups=mixed))


def test_a_mixed_group_in_the_holdout_must_be_listed_too():
    """build_folds lists mixed groups over every record, the holdout included, and so does the
    check: a data-quality problem in the holdout is still one. The seed is searched for, so the
    test does not depend on where build_folds places records."""
    from dataclasses import replace

    ids = [f"r{i:02d}" for i in range(40)]
    strata = ["Malaria", "TB"] + ["Malaria"] * 19 + ["Stroke"] * 19
    groups = ["mix", "mix"] + [f"s{i:02d}" for i in range(38)]
    for seed in range(50):
        config = FoldConfig(n_outer=2, n_inner=2, holdout_fraction=0.5, seed=seed)
        assignment = build_folds(ids, strata, groups=groups, config=config)
        if "r00" in assignment.holdout_ids:
            break
    else:
        pytest.fail("no seed put the mixed group in the holdout")
    assert assignment.mixed_groups == ("mix",)
    with pytest.raises(FoldError, match="mixed_groups"):
        validate_folds(replace(assignment, mixed_groups=()))
