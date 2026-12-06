"""Stage 2 of the format twin: WHO 2012 indicators that InterVA-4 would not need to clean."""

from __future__ import annotations

import pytest

from synth_fakes import NAMES, fake_probbase
from va.synth.indicators import (
    ABSENT,
    DEMOGRAPHIC,
    MISSING,
    PRESENT,
    Crosswalk,
    IndicatorError,
    clean,
    decode,
    demographic_values,
    draw_indicators,
    load_crosswalk,
)
from va.synth.skeleton import SkeletonRecord, build_skeleton
from va.synth.study_shape import load_study_shape

FAKE = fake_probbase()
FAKE_CROSSWALK = Crosswalk(
    causes={"Fever cause": ("B_ONE",), "Injury cause": ("B_TWO",), "Silent cause": ("B_NONE",)},
    excluded={},
    hiv="h",
    malaria="h",
    verified=False,
)


def record(rid, cause, *, age=40, sex="female"):
    return SkeletonRecord(rid, "site_a", 2015, sex, age, "30-49", True, cause, cause)


# -- demographics -----------------------------------------------------------------


@pytest.mark.parametrize(
    "age, sex, expected_on",
    [
        (17, "female", {"adult", "female", "magegp1"}),
        (20, "female", {"adult", "female", "magegp2"}),
        (40, "female", {"adult", "female", "magegp3"}),
        (55, "male", {"midage", "male"}),
        (70, "female", {"elder", "female"}),
    ],
)
def test_demographic_indicators_follow_age_and_sex(age, sex, expected_on):
    values = demographic_values(age, sex)
    assert {k for k, v in values.items() if v} == expected_on
    assert set(values) == DEMOGRAPHIC


def test_children_and_unknown_sex_are_refused():
    with pytest.raises(IndicatorError, match="below the study's minimum"):
        demographic_values(14, "male")
    with pytest.raises(IndicatorError, match="sex must be"):
        demographic_values(30, "other")


# -- InterVA-4's skip rules ----------------------------------------------------------


def test_dont_ask_clears_and_ask_if_sets():
    values = dict.fromkeys(NAMES, 0) | {"ac_fever": 1, "ch_fever": 1, "traffic": 1}
    cleaned = clean(values, FAKE)
    # ac_fever comes first: ch_fever is present and is its "don't ask", so ac_fever clears.
    assert (cleaned["ac_fever"], cleaned["ch_fever"], cleaned["fever"]) == (0, 1, 1)
    assert cleaned["injury"] == 1  # "ask if" of traffic


def test_cleaning_is_a_fixed_point():
    values = dict.fromkeys(NAMES, 0) | {"ac_fever": 1, "traffic": 1, "adult": 1, "born_early": 1}
    once = clean(values, FAKE)
    assert clean(once, FAKE) == once
    assert once["born_early"] == 0  # birth items clear for adults


# -- drawing --------------------------------------------------------------------------


def test_draws_are_coded_the_way_openva_expects_and_demographics_are_set():
    records = [record(f"R{i}", "Fever cause") for i in range(50)]
    drawn = draw_indicators(records, FAKE, FAKE_CROSSWALK, seed=3, missing_rate=0.2)
    for rec in drawn:
        assert len(rec.values) == len(NAMES)
        assert set(rec.values) <= {PRESENT, ABSENT, MISSING}
        values = decode(rec.values, FAKE)
        assert values["adult"] == 1 and values["female"] == 1 and values["magegp3"] == 1
        assert values["born_early"] == 0
        demographic_positions = [i for i, n in enumerate(NAMES) if n in DEMOGRAPHIC]
        assert all(rec.values[i] != MISSING for i in demographic_positions)
        assert clean(values, FAKE) == values


def test_missing_is_only_ever_applied_to_absent_values():
    records = [record(f"R{i}", "Fever cause") for i in range(50)]
    none_missing = draw_indicators(records, FAKE, FAKE_CROSSWALK, seed=9, missing_rate=0.0)
    some_missing = draw_indicators(records, FAKE, FAKE_CROSSWALK, seed=9, missing_rate=0.5)
    assert not any(MISSING in r.values for r in none_missing)
    for a, b in zip(none_missing, some_missing, strict=True):
        # Present values are identical; only absent ones may have become missing.
        assert [v == PRESENT for v in a.values] == [v == PRESENT for v in b.values]


def test_the_same_seed_gives_the_same_indicators():
    records = [record(f"R{i}", c) for i, c in enumerate(["Fever cause", "Injury cause"] * 10)]
    assert draw_indicators(records, FAKE, FAKE_CROSSWALK, seed=5) == draw_indicators(
        records, FAKE, FAKE_CROSSWALK, seed=5
    )


def test_a_cause_with_no_possible_symptom_is_redrawn_up_to_the_limit():
    drawn = draw_indicators(
        [record("R1", "Silent cause")], FAKE, FAKE_CROSSWALK, seed=1, max_redraws=4
    )
    assert drawn[0].redraws == 4


def test_an_impossible_missing_rate_is_refused():
    with pytest.raises(IndicatorError, match="missing_rate"):
        draw_indicators(
            [record("R1", "Fever cause")], FAKE, FAKE_CROSSWALK, seed=1, missing_rate=1.0
        )


# -- the crosswalk --------------------------------------------------------------------


def _write_crosswalk(tmp_path, causes, excluded=None):
    import yaml

    path = tmp_path / "crosswalk.yaml"
    path.write_text(yaml.safe_dump({"causes": causes, "excluded": excluded or {}}))
    return path


def test_a_crosswalk_must_account_for_every_study_cause_and_every_interva_cause(tmp_path):
    names = ["Fever cause", "Injury cause"]
    ok = _write_crosswalk(
        tmp_path, {"Fever cause": ["B_ONE"], "Injury cause": ["B_TWO"]}, {"B_NONE": "unused"}
    )
    assert load_crosswalk(FAKE, names, ok).causes["Injury cause"] == ("B_TWO",)

    with pytest.raises(IndicatorError, match="missing"):
        load_crosswalk(FAKE, [*names, "Third"], ok)
    with pytest.raises(IndicatorError, match="neither used nor excluded"):
        load_crosswalk(
            FAKE,
            names,
            _write_crosswalk(tmp_path, {"Fever cause": ["B_ONE"], "Injury cause": ["B_TWO"]}),
        )
    with pytest.raises(IndicatorError, match="more than one"):
        load_crosswalk(
            FAKE,
            names,
            _write_crosswalk(
                tmp_path,
                {"Fever cause": ["B_ONE"], "Injury cause": ["B_ONE"]},
                {"B_TWO": "x", "B_NONE": "x"},
            ),
        )
    with pytest.raises(IndicatorError, match="does not have"):
        load_crosswalk(
            FAKE,
            names,
            _write_crosswalk(
                tmp_path,
                {"Fever cause": ["B_ZZZ"], "Injury cause": ["B_TWO"]},
                {"B_ONE": "x", "B_NONE": "x"},
            ),
        )


# -- the real table ---------------------------------------------------------------------


def test_the_real_crosswalk_accounts_for_all_60_interva_causes(real_probbase):
    shape = load_study_shape()
    crosswalk = load_crosswalk(real_probbase, shape.cause_names)
    assert crosswalk.verified is False
    weights = crosswalk.weights("HIV/AIDS/TB", real_probbase)
    assert weights["B_HIVAIDS"] == pytest.approx(0.05 / 0.07)
    assert weights["B_TB_PUL"] == pytest.approx(0.02 / 0.07)


def test_real_indicators_for_the_study_shape(real_probbase):
    shape = load_study_shape()
    crosswalk = load_crosswalk(real_probbase, shape.cause_names)
    skeleton = build_skeleton(shape, seed=11)
    drawn = draw_indicators(skeleton, real_probbase, crosswalk, seed=11)
    by_id = {r.record_id: r for r in drawn}
    birth = [i.probbase_name for i in real_probbase.indicators if i.position in range(161, 211)]
    for rec in skeleton:
        values = decode(by_id[rec.record_id].values, real_probbase)
        assert all(values[k] == v for k, v in demographic_values(rec.age, rec.sex).items())
        assert not any(values[b] for b in birth)
    assert sum(r.redraws for r in drawn) < len(drawn)
