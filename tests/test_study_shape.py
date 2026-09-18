"""The anchor study's published shape, as transcribed. Every total must add up."""

from __future__ import annotations

import pytest
import yaml

from va.synth.study_shape import SEXES, SHAPE_FILE, ShapeError, load_study_shape

SHAPE = load_study_shape()


def test_totals_match_the_paper():
    assert SHAPE.site("rakai").n_vas == 1037
    assert SHAPE.site("rakai").n_reviewed == 876
    assert SHAPE.site("kyamulibwa").n_vas == 527
    assert SHAPE.site("kyamulibwa").n_reviewed == 0
    assert SHAPE.n_vas == 1564


def test_rakai_unreviewed_deaths_are_never_negative_and_total_161():
    rakai = SHAPE.site("rakai")
    assert rakai.n_unreviewed == 161
    assert all(n >= 0 for n in rakai.unreviewed_by_year().values())
    assert all(n >= 0 for bands in rakai.unreviewed_by_sex_age().values() for n in bands.values())
    assert sum(sum(b.values()) for b in rakai.unreviewed_by_sex_age().values()) == 161


def test_at_least_75_undetermined_deaths_must_be_among_the_reviewed():
    assert SHAPE.undetermined == 236
    assert SHAPE.undetermined_minimum_among_reviewed == 75


def test_there_are_34_specific_causes_and_maternal_causes_are_female_only():
    assert len(SHAPE.cause_names) == 34
    maternal = [row for row in SHAPE.causes if row.broad == "Maternal causes of death"]
    assert len(maternal) == 3
    assert all(row.male == 0 for row in maternal)
    assert SHAPE.cause_fractions("male")["Obstetric haemorrhage"] == 0


@pytest.mark.parametrize("sex", SEXES)
def test_cause_fractions_sum_to_one_and_keep_each_broad_total(sex):
    fractions = SHAPE.cause_fractions(sex)
    assert sum(fractions.values()) == pytest.approx(1.0)
    for broad, totals in SHAPE.broad_totals.items():
        group = sum(fractions[r.cause] for r in SHAPE.causes if r.broad == broad)
        assert group == pytest.approx(totals[sex] / 100, abs=1e-4)


def test_male_external_rows_are_rescaled_to_the_published_broad_total():
    """The rows sum to 21.46%; the broad row says 18.57%. The broad total wins."""
    rows = [r for r in SHAPE.causes if r.broad == "External causes of death"]
    assert sum(r.male for r in rows) == pytest.approx(21.46)
    transport = SHAPE.cause_fractions("male")["Transport accident"]
    assert transport == pytest.approx(6.10 / 21.46 * 18.57 / 100, abs=1e-4)


def test_the_papers_own_inconsistencies_are_recorded():
    joined = " ".join(SHAPE.known_inconsistencies)
    assert "21.46" in joined and "1,244" in joined


def _corrupt(tmp_path, mutate):
    raw = yaml.safe_load(SHAPE_FILE.read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "shape.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_a_year_count_that_breaks_the_published_total_is_refused(tmp_path):
    def mutate(raw):
        raw["sites"]["rakai"]["vas_by_year"][2013] += 1

    with pytest.raises(ShapeError, match="Rakai VAs by year|rakai VAs by year"):
        load_study_shape(_corrupt(tmp_path, mutate))


def test_more_reviewed_than_vas_in_a_cell_is_refused(tmp_path):
    def mutate(raw):
        site = raw["sites"]["rakai"]
        site["reviewed_by_sex_age"]["male"]["15-29"] = 70
        site["reviewed_by_sex_age"]["male"]["50+"] = 242
        site["reviewed_by_year"] = dict(site["reviewed_by_year"])

    with pytest.raises(ShapeError, match="more reviewed deaths than VAs"):
        load_study_shape(_corrupt(tmp_path, mutate))


def test_broad_totals_that_do_not_reach_100_are_refused(tmp_path):
    def mutate(raw):
        raw["physician_review"]["broad_totals_percent"]["HIV/AIDS/TB"]["female"] = 10.0

    with pytest.raises(ShapeError, match="female broad totals"):
        load_study_shape(_corrupt(tmp_path, mutate))
