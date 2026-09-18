"""Stage 1 of the format twin. Every published marginal must be reproduced exactly."""

from __future__ import annotations

from collections import Counter

import pytest

from va.population import age_band, in_scope
from va.synth.skeleton import (
    UNDETERMINED,
    SkeletonError,
    apportion,
    build_skeleton,
    summarise,
)
from va.synth.study_shape import SEXES, load_study_shape

SHAPE = load_study_shape()
RECORDS = build_skeleton(SHAPE, seed=20260913)


def test_size_and_site_split():
    assert len(RECORDS) == 1564
    assert Counter(r.site for r in RECORDS) == {"rakai": 1037, "kyamulibwa": 527}


@pytest.mark.parametrize("site_name", ["rakai", "kyamulibwa"])
def test_year_counts_reproduce_table_1(site_name):
    site = SHAPE.site(site_name)
    records = [r for r in RECORDS if r.site == site_name]
    vas = Counter(r.year for r in records)
    assert {y: vas.get(y, 0) for y in site.vas_by_year} == site.vas_by_year
    if site.physician_review:
        reviewed = Counter(r.year for r in records if r.reviewed)
        assert {y: reviewed.get(y, 0) for y in site.reviewed_by_year} == site.reviewed_by_year


@pytest.mark.parametrize("site_name", ["rakai", "kyamulibwa"])
def test_sex_and_age_counts_reproduce_table_2(site_name):
    site = SHAPE.site(site_name)
    records = [r for r in RECORDS if r.site == site_name]
    for sex in SEXES:
        for band, expected in site.vas_by_sex_age[sex].items():
            assert sum(r.sex == sex and r.age_band == band for r in records) == expected
            if site.physician_review:
                got = sum(r.sex == sex and r.age_band == band and r.reviewed for r in records)
                assert got == site.reviewed_by_sex_age[sex][band]


def test_only_rakai_is_reviewed_and_876_deaths_are():
    assert sum(r.reviewed for r in RECORDS) == 876
    assert not any(r.reviewed for r in RECORDS if r.site == "kyamulibwa")


def test_236_undetermined_sit_inside_the_reviewed_split_by_sex():
    undetermined = [r for r in RECORDS if r.physician_cause == UNDETERMINED]
    assert len(undetermined) == 236
    assert all(r.reviewed for r in undetermined)
    assert Counter(r.sex for r in undetermined) == {"male": 123, "female": 113}


@pytest.mark.parametrize("sex", SEXES)
def test_determinate_labels_reproduce_table_3(sex):
    labelled = [
        r for r in RECORDS if r.sex == sex and r.reviewed and r.physician_cause != UNDETERMINED
    ]
    counts = Counter(r.physician_cause for r in labelled)
    expected = apportion(SHAPE.cause_fractions(sex), len(labelled))
    assert {c: counts.get(c, 0) for c in expected} == expected
    fractions = SHAPE.cause_fractions(sex)
    for cause, fraction in fractions.items():
        assert abs(counts.get(cause, 0) / len(labelled) - fraction) <= 1 / len(labelled)


def test_every_record_is_an_adult_in_the_right_band():
    assert all(in_scope(r.age) and age_band(r.age) == r.age_band for r in RECORDS)
    assert max(r.age for r in RECORDS) <= 90


def test_unreviewed_records_have_no_label_but_do_have_a_latent_cause():
    for r in RECORDS:
        assert r.latent_cause in SHAPE.cause_names
        if not r.reviewed:
            assert r.physician_cause is None
        elif r.physician_cause != UNDETERMINED:
            assert r.physician_cause == r.latent_cause


def test_maternal_causes_never_appear_for_men():
    maternal = {c.cause for c in SHAPE.causes if c.broad == "Maternal causes of death"}
    assert not any(r.latent_cause in maternal for r in RECORDS if r.sex == "male")


def test_the_same_seed_gives_the_same_records_and_another_seed_does_not():
    assert build_skeleton(SHAPE, seed=20260913) == RECORDS
    assert build_skeleton(SHAPE, seed=1) != RECORDS


def test_ids_are_unique_and_do_not_reveal_review_status():
    ids = [r.record_id for r in RECORDS]
    assert len(set(ids)) == len(ids)
    rakai = [r for r in RECORDS if r.site == "rakai"]  # already sorted by id
    first_876 = rakai[:876]
    assert not all(r.reviewed for r in first_876)


def test_the_undetermined_count_is_a_parameter():
    records = build_skeleton(SHAPE, seed=7, undetermined=75)
    assert sum(r.physician_cause == UNDETERMINED for r in records) == 75


@pytest.mark.parametrize("bad", [-1, 877])
def test_an_impossible_undetermined_count_is_refused(bad):
    with pytest.raises(SkeletonError, match="undetermined"):
        build_skeleton(SHAPE, seed=7, undetermined=bad)


def test_apportion_is_exact_and_deterministic():
    assert apportion({"a": 1, "b": 1, "c": 1}, 10) == {"a": 4, "b": 3, "c": 3}
    assert apportion({"a": 0.5, "b": 0.5}, 0) == {"a": 0, "b": 0}
    assert sum(apportion({"x": 0.123, "y": 0.456, "z": 0.421}, 876).values()) == 876
    with pytest.raises(SkeletonError):
        apportion({"a": -1, "b": 2}, 3)


def test_summary_counts_match_the_records():
    summary = summarise(RECORDS)
    assert summary["records"] == 1564
    assert summary["reviewed"] == 876
    assert summary["undetermined"] == 236


def test_maternal_causes_only_go_to_women_aged_15_to_49():
    """Otherwise about two in three would land on women 50+, whose pregnancy indicators
    InterVA-4 clears."""
    maternal = {c.cause for c in SHAPE.causes if c.broad == "Maternal causes of death"}
    carriers = [r for r in RECORDS if r.latent_cause in maternal]
    assert carriers, "the Table 3 mix has maternal causes, so some record must carry one"
    assert all(r.sex == "female" and r.age_band in {"15-29", "30-49"} for r in carriers)
    assert all(15 <= r.age <= 49 for r in carriers)


def test_the_maternal_constraint_does_not_change_any_published_count():
    """Same check as Table 3, restated: placing maternal causes only reorders who gets what."""
    for sex in SEXES:
        labelled = [
            r for r in RECORDS if r.sex == sex and r.reviewed and r.physician_cause != UNDETERMINED
        ]
        expected = apportion(SHAPE.cause_fractions(sex), len(labelled))
        counts = Counter(r.physician_cause for r in labelled)
        assert {c: counts.get(c, 0) for c in expected} == expected
