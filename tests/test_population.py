"""The study population: adults aged 15+, in the anchor study's age bands."""

from __future__ import annotations

import pytest

from va.population import ADULT_MIN_AGE, AGE_BANDS, age_band, in_scope


@pytest.mark.parametrize(
    "age, band",
    [
        (15, "15-29"),
        (29, "15-29"),
        (29.9, "15-29"),
        (30, "30-49"),
        (49, "30-49"),
        (50, "50+"),
        (104, "50+"),
        ("62", "50+"),
    ],
)
def test_ages_fall_in_the_anchor_study_bands(age, band):
    assert age_band(age) == band
    assert in_scope(age)


@pytest.mark.parametrize("age", [14, 14.99, 12, 0, -1, None, float("nan"), "", "unknown", True])
def test_under_15_or_unknown_is_out_of_scope(age):
    assert age_band(age) is None
    assert not in_scope(age)


def test_bands_start_at_the_minimum_age_and_leave_no_gaps():
    assert AGE_BANDS[0].lower == ADULT_MIN_AGE == 15
    for earlier, later in zip(AGE_BANDS, AGE_BANDS[1:], strict=False):
        assert earlier.upper is not None
        assert later.lower == earlier.upper + 1
    assert AGE_BANDS[-1].upper is None
