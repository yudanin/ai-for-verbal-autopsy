"""Stage 3 of the format twin: narratives built only from each record's own indicators."""

from __future__ import annotations

import numpy as np
import pytest

from synth_fakes import NAMES, ROWS, fake_probbase
from va.synth.indicators import (
    ABSENT,
    MISSING,
    PRESENT,
    IndicatorRecord,
    draw_indicators,
    load_crosswalk,
)
from va.synth.inputs import Indicator, Probbase
from va.synth.narratives import (
    build_narratives,
    cause_terms,
    indicator_sentence,
    leakage_violations,
    render_narrative,
)
from va.synth.skeleton import SkeletonRecord, build_skeleton
from va.synth.study_shape import load_study_shape

FAKE = fake_probbase()


def ind(name, description, position=50, ask_if=None):
    return Indicator(position, name.upper(), name, description, description, (), ask_if)


@pytest.mark.parametrize(
    "indicator, sex, sentence",
    [
        (ind("tuber", "History of tuberculosis"), "male", "He had a history of tuberculosis."),
        (
            ind("cs_prev", "Mother had a previous C-section"),
            "female",
            "She had a previous C-section.",
        ),
        (
            ind("ac_diarr", "Diarrhoea lasting < 2 weeks"),
            "female",
            "She had diarrhoea lasting less than 2 weeks.",
        ),
        (
            ind("swe_neck", "Lumps/swelling in the neck"),
            "male",
            "He had lumps or swelling in the neck.",
        ),
        (
            ind("traffic", "Road traffic accident"),
            "male",
            "He was injured in a road traffic accident.",
        ),
        (ind("hiv_aids", "History of HIV/AIDS"), "female", "She had a history of HIV or AIDS."),
    ],
)
def test_indicators_become_plain_english_sentences(indicator, sex, sentence):
    assert indicator_sentence(indicator, sex) == sentence


def _values(present=(), missing=()):
    return tuple(PRESENT if n in present else MISSING if n in missing else ABSENT for n in NAMES)


def _record(age=40, sex="female"):
    return SkeletonRecord("R1", "site_a", 2015, sex, age, "30-49", True, "X", "X")


def test_the_opening_uses_the_right_article():
    rng = np.random.default_rng(0)
    for age, opening in ((18, "An 18-year-old"), (80, "An 80-year-old"), (45, "A 45-year-old")):
        text, _ = render_narrative(
            _record(age), IndicatorRecord("R1", "B_ONE", _values(), 0), FAKE, rng
        )
        assert text.startswith(opening)


def test_a_specific_symptom_replaces_its_general_parent():
    rng = np.random.default_rng(0)
    values = _values(present=("adult", "female", "magegp3", "fever", "ac_fever"))
    text, _ = render_narrative(
        _record(), IndicatorRecord("R1", "B_ONE", values, 0), FAKE, rng, negation_rate=0
    )
    assert "She had a fever for less than 2 weeks." in text
    assert "She had a fever." not in text


def test_absences_are_stated_only_for_values_coded_absent_never_missing():
    rng = np.random.default_rng(0)
    absent_cough = _values(present=("adult", "female"))
    text, own = render_narrative(
        _record(), IndicatorRecord("R1", "B_ONE", absent_cough, 0), FAKE, rng, negation_rate=1.0
    )
    assert "She did not have a cough." in text and "did not have a cough" in own

    missing_cough = _values(present=("adult", "female"), missing=("cough",))
    text, _ = render_narrative(
        _record(), IndicatorRecord("R1", "B_ONE", missing_cough, 0), FAKE, rng, negation_rate=1.0
    )
    assert "cough" not in text


def test_birth_items_are_never_written_for_an_adult():
    rng = np.random.default_rng(0)
    values = _values(present=("adult", "female", "born_early"))
    text, _ = render_narrative(_record(), IndicatorRecord("R1", "B_ONE", values, 0), FAKE, rng)
    assert "Baby" not in text


def test_cause_terms_keep_identifying_words_and_drop_generic_ones():
    terms = cause_terms(["Malaria", "HIV/AIDS/TB", "Other and unspecified infectious diseases"])
    assert {"malaria", "hiv", "aids", "infectious"} <= terms
    assert not {"other", "unspecified", "diseases", "and"} & terms


def test_the_leak_check_catches_a_stated_cause_and_allows_the_records_own_evidence():
    terms = cause_terms(["Malaria"])
    assert leakage_violations("He died of malaria.", "", terms) == [
        "phrase:died of",
        "term:malaria",
    ]
    own = "He had a recent positive test for malaria."
    assert leakage_violations(own, own, terms) == []
    assert leakage_violations("She had a fever.", "", terms) == []


def test_narratives_are_deterministic_and_some_are_missing():
    records = [
        SkeletonRecord(f"R{i:03d}", "site_a", 2015, "female", 40, "30-49", True, "X", "X")
        for i in range(400)
    ]
    ind_records = [
        IndicatorRecord(r.record_id, "B_ONE", _values(present=("adult", "female", "fever")), 0)
        for r in records
    ]
    first, _ = build_narratives(records, ind_records, FAKE, seed=4, missing_rate=0.25)
    second, _ = build_narratives(records, ind_records, FAKE, seed=4, missing_rate=0.25)
    assert first == second
    share = sum(n.text is None for n in first) / len(first)
    assert 0.18 < share < 0.32
    none_missing, _ = build_narratives(records, ind_records, FAKE, seed=4, missing_rate=0.0)
    assert all(n.text for n in none_missing)


def test_real_narratives_never_give_the_cause_away(real_probbase):
    shape = load_study_shape()
    crosswalk = load_crosswalk(real_probbase, shape.cause_names)
    skeleton = build_skeleton(shape, seed=21)
    indicators = draw_indicators(skeleton, real_probbase, crosswalk, seed=21)
    narratives, own = build_narratives(skeleton, indicators, real_probbase, seed=21)
    terms = cause_terms(shape.cause_names)
    for n in narratives:
        if n.text is None:
            continue
        assert leakage_violations(n.text, own[n.record_id], terms) == [], n.record_id
        assert "Baby" not in n.text and "Mother" not in n.text


def test_every_indicator_sentence_reads_as_plain_english(real_probbase):
    """A regex over generated narratives missed "She had baby was born more than 1 month
    early." Checking every sentence the templates and the generic rule can produce does not."""
    import re

    from va.synth.indicators import DEMOGRAPHIC
    from va.synth.narratives import SKIPPED_POSITIONS

    allowed_capitals = {"HIV", "AIDS"}
    for indicator in real_probbase.indicators:
        if indicator.probbase_name in DEMOGRAPHIC or indicator.position in SKIPPED_POSITIONS:
            continue
        for sex in ("male", "female"):
            sentence = indicator_sentence(indicator, sex)
            assert sentence[0].isupper() and sentence.endswith("."), sentence
            assert "  " not in sentence and "(s)he" not in sentence, sentence
            assert not re.search(r"\b(hrs|m)\b", sentence), sentence
            assert not re.search(r"\bhad (baby|recent|measles|fast|abdominal mass)\b", sentence), (
                sentence
            )
            later_words = re.findall(r"[A-Za-z][A-Za-z-]*", sentence)[1:]
            assert all(
                w == w.lower() or w in allowed_capitals or w.startswith("C-") for w in later_words
            ), sentence
            if indicator.ask_if:
                # Its parent sentence is suppressed when it is present, so it must stand alone.
                assert not sentence.startswith("The "), f"{indicator.probbase_name}: {sentence}"


def _negatable_probbase():
    """A table whose symptoms are exactly the ten absences the narrative may state."""
    from va.synth.narratives import NEGATABLE

    rows = [r for r in ROWS if r[1] <= 12] + [
        (name, 40 + i, f"{name} of any kind", (), None) for i, name in enumerate(sorted(NEGATABLE))
    ]
    indicators = tuple(
        Indicator(pos, name.upper(), name, desc, desc, dont, ask_if)
        for name, pos, desc, dont, ask_if in rows
    )
    return (
        Probbase(
            indicators=indicators,
            cause_codes=("B_ONE",),
            prior_grades={"B_ONE": "C"},
            grades={"B_ONE": tuple("N" for _ in rows)},
            probability_table={"B_ONE": np.zeros(len(rows))},
        ),
        [name for name, *_ in rows],
    )


def test_which_absences_are_stated_does_not_follow_the_alphabet():
    """Only three absences are stated per narrative. Walking a fixed order meant the first names
    took every slot, so convulsions and weight loss were almost never denied."""
    from va.synth.narratives import MAX_NEGATIONS, NEGATABLE

    probbase, names = _negatable_probbase()
    values = tuple(PRESENT if n in ("adult", "female") else ABSENT for n in names)
    rng = np.random.default_rng(0)
    counts = dict.fromkeys(NEGATABLE, 0)
    draws = 2000
    for _ in range(draws):
        text, _ = render_narrative(
            _record(), IndicatorRecord("R1", "B_ONE", values, 0), probbase, rng, negation_rate=1.0
        )
        stated = [n for n in NEGATABLE if f"did not have {NEGATABLE[n]}." in text]
        assert len(stated) == MAX_NEGATIONS
        for name in stated:
            counts[name] += 1
    expected = draws * MAX_NEGATIONS / len(NEGATABLE)
    assert min(counts.values()) > expected * 0.8, counts
    assert max(counts.values()) < expected * 1.2, counts


def test_the_number_without_a_narrative_is_the_parameters_share_exactly():
    """A coin per record makes the share depend on the seed, and the build check that compares it
    to the parameter then has to allow a tolerance and fails a sound build now and then."""
    records = [
        SkeletonRecord(f"R{i:03d}", "site_a", 2015, "female", 40, "30-49", True, "X", "X")
        for i in range(400)
    ]
    ind_records = [
        IndicatorRecord(r.record_id, "B_ONE", _values(present=("adult", "female", "fever")), 0)
        for r in records
    ]
    for seed in range(6):
        built, _ = build_narratives(records, ind_records, FAKE, seed=seed, missing_rate=0.1)
        assert sum(n.text is None for n in built) == 40
    # A share that does not divide the record count is rounded, not approximated.
    built, _ = build_narratives(records, ind_records, FAKE, seed=0, missing_rate=0.077)
    assert sum(n.text is None for n in built) == round(0.077 * 400)
