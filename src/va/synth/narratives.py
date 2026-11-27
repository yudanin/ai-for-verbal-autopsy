"""Stage 3 of the format twin: an English free-text narrative for each record.

No local language model is available where this was built, so narratives are written from
templates. They are deterministic given the seed, and a language-model rewrite can replace
:func:`render_narrative` later without changing anything around it.

A narrative is built only from the record's own indicators:

* an opening sentence with age and sex;
* the illness duration and history items that are present;
* the present symptoms, in random order, at most ``max_symptoms`` of them, with an occasional
  "Later," or "Then" — the order is random, not information;
* a few stated absences of common symptoms that are coded absent (never missing);
* injuries, then care-seeking, then treatment items that are present.

It never receives the cause. It therefore carries no information the structured indicators
do not, and fusion should gain nothing from it — which makes it a test of the fusion wiring
only. :func:`leakage_violations` enforces this: a narrative fails if it contains a cause term
that none of the record's own indicator sentences contain, or any wording that states a
cause of death.

A record has no narrative with probability ``missing_rate``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from va.synth.indicators import ABSENT, DEMOGRAPHIC, PRESENT, IndicatorRecord
from va.synth.inputs import Indicator, Probbase
from va.synth.skeleton import SkeletonRecord

DEFAULT_MISSING_RATE = 0.10
DEFAULT_MAX_SYMPTOMS = 10
DEFAULT_NEGATION_RATE = 0.5
MAX_NEGATIONS = 3
CONNECTOR_RATE = 0.3

#: Never rendered as sentences: neonatal age-at-death items and baby/birth items (13-16,
#: 161-210) cannot apply to adults, and demographics are in the opening sentence.
SKIPPED_POSITIONS = frozenset(range(13, 17)) | frozenset(range(161, 211))

HISTORY_POSITIONS = range(22, 42)
SYMPTOM_POSITIONS = range(42, 161)
INJURY_POSITIONS = range(211, 223)
LIFESTYLE_POSITIONS = range(223, 227)
TREATMENT_POSITIONS = range(227, 236)
CARE_SEEKING_POSITIONS = range(236, 246)

PRONOUNS = {
    "male": {"P": "He", "p": "he", "Poss": "His", "poss": "his", "obj": "him"},
    "female": {"P": "She", "p": "she", "Poss": "Her", "poss": "her", "obj": "her"},
}

#: Sentences for indicators whose description does not read well through the generic rule.
TEMPLATES: dict[str, str] = {
    "acute": "The illness lasted less than three weeks.",
    "chronic": "The illness lasted three weeks or more.",
    "sudden": "{P} died suddenly.",
    "wet_seas": "{P} died during the wet season.",
    "dry_seas": "{P} died during the dry season.",
    "malaria": "{P} had a recent positive test for malaria.",
    "malarneg": "{P} had a recent negative test for malaria.",
    "mencon3": "{P} had been mentally confused for more than three months.",
    "fever": "{P} had a fever.",
    "cough": "{P} had a cough.",
    "bl_cough": "{P} coughed up blood.",
    "breath": "{P} had problems breathing.",
    "exert_br": "{P} could not do daily activities because of breathlessness.",
    "lying_br": "{P} was breathless when lying flat.",
    "diarr": "{P} had diarrhoea.",
    "vomiting": "{P} was vomiting.",
    "bl_vomit": "{P} vomited blood or material like coffee grounds.",
    "abdom": "{P} had a problem with {poss} abdomen.",
    "abd_mass": "{P} had a mass in the abdomen.",
    "headache": "{P} had headaches.",
    "skin": "{P} had skin problems.",
    "rash": "{P} had a skin rash.",
    "herpes": "{P} had shingles.",
    "stiff_neck": "{Poss} neck was stiff or painful.",
    "coma": "{P} was unconscious for at least 24 hours before death.",
    "co_ons": "{P} suddenly became unconscious.",
    "ac_conv": "{P} had convulsions that lasted less than 10 minutes.",
    "ch_conv": "{P} had convulsions that lasted 10 minutes or more.",
    "unc_con": "{P} became unconscious immediately after the convulsions.",
    "uri_ret": "{P} passed no urine at all.",
    "exc_urine": "{P} urinated more often than usual.",
    "wt_loss": "{P} lost weight.",
    "wasting": "{P} became very thin.",
    "swell": "{P} had lumps or swellings.",
    "swe_oth": "{Poss} face was puffy.",
    "swe_legs": "Both {poss} feet or ankles were swollen.",
    "anaemia": "{P} looked pale, even in the palms or nail beds.",
    "exc_drink": "{P} drank much more water than usual.",
    "hair": "{Poss} hair changed colour to yellowish or reddish.",
    "yellow": "{Poss} eyes turned yellow.",
    "eye_sunk": "{Poss} eyes were sunken.",
    "rigidity": "{Poss} whole body was stiff, or {p} could not open {poss} mouth.",
    "vb_men": "{Poss} periods had stopped naturally with menopause.",
    "not_preg": "{P} had not been pregnant in the six weeks before death.",
    "pregnant": "{P} was pregnant when {p} died.",
    "del_6wks": "{P} died within 42 days of giving birth.",
    "pend_6w": "{P} died within 42 days of a pregnancy that lasted less than six months.",
    "breast_fd": "{P} was breastfeeding when {p} died.",
    "term_att": "Someone had tried to end the pregnancy.",
    "ac_fever": "{P} had a fever for less than 2 weeks.",
    "ch_fever": "{P} had a fever for 2 weeks or more.",
    "ac_cough": "{P} had a cough for less than 3 weeks.",
    "ch_cough": "{P} had a cough for 3 weeks or more.",
    "pr_cough": "{P} coughed up sputum.",
    "rapid_br": "{P} breathed fast.",
    "ac_rpbr": "{P} breathed fast for less than 2 weeks.",
    "ch_rpbr": "{P} breathed fast for 2 weeks or more.",
    "ac_abdm": "{P} had a mass in the abdomen for less than 2 weeks.",
    "ch_abdm": "{P} had a mass in the abdomen for 2 weeks or more.",
    "sk_les": "{P} had ulcers, abscesses or sores somewhere other than the feet.",
    "sk_feet": "{P} had ulcers, abscesses or sores on the feet.",
    "ac_rash": "{P} had a skin rash for less than a week.",
    "ch_rash": "{P} had a skin rash for a week or more.",
    "measrash": "{P} had a measles rash.",
    "ac_stnk": "{Poss} neck was stiff or painful for less than a week.",
    "ch_stnk": "{Poss} neck was stiff or painful for a week or more.",
    "urine": "{P} had problems passing urine.",
    "swe_armp": "{P} had lumps or swelling in the armpit.",
    "bl_orif": "{P} bled from the nose, mouth or anus.",
    "first_p": "{P} died during or after {poss} first pregnancy.",
    "more4": "{P} had been pregnant 4 or more times before.",
    "multip": "{P} died during or after a pregnancy with more than one baby.",
    "died_lab": "{P} died during labour, before giving birth.",
    "death_24": "{P} died within 24 hours of giving birth.",
    "baby_al": "{P} had given birth to a live baby within 6 weeks of death.",
    "del_fac": "{P} gave birth at a health facility or clinic.",
    "del_home": "{P} gave birth at home.",
    "del_else": "{P} gave birth somewhere other than a health facility or home.",
    "prof_ass": "{P} gave birth with help from a health professional.",
    "del_cs": "{P} gave birth by caesarean section.",
    "baby_pos": "{P} gave birth to a baby in an abnormal position.",
    "mon_early": "{Poss} baby was born more than a month early.",
    "bpr_preg": "{P} had high blood pressure in the last 3 months of pregnancy.",
    "fit_preg": "{P} had convulsions in the last 3 months of pregnancy.",
    "vis_bl": "{P} had blurred vision in the last 3 months of pregnancy.",
    "s_bleed": (
        "{P} had heavy vaginal bleeding in the last 3 months of pregnancy, before labour started."
    ),
    "placent_r": "{P} had difficulty delivering the placenta.",
    "abort": "{P} had a recent abortion.",
    "injury": "{P} had an injury or accident that led to death.",
    "traffic": "{P} was injured in a road traffic accident.",
    "o_trans": "{P} was injured in a transport accident off the road.",
    "fall": "{P} had an accidental fall.",
    "drown": "{P} drowned.",
    "fire": "{P} had burns.",
    "assault": "{P} was a victim of violence.",
    "venom": "{P} was bitten by an animal or insect.",
    "force": "{P} was injured by a force of nature.",
    "poison": "{P} was poisoned.",
    "inflict": "Someone injured {obj} on purpose.",
    "suicide": "There was a suggestion that {p} took {poss} own life.",
    "alcohol": "{P} drank alcohol regularly.",
    "smoking": "{P} smoked tobacco regularly.",
    "married": "{P} was married.",
    "vaccin": "{P} had received the vaccines expected for {poss} age.",
    "treat": "{P} received treatment for the illness.",
    "t_ort": "{P} received oral rehydration.",
    "t_iv": "{P} was put on a drip.",
    "blood_tr": "{P} received a blood transfusion.",
    "t_ngt": "{P} was fed through a tube in the nose.",
    "antib_i": "{P} received antibiotics by injection.",
    "surgery": "{P} had an operation for the illness.",
    "sur_1m": "{P} had an operation less than a month before death.",
    "disch": "{P} was sent home from hospital while still very ill.",
    "shospf": "During the illness {p} went to a hospital or health facility.",
    "strans": "{P} used motor transport to reach a hospital.",
    "sadmit": "There were problems getting admitted to the hospital.",
    "streat": "There were problems with the treatment in the hospital.",
    "smedic": "There were problems getting medicines or tests.",
    "smore2": "The nearest hospital is more than two hours away.",
    "sdoubt": "The family doubted that medical care was needed.",
    "stradm": "Traditional medicine was used.",
    "smobph": "A phone was used to call for help at the time of death.",
    "scosts": "The cost of care was more than the family could afford.",
}

#: Common symptoms that may be stated as absent, with the wording used.
NEGATABLE = {
    "fever": "a fever",
    "cough": "a cough",
    "diarr": "diarrhoea",
    "vomiting": "any vomiting",
    "breath": "problems breathing",
    "headache": "headaches",
    "wt_loss": "any weight loss",
    "ch_pain": "chest pain",
    "abd_pain": "severe abdominal pain",
    "convul": "convulsions",
}

CONNECTORS = ("Later, ", "Then ", "After that, ")

#: Wording that would state a cause of death rather than describe the illness.
LEAK_PHRASES = ("cause of death", "died of", "died from", "diagnos", "verbal autopsy", "physician")

#: Words in study cause names too general to identify a cause.
GENERIC_CAUSE_WORDS = frozenset(
    {
        "other", "unspecified", "including", "diseases", "disease", "acute", "severe", "death",
        "related", "noxious", "substance", "contact", "plant", "animal", "exposure", "smoke",
        "flame", "intentional", "accidental", "obstetric", "non", "and", "cod", "ncd",
    }
)  # fmt: skip


@dataclass(frozen=True)
class NarrativeRecord:
    record_id: str
    #: ``None`` when the record has no narrative.
    text: str | None


def cause_terms(cause_names: Sequence[str]) -> frozenset[str]:
    """Words that identify a study cause, for the leakage check."""
    words = {w for name in cause_names for w in re.findall(r"[a-z]+", name.lower())}
    return frozenset(w for w in words if len(w) >= 3 and w not in GENERIC_CAUSE_WORDS)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def leakage_violations(text: str, own_text: str, terms: frozenset[str]) -> list[str]:
    """What in ``text`` gives the cause away. Empty means the narrative is clean.

    ``own_text`` is every sentence the record's own indicators could produce. A cause word
    is allowed only if it appears there — "a history of tuberculosis" comes from an
    indicator, and is as visible in the structured data as in the narrative.
    """
    lowered = text.lower()
    found = [f"phrase:{p}" for p in LEAK_PHRASES if p in lowered]
    found += [f"term:{t}" for t in sorted((_tokens(text) & terms) - _tokens(own_text))]
    return found


def indicator_sentence(ind: Indicator, sex: str) -> str:
    """One indicator as an English sentence about the deceased."""
    pron = PRONOUNS[sex]
    if ind.probbase_name in TEMPLATES:
        return TEMPLATES[ind.probbase_name].format(**pron)
    text = ind.description.replace("(s)he", pron["p"])
    text = text.replace("<", " less than ").replace(">", " more than ").replace("/", " or ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+of any kind$", "", text)
    if text.startswith("Mother "):
        return f"{pron['P']} {text[len('Mother ') :]}."
    if text.startswith("History of "):
        return f"{pron['P']} had a history of {_lower_first(text[len('History of ') :])}."
    if text.startswith("Any "):
        text = text[len("Any ") :]
    return f"{pron['P']} had {_lower_first(text)}."


def _lower_first(text: str) -> str:
    if len(text) > 1 and text[1].isupper():
        return text  # an acronym such as HIV
    return text[:1].lower() + text[1:]


def _opening(record: SkeletonRecord) -> str:
    article = "An" if str(record.age).startswith("8") or record.age in (11, 18) else "A"
    noun = "man" if record.sex == "male" else "woman"
    return f"{article} {record.age}-year-old {noun} died."


def render_narrative(
    record: SkeletonRecord,
    indicators: IndicatorRecord,
    probbase: Probbase,
    rng: np.random.Generator,
    *,
    max_symptoms: int = DEFAULT_MAX_SYMPTOMS,
    negation_rate: float = DEFAULT_NEGATION_RATE,
) -> tuple[str, str]:
    """The narrative, and every sentence the record's indicators could produce (for checks)."""
    pron = PRONOUNS[record.sex]
    present = {
        ind.probbase_name: ind
        for ind, value in zip(probbase.indicators, indicators.values, strict=True)
        if value == PRESENT
        and ind.probbase_name not in DEMOGRAPHIC
        and ind.position not in SKIPPED_POSITIONS
    }
    coded = {
        ind.probbase_name: value
        for ind, value in zip(probbase.indicators, indicators.values, strict=True)
    }
    # A present child ("fever lasting < 2 weeks") says more than its parent ("fever").
    parents_with_children = {ind.ask_if for ind in present.values() if ind.ask_if in present}

    def sentences(positions: range) -> list[str]:
        return [
            indicator_sentence(ind, record.sex)
            for ind in present.values()
            if ind.position in positions and ind.probbase_name not in parents_with_children
        ]

    own = [indicator_sentence(ind, record.sex) for ind in present.values()]
    history = sentences(HISTORY_POSITIONS)
    duration = [s for s in history if s.startswith("The illness") or "died suddenly" in s]
    history = [s for s in history if s not in duration]
    symptoms = sentences(SYMPTOM_POSITIONS)
    rng.shuffle(symptoms)
    symptoms = symptoms[:max_symptoms]
    for i in range(1, len(symptoms)):
        if rng.random() < CONNECTOR_RATE:
            connector = CONNECTORS[int(rng.integers(len(CONNECTORS)))]
            symptoms[i] = connector + _lower_first(symptoms[i])

    negations = []
    # The cap stops at MAX_NEGATIONS, so walking a fixed order lets the first names crowd out the
    # rest: in a 1,564-record build, chest pain was denied 642 times and weight loss 143, ranked by
    # the alphabet. Shuffle the candidates before the cut.
    candidates = sorted(NEGATABLE)
    rng.shuffle(candidates)
    for name in candidates:
        if len(negations) >= MAX_NEGATIONS:
            break
        if coded.get(name) == ABSENT and name not in present and rng.random() < negation_rate:
            negations.append(f"{pron['P']} did not have {NEGATABLE[name]}.")
    own += negations

    # Going to a facility is told before what happened there.
    body = (
        [_opening(record)]
        + duration
        + history
        + sentences(LIFESTYLE_POSITIONS)
        + symptoms
        + negations
        + sentences(INJURY_POSITIONS)
        + sentences(CARE_SEEKING_POSITIONS)
        + sentences(TREATMENT_POSITIONS)
    )
    return " ".join(body), " ".join(own)


def build_narratives(
    records: Sequence[SkeletonRecord],
    indicators: Sequence[IndicatorRecord],
    probbase: Probbase,
    *,
    seed: int,
    missing_rate: float = DEFAULT_MISSING_RATE,
    max_symptoms: int = DEFAULT_MAX_SYMPTOMS,
    negation_rate: float = DEFAULT_NEGATION_RATE,
) -> tuple[tuple[NarrativeRecord, ...], dict[str, str]]:
    """Narratives for every record, and each record's own-indicator text for the leak check."""
    if not 0.0 <= missing_rate < 1.0:
        raise ValueError(f"missing_rate must lie in [0, 1), got {missing_rate}")
    rng = np.random.default_rng([seed, 3])
    by_id = {r.record_id: r for r in indicators}
    own_texts: dict[str, str] = {}
    texts: dict[str, str] = {}
    ordered = sorted(records, key=lambda r: r.record_id)
    for record in ordered:
        text, own = render_narrative(
            record,
            by_id[record.record_id],
            probbase,
            rng,
            max_symptoms=max_symptoms,
            negation_rate=negation_rate,
        )
        own_texts[record.record_id] = own
        texts[record.record_id] = text
    # A count, not a coin for each record. A per-record draw makes the realised share depend on the
    # seed, which in turn makes the build check that compares it to the parameter statistical: with
    # a 3-sigma tolerance a sound build fails about three times in a thousand seeds. Which records
    # have no narrative is still drawn at random; how many is now the parameter's share exactly.
    ids = [record.record_id for record in ordered]
    n_missing = round(missing_rate * len(ids))
    blank = set(rng.choice(ids, size=n_missing, replace=False).tolist()) if n_missing else set()
    out = [NarrativeRecord(i, None if i in blank else texts[i]) for i in ids]
    return tuple(out), own_texts
