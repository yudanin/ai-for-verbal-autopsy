"""The content-word count that admitted PHMRC training narratives (input check R3).

A port of ``content_word_count`` in the PHMRC pack's ``build_joined.py``, word for word: the same
lists, the same clean-up and NLTK's Porter stemmer. A narrative is usable when it has at least
``MIN_CONTENT_WORDS`` words that are not stopwords, interviewer wording, care-quality remarks or
redaction tokens. Every PHMRC training narrative (5,798) meets the minimum; the P6.1.3 export
checks this again and stops if one does not.

NLTK is the ``narrative`` extra. It is imported on first use, so a tool without it can still load
packages that ask for no minimum.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import cache

#: build_joined.MIN_CONTENT_WORDS.
MIN_CONTENT_WORDS = 3
#: The function this module ports, as named in each package's provenance.
RULE = "phmrc-ghdx build_joined.content_word_count"

#: build_joined.BOILERPLATE_STEMS: stems that only ever come from interviewer wording.
BOILERPLATE_STEMS = frozenset(
    "add addit client comment cooper els famili fluent help inform interview interviewe particip "
    "provid respond servic smooth suggest thank visit".split()
)
#: build_joined.TEXT_BOILERPLATE_STEMS: interview wording and care-quality remarks.
TEXT_BOILERPLATE_STEMS = BOILERPLATE_STEMS | frozenset(
    "noth point comment said say ask question want went smooth smoothli fine well good talk time "
    "know anyth someth given give thank servic "
    "nurs doctor hospit medic especi pleas receiv treat poor staff".split()
)
#: build_joined.STOPWORDS. They are compared with stems, as in the original.
STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is was were be been being are am
    has have had do does did not no nor so than too very can could would should will shall may
    might must this that these those it its he she they them his her their him i me my we us our
    you your who whom which what when where why how all any both each few more most other some
    such only own same there here then once again about above below after before into through
    during up down out off over under further also just nothing anything something none yes ok
    okay""".split()
)
_REMOVED = re.compile(r"_x000[dD]_|\[[^\]]*\]")  # Excel's carriage returns, [redaction] tokens
_WORD = re.compile(r"[a-z]{3,}")


@cache
def _stemmer() -> Callable[[str], str]:
    from nltk.stem import PorterStemmer

    return PorterStemmer().stem


def content_word_count(text: object) -> int:
    """Words in a narrative that are not stopwords, interviewer wording, care remarks or redaction
    tokens (build_joined.content_word_count)."""
    if not isinstance(text, str):
        return 0
    stem = _stemmer()
    stems = (stem(w) for w in _WORD.findall(_REMOVED.sub(" ", text.lower())))
    return sum(1 for s in stems if s not in STOPWORDS and s not in TEXT_BOILERPLATE_STEMS)


def nltk_version() -> str:
    from importlib.metadata import version

    return version("nltk")
