"""Shared fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def real_probbase():
    """InterVA-4.03's table from the local cache, or skip.

    The pinned openVA inputs are GPL-licensed and never committed, so CI does not have them.
    Tests that need them run wherever `va synth format-twin` has been run once.
    """
    pytest.importorskip("rdata")
    from va.synth.inputs import PROBBASE3, WHO2012_MAPPING, ensure_artifact, load_probbase

    if not (PROBBASE3.cached_path().exists() and WHO2012_MAPPING.cached_path().exists()):
        pytest.skip("pinned openVA inputs are not cached; run `va synth format-twin` once")
    return load_probbase(
        ensure_artifact(PROBBASE3, download=False),
        ensure_artifact(WHO2012_MAPPING, download=False),
    )


@pytest.fixture(scope="session")
def real_question_map(real_probbase):
    """pyCrossVA's mapping joined to its mock WHO 2012 export's columns, or skip."""
    from va.synth.inputs import WHO2012_MAPPING, WHO2012_MOCK_EXPORT, ensure_artifact
    from va.synth.questionnaire import load_question_map

    if not WHO2012_MOCK_EXPORT.cached_path().exists():
        pytest.skip(
            "pyCrossVA's mock WHO 2012 export is not cached; run `va synth format-twin` once"
        )
    return load_question_map(
        real_probbase,
        ensure_artifact(WHO2012_MAPPING, download=False),
        ensure_artifact(WHO2012_MOCK_EXPORT, download=False),
    )
