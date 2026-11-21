"""The interpretability analysis (va.interpret) on synthetic predictions with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from va.interpret import m2, output, stats
from va.interpret.data import (
    FREEZE_DECISION,
    HOLDOUT,
    OUTER,
    Bundle,
    InterpretError,
    load_bundle,
    require_freeze,
)
from va.interpret.scope import SCOPE
from va.labels import get_label_space
from va.metrics.csmf import csmf_accuracy, csmf_accuracy_resampled
from va.metrics.inference import paired_bootstrap
from va.paths import InsideRepositoryError

SPACE = get_label_space("phmrc_adult_gs34")
K = len(SPACE)


def _probs(rng, truth, skill):
    """Probabilities that favour the true cause with weight ``skill``."""
    raw = rng.dirichlet(np.ones(K), size=truth.size)
    raw[np.arange(truth.size), truth] += skill * rng.random(truth.size)
    return raw / raw.sum(axis=1, keepdims=True)


@pytest.fixture
def bundle():
    rng = np.random.default_rng(7)
    n = 600
    truth = rng.integers(0, K, size=n)
    probs = {
        "P3": _probs(rng, truth, 1.5),
        "P4.2": _probs(rng, truth, 1.0),
        "P6.2.1": _probs(rng, truth, 1.2),
    }
    probs["P6.1.4"] = (probs["P3"] + probs["P4.2"] + probs["P6.2.1"]) / 3
    return Bundle(
        set_name=OUTER,
        label_space=SPACE,
        fold_scheme_hash="test",
        record_ids=tuple(f"r{i:04d}" for i in range(n)),
        truth=truth,
        probs=probs,
        runs={role: SCOPE[role] for role in probs},
        sites=tuple("AP" for _ in range(n)),
        narrative_words=np.full(n, 50),
    )


def test_m2_agreement_terms_add_up_to_the_difference_and_match_sensitivities(bundle):
    done = m2.decompose(bundle, "P6.1.4", n_bootstrap=200)["result"]
    terms = sum(r["agreement_term"]["estimate"] for r in done["by_cause"])
    diff = done["agreement"]["pipeline"] - done["agreement"]["comparator"]
    assert terms == pytest.approx(diff, abs=1e-12)
    assert done["agreement"]["difference"]["estimate"] == pytest.approx(diff, abs=1e-12)
    for row in done["by_cause"]:
        if row["cases"]:
            expected = row["cases"] / bundle.n * (row["sensitivity"] - row["sensitivity_p3"])
            assert row["agreement_term"]["estimate"] == pytest.approx(expected, abs=1e-12)


def test_m2_csmf_terms_add_up_to_the_harness_csmf_differences(bundle):
    done = m2.decompose(bundle, "P6.1.4", n_bootstrap=50)["result"]
    a, b, y = bundle.probs["P6.1.4"], bundle.probs["P3"], bundle.truth
    resampled = csmf_accuracy_resampled(a, y, K) - csmf_accuracy_resampled(b, y, K)
    true = np.bincount(y, minlength=K) / y.size
    natural = csmf_accuracy(a.mean(axis=0), true) - csmf_accuracy(b.mean(axis=0), true)
    assert done["csmf_accuracy_resampled_difference"]["estimate"] == pytest.approx(resampled)
    assert done["csmf_accuracy_natural_difference"]["estimate"] == pytest.approx(natural)
    assert sum(r["csmf_resampled_term"]["estimate"] for r in done["by_cause"]) == pytest.approx(
        resampled
    )
    assert sum(r["csmf_natural_term"]["estimate"] for r in done["by_cause"]) == pytest.approx(
        natural
    )


def test_m2_net_flips_equal_the_agreement_difference_and_carry_input_labels(bundle):
    done = m2.decompose(bundle, "P6.1.4", n_bootstrap=50)
    result, records = done["result"], done["records"]
    f = result["flips"]
    diff = result["agreement"]["pipeline"] - result["agreement"]["comparator"]
    assert f["net"] == f["rescued"] - f["lost"] == round(diff * bundle.n)
    assert sum(f["answer_from"]["rescued"].values()) == f["rescued"]
    assert set(f["answer_from"]["rescued"]) <= {"P3", "P4.2", "P6.2.1", "several", "none"}
    assert len(records["rescued"]) == f["rescued"]
    # A rescued case is one P3 got wrong, so its answer never comes from P3 alone.
    assert "P3" not in f["answer_from"]["rescued"]


def test_bootstrap_matches_the_harness_paired_bootstrap_draw_for_draw(bundle):
    a = bundle.hits("P6.1.4").astype(float)
    b = bundle.hits("P3").astype(float)
    ours = stats.mean_intervals(a - b, n_bootstrap=300)[0]
    harness = paired_bootstrap(a, b, level=0.95, n_bootstrap=300, seed=0)
    assert ours["low"] == pytest.approx(harness.low, abs=1e-12)
    assert ours["high"] == pytest.approx(harness.high, abs=1e-12)


def test_the_holdout_is_refused_until_the_freeze_decision_is_recorded(tmp_path):
    decisions = tmp_path / "decisions.md"
    decisions.write_text("### `something-else` - not the freeze\n")
    with pytest.raises(InterpretError, match="not read before the plan is frozen"):
        require_freeze(decisions)
    with pytest.raises(InterpretError, match="not read before the plan is frozen"):
        load_bundle(tmp_path, "x", None, HOLDOUT, ["P3"], decisions=decisions)  # type: ignore[arg-type]
    decisions.write_text(f"### `{FREEZE_DECISION}` - frozen at abc123\n")
    require_freeze(decisions)


def test_results_are_never_written_inside_the_repository(bundle):
    with pytest.raises(InsideRepositoryError):
        output.write("tests/_interp_out", "M2", bundle, {"x": 1})


def test_results_and_record_lists_are_written_apart(bundle, tmp_path):
    path = output.write(tmp_path, "M2", bundle, {"x": 1}, {"rescued": ["r0001"]})
    assert path == tmp_path.resolve() / OUTER / "M2.json"
    back = output.read(tmp_path, OUTER, "M2")
    assert back["results"] == {"x": 1} and back["set"] == OUTER and back["cases"] == bundle.n
    assert "records" not in back
    assert output.read(tmp_path, OUTER, "M2", records=True)["records"] == {"rescued": ["r0001"]}
