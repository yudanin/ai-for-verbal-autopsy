"""The interpretability analysis (va.interpret) on synthetic predictions with known answers."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from va.explain import mcfadden_r2
from va.interpret import m1, m2, m3, m4, m5, m6, m7, m8, m10, m11, m12, m13, output, stats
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
from va.metrics.calibration import reliability_curve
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
    probs["P6.1.0-trained"] = 0.5 * probs["P3"] + 0.5 / K
    probs["P3.2-gemma"] = _probs(rng, truth, 0.6)
    shares = np.bincount(truth, minlength=K) / n
    sites = ("AP", "Bohol", "Dar", "Mexico", "Pemba", "UP")
    return Bundle(
        set_name=OUTER,
        label_space=SPACE,
        fold_scheme_hash="test",
        record_ids=tuple(f"r{i:04d}" for i in range(n)),
        truth=truth,
        probs=probs,
        runs={role: SCOPE[role] for role in probs},
        sites=tuple(sites[i % 6] for i in range(n)),
        narrative_words=rng.integers(5, 300, size=n),
        outer_fold=np.arange(n) % 5,
        prior=np.tile(shares, (n, 1)),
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


def _parts_add_up(result, key, names=("recalibration", "information", "total")):
    a, b, total = (result[key][n]["estimate"] for n in names)
    assert a + b == pytest.approx(total, abs=1e-12)


def test_weighted_ece_equals_the_harness_ece(bundle):
    probs, y = bundle.probs["P3"], bundle.truth
    harness = reliability_curve(probs.max(axis=1), np.argmax(probs, axis=1) == y).ece
    assert stats.ece(probs, y, np.ones(bundle.n)) == pytest.approx(harness, abs=1e-12)
    doubled = np.concatenate([probs, probs[:10]]), np.concatenate([y, y[:10]])
    weights = np.ones(bundle.n)
    weights[:10] = 2
    assert stats.ece(probs, y, weights) == pytest.approx(
        reliability_curve(doubled[0].max(axis=1), np.argmax(doubled[0], axis=1) == doubled[1]).ece
    )


def test_m3_recalibration_and_information_add_up_to_the_total(bundle):
    result = m3.analyse(bundle, n_bootstrap=50)["result"]
    _parts_add_up(result, "agreement")
    _parts_add_up(result, "csmf_accuracy_resampled")
    _parts_add_up(result, "ece_improvement")
    total = result["agreement"]["total"]["estimate"]
    assert total == pytest.approx(bundle.hits("P6.1.4").mean() - bundle.hits("P3").mean())


def test_m12_groups_partition_the_cases_and_the_oracle_is_selected_plus_dropped(bundle):
    result = m12.analyse(bundle, n_bootstrap=50)["result"]
    g = {name: v["estimate"] for name, v in result["group_shares"].items()}
    assert sum(g.values()) == pytest.approx(1.0)
    assert g["selected"] + g["created"] == pytest.approx(result["fusion_agreement"])
    assert g["selected"] + g["dropped"] == pytest.approx(result["oracle_rate"]["estimate"])
    assert sum(p["cases"] for p in result["patterns"]) == bundle.n
    none = next(p for p in result["patterns"] if p["inputs_right"] == ["none"])
    assert none["fusion_right"] == round(g["created"] * bundle.n)


def test_m13_parts_add_up_and_the_lost_cases_split_in_two(bundle):
    result = m13.analyse(bundle, n_bootstrap=50)["result"]
    _parts_add_up(result, "agreement", ("questionnaire_reading", "narrative_added", "total"))
    _parts_add_up(
        result, "csmf_accuracy_resampled", ("questionnaire_reading", "narrative_added", "total")
    )
    lost = result["p3_right_p621_wrong"]
    assert lost["p32_gemma_right"]["estimate"] + lost["p32_gemma_wrong"]["estimate"] == (
        pytest.approx(1.0)
    )
    assert lost["cases"] == int((bundle.hits("P3") & ~bundle.hits("P6.2.1")).sum())


def test_m4_patterns_cover_every_case_and_each_pattern_splits_by_who_was_followed(bundle):
    result = m4.analyse(bundle, n_bootstrap=50)["result"]
    assert sum(p["cases"] for p in result["patterns"].values()) == bundle.n
    for entry in result["patterns"].values():
        assert sum(o["cases"] for o in entry["options"].values()) == entry["cases"]


def test_m6_each_stratification_covers_every_case(bundle):
    result = m6.analyse(bundle, n_bootstrap=50)["result"]
    for rows in result.values():
        assert sum(r["cases"] for r in rows) == bundle.n
    sites = {r["group"]: r for r in result["site"]}
    mask = np.array([s == "Pemba" for s in bundle.sites])
    diff = (bundle.hits("P6.1.4").astype(float) - bundle.hits("P3"))[mask].mean()
    assert sites["Pemba"]["P6.1.4_minus_p3"]["estimate"] == pytest.approx(diff)


def test_m11_referral_curve_starts_at_agreement_and_refers_the_least_confident_first():
    confidence = np.array([0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.5, 0.05])
    hit = np.array([1, 0, 1, 0, 1, 1, 1, 0, 0, 0], dtype=float)
    curve = m11.curve(confidence, hit, np.ones(10))
    assert curve[0] == pytest.approx(hit.mean())
    # Referring 10% drops the least confident case (0.05, a miss): 5 hits of 9 kept.
    assert curve[list(m11.SHARES).index(0.1)] == pytest.approx(5 / 9)
    # Referring 50% keeps the five most confident cases: 0.9, 0.8, 0.7, 0.6, 0.5 -> 4 hits.
    assert curve[-1] == pytest.approx(4 / 5)


def test_m1_pseudo_r2_matches_the_harness_when_every_case_shares_one_prior(bundle):
    result = m1.analyse(bundle)["result"]
    harness = mcfadden_r2(bundle.probs["P3"], bundle.truth, bundle.prior[0]).value
    assert result["P3"]["pseudo_r2"] == pytest.approx(harness)
    assert result["P3"]["agreement"] == pytest.approx(bundle.hits("P3").mean())


def _store_run(root, role, scheme, files):
    from va.interpret.scope import SCOPE as _SCOPE

    run = _SCOPE[role]
    directory = root / run.model_id / run.config_hash / scheme
    directory.mkdir(parents=True)
    (directory / "run.json").write_text("{}")
    for name, content in files.items():
        (directory / name).write_text(json.dumps(content))


def test_m7_counts_the_folds_that_list_each_question_and_marks_the_stable_ones(bundle, tmp_path):
    folds = [
        {
            "fold_id": f"outer-{f}",
            "baseline": 0.5,
            "groups": [{"group": "q_always", "mean": 0.04}]
            + ([{"group": "q_once", "mean": 0.09}] if f == 0 else []),
        }
        for f in range(5)
    ]
    _store_run(tmp_path, "P3", "test", {"importance.json": {"folds": folds}})
    result = m7.analyse(bundle, tmp_path)["result"]
    by_q = {q["question"]: q for q in result["questions"]}
    assert by_q["q_always"]["fold_stable"] and by_q["q_always"]["folds_listing"] == 5
    assert not by_q["q_once"]["fold_stable"] and by_q["q_once"]["folds_listing"] == 1
    assert result["questions"][0]["question"] == "q_always"  # stability ranks first


def test_m8_compares_word_shares_in_the_rescued_cases_with_their_cause(
    bundle, tmp_path, monkeypatch
):
    monkeypatch.setattr(m8, "MIN_RESCUED", 2)  # the fixture has about 18 cases per cause
    rescued = bundle.hits("P6.1.4") & ~bundle.hits("P3")
    path = tmp_path / "words.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["newid", "word_marker", "word_other"])
        for i, r in enumerate(bundle.record_ids):
            writer.writerow([r, int(rescued[i]), i % 2])
    result = m8.analyse(bundle, path, n_bootstrap=50)["result"]
    assert result["by_cause"], "the fixture should have a cause with two rescued cases"
    for row in result["by_cause"]:
        top = row["words"][0]
        assert top["word"] == "marker" and top["share_rescued"] == pytest.approx(1.0)
        assert top["difference"]["estimate"] == pytest.approx(1.0 - top["share_cause"])


def test_m10_surrogate_reaches_full_fidelity_on_a_rule_it_can_express():
    from va.ingest import Dataset, Record

    rng = np.random.default_rng(3)
    n, questions = 400, ("q1", "q2", "q3")
    answers = rng.choice(["yes", "no"], size=(n, 3))
    label = np.where(answers[:, 0] == "yes", 0, np.where(answers[:, 1] == "yes", 1, 2))
    ids = tuple(f"r{i:04d}" for i in range(n))
    records = tuple(
        Record(ids[i], "AP", "male", 40.0, True, SPACE.causes[label[i]], tuple(answers[i]), "x")
        for i in range(n)
    )
    dataset = Dataset(SPACE, questions, records)
    probs = np.eye(K)[label]
    b = Bundle(
        set_name=OUTER,
        label_space=SPACE,
        fold_scheme_hash="test",
        record_ids=ids,
        truth=label,
        probs={"P3.2-claude": probs},
        runs={"P3.2-claude": SCOPE["P3.2-claude"]},
        sites=("AP",) * n,
        narrative_words=np.full(n, 10),
        outer_fold=np.arange(n) % 5,
    )
    result = m10.analyse(b, dataset, n_bootstrap=50)["result"]
    assert result["fidelity"]["estimate"] == pytest.approx(1.0)
    first = next(r for r in result["by_cause"] if r["cause"] == SPACE.causes[0])
    assert first["largest"][0]["column"].startswith("q1=")


def test_m5_reads_each_inputs_own_cause_coefficient_from_a_logistic_combiner():
    from va.classifiers import draw_candidates, fit_model

    rng = np.random.default_rng(5)
    n = 900
    truth = rng.integers(0, K, size=n)
    blocks = [_probs(rng, truth, s) for s in (2.0, 0.0, 0.5)]  # P3 informative, P4.2 noise
    candidate = next(c for c in draw_candidates() if c.family == "logistic")
    model = fit_model(
        candidate, np.hstack(blocks), [SPACE.causes[t] for t in truth], SPACE.causes, 0
    )
    reading = m5.read_model(model, SPACE)
    share = reading["block_norm_share"]
    assert sum(share.values()) == pytest.approx(1.0)
    assert share["P3"] > share["P4.2"]
    own = reading["own_cause_coefficient"]
    positive = sum(own[c]["P3"] > 0 for c in own)
    assert positive >= 0.9 * len(own)  # P3's belief in a cause raises that cause's score


def _iv(est, low, high):
    return {"estimate": est, "low": low, "high": high}


def test_replication_verdicts_follow_the_fixed_criteria():
    from va.interpret import replication as rep

    fold = {
        "agreement": {
            "information": _iv(0.068, 0.056, 0.081),
            "recalibration": _iv(-0.003, -0.011, 0.005),
        }
    }
    held = {
        "agreement": {
            "information": _iv(0.05, 0.01, 0.09),
            "recalibration": _iv(0.002, -0.01, 0.014),
        }
    }
    rows = rep.m3(fold, held)
    assert [r["verdict"] for r in rows] == [rep.CONSISTENT, rep.NOT_CONSISTENT]
    shares = {g: _iv(0.25, 0.24, 0.26) for g in ("selected", "dropped", "created", "none")}
    fold12 = {"group_shares": shares, "oracle_rate": _iv(0.68, 0.67, 0.69)}
    held12 = {
        "group_shares": {**shares, "dropped": _iv(0.3, 0.27, 0.33)},
        "oracle_rate": _iv(0.66, 0.62, 0.70),
    }
    verdicts = {r["figure"]: r["verdict"] for r in rep.m12(fold12, held12)}
    assert verdicts["dropped share"] == rep.NOT_CONSISTENT
    assert verdicts["oracle rate"] == rep.CONSISTENT
    fold4 = {
        "patterns": {
            "P3 alone": {
                "cases": 600,
                "options": {
                    "follows P3": {"cases": 100},
                    "follows P4.2 and P6.2.1": {"cases": 480},
                },
            }
        }
    }
    held4 = {
        "patterns": {
            "P3 alone": {
                "cases": 20,
                "options": {"follows P3": {"cases": 15}, "follows P4.2 and P6.2.1": {"cases": 5}},
            }
        }
    }
    assert rep.m4(fold4, held4)[0]["verdict"] == rep.TOO_FEW


def test_final_models_and_the_hypothesis_confirmation_refuse_the_holdout_before_the_freeze(
    monkeypatch, tmp_path
):
    from va import hypotheses
    from va.interpret import data, final

    decisions = tmp_path / "decisions.md"
    decisions.write_text("### `something-else`\n")
    monkeypatch.setattr(data, "_DECISIONS", decisions)
    with pytest.raises(InterpretError, match="not read before the plan is frozen"):
        final._split(None, "holdout-model")  # type: ignore[arg-type]
    with pytest.raises(InterpretError, match="not read before the plan is frozen"):
        hypotheses.confirmation({}, {}, {}, SPACE)


def test_subgroup_gaps_come_from_the_groups_and_the_standardised_gap_removes_the_cause_mix():
    """Women and men are right equally often on each cause, but women's causes are the harder
    ones: the raw gap is large and the standardised gap is zero."""
    from va.ingest import Dataset, Record
    from va.interpret import subgroups

    n_per = 100
    truth, sexes, right = [], [], []
    # Cause 0 is easy (90% right), cause 1 hard (30%), for both sexes; mixes differ.
    for sex, (n_easy, n_hard) in {"female": (20, 80), "male": (80, 20)}.items():
        for cause, n, share in ((0, n_easy, 0.9), (1, n_hard, 0.3)):
            for i in range(n):
                truth.append(cause)
                sexes.append(sex)
                right.append(i < round(share * n))
    n = len(truth)
    assert n == 2 * n_per
    truth = np.array(truth)
    ids = tuple(f"r{i:03d}" for i in range(n))
    top = np.where(right, truth, 2)
    probs = np.eye(K)[top]
    dataset = Dataset(
        SPACE,
        ("q",),
        tuple(
            Record(ids[i], "AP", sexes[i], 40.0, True, SPACE.causes[truth[i]], ("yes",), "x")
            for i in range(n)
        ),
    )
    b = Bundle(
        set_name=OUTER,
        label_space=SPACE,
        fold_scheme_hash="t",
        record_ids=ids,
        truth=truth,
        probs={"X": probs},
        runs={},
        sites=("AP",) * n,
        narrative_words=np.full(n, 5),
    )
    index, names = subgroups.attributes(b, dataset)["sex"]
    out = subgroups.by_attribute(b, "sex", index, names, ("X",), 50)
    assert out["groups"] == {"female": 100, "male": 100}
    p = out["pipelines"]["X"]
    gap = p["gaps"]["female minus male"]
    assert gap["raw"]["estimate"] == pytest.approx(0.42 - 0.78)
    assert gap["standardised"]["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert out["standardised_over"] == {"causes": 2, "share_of_cases": 1.0}
    assert p["referred_by_0.4_rule"]["female"]["estimate"] == 0.0


def test_subgroup_contrasts_and_pipelines_name_only_pinned_runs():
    from va.interpret import subgroups

    named = {x for _, a, b in subgroups.CONTRASTS for x in (a, b)} | set(subgroups.PIPELINES)
    assert named <= set(subgroups.RUNS)
    assert all(subgroups.RUNS[r] == SCOPE[r] for r in SCOPE)
