"""P6.1.3's components: P4.1's classifier on embeddings, the combiner, the hosted prompt, and the
worker that runs each component in its own process. Nothing here calls a hosted model."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from classifier_cases import SPACE as TWIN_SPACE
from classifier_cases import XGBOOST, fit, package_of
from twin_fixture import write_data_file
from va import package as pkg
from va.adapters import classifier, combiner, hosted
from va.adapters.embedder import Embeddings
from va.classifiers import fit_model
from va.embeddings import MODEL_FILES, EmbedderSpec, EmbeddingCache
from va.ingest import load_dataset
from va.labels import get_label_space
from va.llm import LLMError, Reply, answer_schema, load_prompt, schema_hash
from va.package import Column, Component, InputFile, PackageError, write_package
from va.paths import REPO_ROOT
from va.pipelines.p4_1_embedding import FrozenEmbeddingClassifier
from va.verbalize import RawVerbaliser, read_raw_codebook
from va.worker import run_pipeline

SPACE = get_label_space("phmrc_adult_gs34")
CAUSES = SPACE.causes


def _write(folder, components, inputs, final):
    folder.mkdir(parents=True, exist_ok=True)
    return write_package(
        folder,
        name="test",
        pipeline="P-test",
        label_space=SPACE,
        inputs=inputs,
        components=components,
        final=final,
        abstention={"rule": "anchor-0.4", "threshold": 0.4},
        card={},
        requirements={"internet": False, "gpu": False},
        provenance={},
    )


MAIN = InputFile(
    "main",
    "main_template.csv",
    "",
    (Column("sid", "id"), Column("narrative", "text")),
)


# P4.1's classifier on embeddings


class _Spec:
    spec = EmbedderSpec()


def _p4_1_arm(tmp_path):
    arm = FrozenEmbeddingClassifier(SPACE, embedder=_Spec(), cache=EmbeddingCache(tmp_path / "c"))
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(60, 1024)).astype(np.float32)
    labels = [CAUSES[i % 3] for i in range(60)]
    arm.model = fit_model(XGBOOST, vectors, labels, CAUSES, seed=0)
    arm.prior = np.full(len(SPACE), 1 / len(SPACE))
    return arm, vectors


def test_the_embedding_classifier_uses_the_model_for_narratives_and_the_prior_otherwise(tmp_path):
    from va.adapters import embedder

    arm, vectors = _p4_1_arm(tmp_path)
    folder = tmp_path / "package"
    folder.mkdir()
    e5 = Component(
        "e5",
        "embedder",
        settings={
            "adapter_version": embedder.ADAPTER_VERSION,
            "spec": asdict(EmbedderSpec()),
            "files": {name: "0" * 64 for name in MODEL_FILES},
            "column": "narrative",
            "versions": embedder.library_versions(),
            "python": classifier.python_version(),
        },
        reads=("main",),
    )
    component = classifier.write_p4_1(arm, folder, "p4_1", "e5")
    package = _write(folder, (e5, component), (MAIN,), "p4_1")
    embeddings = Embeddings(("a", "b", "c"), ("a", "c"), vectors[:2])
    probs = classifier.predict_embedding(package, package.component("p4_1"), embeddings)
    assert np.allclose(probs[1], arm.prior)
    assert np.allclose(probs[[0, 2]], arm.model.predict_proba(vectors[:2]))


# The combiner


def _probability_kind(monkeypatch):
    monkeypatch.setitem(pkg.ADAPTERS, "fake-probs", lambda package, component: None)
    monkeypatch.setattr(combiner, "PROBABILITY_KINDS", (*combiner.PROBABILITY_KINDS, "fake-probs"))


def _combiner_settings(kind, name, candidate, present, versions):
    return {
        "adapter_version": combiner.ADAPTER_VERSION,
        "pipeline": "P6.1.3",
        "pipeline_version": "0.1.0",
        "config_hash": "x",
        "combiner": "soft-vote" if kind == "soft-vote" else "trained",
        "candidate": candidate,
        "estimator_kind": kind,
        "estimator_file": name,
        "present": present,
        "inputs": ["A@1", "B@2"],
        "versions": versions,
        "python": classifier.python_version(),
        "implementation_sha256": {},
    }


def _inputs():
    return (
        Component("a", "fake-probs", reads=("main",)),
        Component("b", "fake-probs", reads=("main",)),
    )


def test_soft_voting_averages_its_inputs(tmp_path, monkeypatch):
    _probability_kind(monkeypatch)
    settings = _combiner_settings("soft-vote", None, {"family": "soft_vote"}, list(CAUSES), {})
    vote = Component("vote", "combiner", settings=settings, uses=("a", "b"))
    package = _write(tmp_path / "p", (*_inputs(), vote), (MAIN,), "vote")
    one = np.zeros((2, len(SPACE)))
    one[:, 0] = 1
    two = np.zeros((2, len(SPACE)))
    two[:, 1] = 1
    got = combiner.predict(package, package.component("vote"), [one, two])
    assert np.allclose(got[:, :2], 0.5)


def test_a_trained_combiner_is_saved_and_loaded_as_the_classifier_kind_does(tmp_path, monkeypatch):
    _probability_kind(monkeypatch)
    rng = np.random.default_rng(1)
    features = rng.dirichlet(np.ones(len(SPACE)), size=(80, 2)).reshape(80, -1)
    labels = [CAUSES[i % 4] for i in range(80)]
    model = fit_model(XGBOOST, features, labels, CAUSES, seed=0)
    folder = tmp_path / "p"
    folder.mkdir()
    kind, name = classifier.save_estimator(model, folder, "fuse")
    settings = _combiner_settings(
        kind,
        name,
        asdict(XGBOOST),
        list(model.present),
        classifier.library_versions("xgboost"),
    )
    fuse = Component("fuse", "combiner", files={name: ""}, settings=settings, uses=("a", "b"))
    package = _write(folder, (*_inputs(), fuse), (MAIN,), "fuse")
    got = combiner.predict(
        package, package.component("fuse"), [features[:5, : len(SPACE)], features[:5, len(SPACE) :]]
    )
    assert np.allclose(got, model.predict_proba(features[:5]))
    with pytest.raises(PackageError, match="needs 2 inputs"):
        combiner.predict(package, package.component("fuse"), [features[:5, : len(SPACE)]])


# The hosted prompt (P6.2.2), with a stand-in backend


PROMPT = REPO_ROOT / "prompts" / "p6_2_v2.txt"


@pytest.fixture
def hosted_package(tmp_path):
    codebook = tmp_path / "raw_codebook.csv"
    codebook.write_text(
        "variable,question,type,unit\na2_01,How long did the fever last?,number,days\n"
        "a2_02,Did the decedent have fever?,yes/no,\n",
        encoding="utf-8",
    )
    prompt = load_prompt(PROMPT, CAUSES)
    questions = read_raw_codebook(codebook)
    config = {
        "pipeline": "P6.2.2-claude-opus-5-5",
        "model": "claude-opus-5-5",
        "request_extra": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
        "decoding": {"temperature": 1.0, "seed": 0, "max_tokens": 16000, "retry_max_tokens": 16000},
        "prompt": {"version": "p6_2_v2", "hash": prompt.hash},
        "schema_hash": schema_hash(answer_schema(CAUSES, prompt.answer_fields)),
        "verbalisation": {
            "rules": [{"rule": "R3", "hash": RawVerbaliser("R3", questions, {}).hash}]
        },
    }
    folder = tmp_path / "package"
    folder.mkdir()
    component = hosted.write_p6_2_2(
        config,
        "R3",
        config_hash="h",
        prompt=PROMPT,
        codebook=codebook,
        folder=folder,
        component_id="p6_2_2",
    )
    main = InputFile(
        "main",
        "main_template.csv",
        "",
        tuple(
            Column(n, t)
            for n, t in [
                ("sid", "id"),
                ("site", "text"),
                ("sex", "text"),
                ("age_years", "text"),
                ("narrative", "text"),
            ]
        ),
    )
    raw = InputFile(
        "raw",
        "raw_template.csv",
        "",
        (Column("sid", "id"), Column("a2_01", "text"), Column("a2_02", "text")),
    )
    return _write(folder, (component,), (main, raw), "p6_2_2")


class _Record:
    def __init__(self, rid, narrative="fever and cough for a week"):
        self.record_id, self.sex, self.age_years, self.site = rid, "male", 40.0, "Dar"
        self.narrative = narrative


class _Data:
    def __init__(self, ids):
        self.records = [_Record(r) for r in ids]


def _reply(content, finish="end_turn"):
    return Reply(content, finish, "claude-opus-5-5", None, 100, 20, 0.1)


class _Backend:
    def __init__(self, answers):
        self.answers, self.users = answers, []

    def chat(self, model, system, user, **kwargs):
        self.users.append(user)
        answer = self.answers[self._which(user)]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def _which(self, user):
        for key in self.answers:
            if f"site {key}" in user:
                return key
        return next(iter(self.answers))

    def usage(self):
        return {"requests": len(self.users)}


GOOD = (
    '{"rationale": "fever", "causes": [{"cause": "Malaria", "probability": 0.7}, '
    '{"cause": "Pneumonia", "probability": 0.3}]}'
)


def _run(package, backend, ids=("r1",)):
    data = _Data(ids)
    raw = {r: {"a2_01": "7", "a2_02": "Yes"} for r in ids}
    return hosted.predict(
        package, package.component("p6_2_2"), data, raw, api_key=None, backend=backend
    )


def test_a_good_answer_gives_the_listed_causes_and_the_message_carries_every_part(hosted_package):
    backend = _Backend({"Dar": _reply(GOOD)})
    result = _run(hosted_package, backend)
    row = result.probs[0]
    assert row[SPACE.index("Malaria")] == pytest.approx(0.7)
    assert not result.errors and result.answers["r1"]["causes"]["Malaria"] == 0.7
    user = backend.users[0]
    assert "40-year-old male" in user and "fever and cough for a week" in user
    assert "fever" in user.lower() and "7" in user


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (_reply(GOOD, finish="length"), "cut off at 16000 tokens"),
        (_reply("not json"), "could not be read"),
        (
            LLMError("the hosted backend refused the request (400): bad (request id req_1)"),
            "(400): bad (request id req_1)",
        ),
    ],
)
def test_a_failed_call_gives_no_result_and_keeps_the_error(hosted_package, answer, message):
    result = _run(hosted_package, _Backend({"Dar": answer}))
    assert np.isnan(result.probs[0]).all()
    assert message in result.errors["r1"]


def test_a_refused_key_stops_the_run(hosted_package):
    refused = LLMError("the hosted backend refused the request (401): invalid x-api-key")
    result = _run(hosted_package, _Backend({"Dar": refused}), ids=("r1", "r2", "r3"))
    assert np.isnan(result.probs).all()
    assert any("(401)" in e for e in result.errors.values())
    assert all(hosted.KEY_REFUSED in e for e in result.errors.values())
    assert len(result.errors) == 3


def test_a_refused_key_marks_the_records_still_waiting_as_not_asked(hosted_package, monkeypatch):
    # One worker, so r2 and r3 are still waiting when r1's key is refused and are cancelled.
    # Before the fix the loop called result() on a cancelled future (CancelledError); with more
    # workers that happened only when the threads were slow to start, as on CI.
    monkeypatch.setattr(hosted, "LIVE_CONCURRENCY", 1)
    refused = LLMError("the hosted backend refused the request (401): invalid x-api-key")
    result = _run(hosted_package, _Backend({"Dar": refused}), ids=("r1", "r2", "r3"))
    assert np.isnan(result.probs).all()
    assert "(401)" in result.errors["r1"]
    assert result.errors["r2"] == result.errors["r3"] == f"not asked: {hosted.KEY_REFUSED}"


def test_a_key_refused_by_the_check_sends_no_record(hosted_package):
    class Refused(_Backend):
        def models(self):
            raise LLMError("the hosted backend refused the request (401): invalid x-api-key")

    backend = Refused({"Dar": _reply(GOOD)})
    result = _run(hosted_package, backend, ids=("r1", "r2", "r3"))
    assert backend.users == []  # no record was sent
    assert len(result.errors) == 3
    assert all(e.startswith(hosted.KEY_REFUSED) for e in result.errors.values())


def test_a_key_check_that_fails_otherwise_lets_the_calls_go_on(hosted_package):
    class Offline(_Backend):
        def models(self):
            raise LLMError("the hosted backend did not answer after 3 attempts")

    result = _run(hosted_package, Offline({"Dar": _reply(GOOD)}))
    assert not result.errors


def test_without_a_key_nothing_is_sent(hosted_package):
    with pytest.raises(PackageError, match="key"):
        hosted.predict(
            hosted_package,
            hosted_package.component("p6_2_2"),
            _Data(["r1"]),
            {"r1": {"a2_01": "7", "a2_02": "Yes"}},
            api_key=None,
        )


def test_a_changed_prompt_is_refused_on_load(hosted_package):
    (hosted_package.folder / "p6_2_2" / "prompt.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(PackageError, match="SHA-256"):
        pkg.load_package(hosted_package.folder)


def test_another_model_or_effort_is_refused(hosted_package):
    import yaml

    path = hosted_package.folder / "package.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["components"][0]["settings"]["effort"] = "low"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(PackageError, match="request settings differ"):
        pkg.load_package(hosted_package.folder)


# The worker: each component in its own process


def test_a_pipeline_run_in_worker_processes_equals_a_direct_prediction(tmp_path):
    arm, dataset, data = fit(tmp_path, XGBOOST)
    package = package_of(arm, dataset, tmp_path / "package")
    final = run_pipeline(package, {"main": data}, tmp_path / "run")
    direct = classifier.predict(
        package, package.component("p3"), load_dataset(data, TWIN_SPACE, for_inference=True)
    )
    assert tuple(final["record_ids"]) == direct.record_ids
    assert np.array_equal(final["probs"], direct.probs)


def test_a_failing_worker_names_its_component(tmp_path):
    arm, dataset, data = fit(tmp_path, XGBOOST)
    package = package_of(arm, dataset, tmp_path / "package")
    bad = write_data_file(
        tmp_path / "bad.csv", header=("sid", "narrative"), records=[{"sid": "x", "narrative": "y"}]
    )
    with pytest.raises(Exception, match="p3 \\(classifier\\) failed"):
        run_pipeline(package, {"main": bad}, tmp_path / "run")
