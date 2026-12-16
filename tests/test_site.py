"""The run viewer: summaries hold aggregates only, and the site holds them encrypted with a code."""

from __future__ import annotations

import json
import shutil

import pytest

from twin_fixture import write_data_file
from va.cli import main
from va.cv import run_arm
from va.folds import FoldConfig, build_folds, write_folds
from va.ingest import load_dataset
from va.labels import get_label_space
from va.paths import REPO_ROOT
from va.pipelines.null import NullUniform
from va.report import is_stand_in, summarize_store
from va.site import CRYPTO_SCRIPT, PAGE, SiteError, build_site, decrypt
from va.store import save_arm_run

SPACE = get_label_space("study34")
CODE = "a-test-code-only"
RESULT_COLUMNS = [
    "Scoring",
    "Records",
    "n",
    "Agreement",
    "Coverage",
    "Agreement when answering",
    "CSMF accuracy",
    "CCCSMF",
    "CSMF accuracy (natural)",
    "CCCSMF (natural)",
    "CCC (causes)",
    "ECE",
]
PICK_COLUMNS = ["Fit", "Chosen", "Settings", "Minutes", "Failed candidates", "Warnings"]
LLM_COLUMNS = [
    "Fit",
    "Asked",
    "From cache",
    "Retried",
    "Failed",
    "No narrative",
    "Prompt tokens",
    "Completion tokens",
    "Minutes in backend",
]
RECORD_COLUMNS = ["Record", "Narrative", "Model", "Physician", "Match", "Answer", "Rationale"]
ENGINE_COLUMNS = [
    "Fit",
    "Stage",
    "Training records",
    "Scored",
    "Minutes",
    "Chain draws",
    "Extensions",
    "Converged",
    "Accepted imprecise",
    "Reused",
]
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js encrypts the site")


@pytest.fixture
def store(tmp_path):
    folder = tmp_path / "twin"
    folder.mkdir()
    data = write_data_file(folder / "data.csv")
    (folder / "manifest.yaml").write_text("generator: format-twin\n", encoding="utf-8")
    dataset = load_dataset(data, SPACE)
    ids = dataset.labelled_ids
    config = FoldConfig(n_outer=3, n_inner=2, holdout_fraction=0.2, label_space=SPACE.id)
    assignment = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
    directory = save_arm_run(
        run_arm(lambda: NullUniform(SPACE), dataset, assignment), tmp_path / "results"
    )
    chosen = {"name": "logistic-00", "family": "logistic", "C": 1.0}
    log = {
        "config": {"families": ["logistic", "mlp"], "candidates": [chosen], "search_seed": 0},
        "fits": [
            {
                "fold_id": "outer-0",
                "chosen": chosen,
                "chosen_agreement": 0.5,
                "best_by_family": {"logistic": {"name": "logistic-00", "agreement": 0.5}},
                "scores": {"logistic-00": 0.5},
                "failures": {},
                "warnings": {},
                "best_five": [["logistic-00", 0.5]],
            }
        ],
    }
    (directory / "selection.json").write_text(json.dumps(log), encoding="utf-8")
    explained = {
        "folds": [
            {
                "fold_id": "outer-0",
                "n": 7,
                "pseudo_r2": 0.25,
                "metric": "agreement",
                "baseline": 0.5,
                "groups": [{"group": "3E100", "mean": 0.12, "spread": 0.01}],
                "groups_measured": 250,
                "coefficients": {
                    "family": "logistic",
                    "scale": "per indicator, 0 to 1",
                    "per_cause": {"Malaria": [{"feature": "3E100=yes", "coefficient": 0.7}]},
                },
                "secret": "a key the summary must drop",
            }
        ]
    }
    (directory / "importance.json").write_text(json.dumps(explained), encoding="utf-8")
    # An engine record, as P2 writes beside a run (named after the arm), with one fit accepted as
    # imprecise. The summary keeps its aggregates and never a record.
    engine = {
        "config": {
            "engine": {
                "model": "InSilicoVA",
                "insilicova": {
                    "nsim": 40000,
                    "burnin": 20000,
                    "thin": 5,
                    "seed": 1,
                    "conv_csmf": 0.02,
                    "auto_length": True,
                },
            }
        },
        "engine_fits": 2,
        "seconds": 600.0,
        "folds": [
            {
                "fold_id": "outer-0",
                "stage": "outer",
                "training_records": 20,
                "training_causes": 4,
                "scored_records": 7,
                "records_without_a_row": 0,
                "seconds": 300.0,
                "converged": False,
                "chain_extensions": 2,
                "nsim_effective": 160000,
                "imprecise_causes": ["Pneumonia"],
                "work_dir": "/secret/path",
            },
            {
                "fold_id": "outer-1",
                "stage": "outer",
                "training_records": 20,
                "training_causes": 4,
                "scored_records": 7,
                "records_without_a_row": 0,
                "seconds": 300.0,
                "converged": True,
                "chain_extensions": 0,
                "nsim_effective": 40000,
                "reused": True,
                "work_dir": "/secret/path",
            },
        ],
        "converged": True,
        "allow_imprecise": ["Pneumonia"],
        "imprecise_fits": [{"fold_id": "outer-0", "stage": "outer", "causes": ["Pneumonia"]}],
        "reused_fits": 1,
    }
    (directory / "p0_null_uniform.json").write_text(json.dumps(engine), encoding="utf-8")
    return data, dataset, assignment, tmp_path / "results"


@pytest.fixture
def summary(store):
    data, dataset, assignment, results = store
    return summarize_store(results, dataset, assignment, data_path=data)


def test_a_summary_holds_the_run_its_scores_and_selection_but_no_record_id(store, summary):
    _, dataset, assignment, _ = store
    [run] = summary["runs"]
    assert (run["model_id"], run["stand_in"], summary["format"]) == (
        "P0_null_uniform",
        True,
        "va-runs-1",
    )
    assert [r["policy"] for r in run["results"]] == ["answer-always", "anchor-0.4"]
    outer = len(dataset.labelled_ids) - len(assignment.holdout_ids)
    assert run["results"][0]["outer"]["n"] == outer
    assert run["results"][0]["holdout"]["n"] == len(assignment.holdout_ids)
    assert run["fits"][0]["best_by_family"]["logistic"]["name"] == "logistic-00"
    assert "best_five" not in run["fits"][0]
    text = json.dumps(summary)
    assert [r for r in dataset.record_ids if r in text] == []


def test_a_data_file_without_a_stand_in_manifest_is_not_a_stand_in(tmp_path):
    (tmp_path / "data.csv").write_text("sid\n", encoding="utf-8")
    assert is_stand_in(tmp_path / "data.csv") is False
    (tmp_path / "manifest.yaml").write_text("generator: partner-export\n", encoding="utf-8")
    assert is_stand_in(tmp_path / "data.csv") is False


@needs_node
def test_the_site_holds_the_summary_encrypted_and_never_the_code(summary, tmp_path):
    site = build_site(summary, tmp_path / "site", CODE)
    assert sorted(p.name for p in site.iterdir()) == [".nojekyll", "data.enc", "index.html"]
    assert not (site / "records").exists()
    envelope = (site / "data.enc").read_bytes()
    assert b"P0_null_uniform" not in envelope
    assert all(CODE.encode() not in path.read_bytes() for path in site.iterdir())
    assert json.loads(decrypt(envelope, CODE)) == json.loads(json.dumps(summary))
    with pytest.raises(SiteError, match="wrong code"):
        decrypt(envelope, "not-the-code")


@needs_node
def test_each_runs_records_go_in_their_own_file_and_leave_with_the_next_build(summary, tmp_path):
    records = {
        "format": "va-records-1",
        "generated_at": "now",
        "runs": {
            "abc": {"rows": [{"record_id": "SA-00001"}]},
            "def": {"rows": [{"record_id": "SA-00002"}]},
        },
    }
    site = build_site(summary, tmp_path / "site", CODE, records=records)
    assert sorted(p.name for p in (site / "records").iterdir()) == ["abc.enc", "def.enc"]
    sealed = (site / "records" / "abc.enc").read_bytes()
    assert b"SA-00001" not in sealed
    opened = json.loads(decrypt(sealed, CODE))
    assert opened["format"] == "va-records-1" and opened["run"] == records["runs"]["abc"]
    # data.enc stays aggregates only: the record id is not in it.
    assert "SA-00001" not in decrypt((site / "data.enc").read_bytes(), CODE).decode("utf-8")
    build_site(summary, tmp_path / "site", CODE, overwrite=True)
    assert not (site / "records").exists()


def test_va_site_build_refuses_the_records_table_for_a_label_space_that_is_not_public(
    store, tmp_path, monkeypatch, capsys
):
    args = _site_args(store, tmp_path)
    monkeypatch.setenv("VA_SITE_CODE", CODE)
    assert main([*args, "--records"]) == 1
    assert "public label space" in capsys.readouterr().err
    assert not (tmp_path / "site").exists()


@needs_node
def test_each_build_encrypts_with_a_fresh_salt_and_iv(summary, tmp_path):
    first = json.loads((build_site(summary, tmp_path / "a", CODE) / "data.enc").read_bytes())
    second = json.loads((build_site(summary, tmp_path / "b", CODE) / "data.enc").read_bytes())
    assert first["salt"] != second["salt"] and first["iv"] != second["iv"]
    assert first["iterations"] >= 600_000


@needs_node
def test_the_site_is_built_outside_the_repository_and_not_over_another(summary, tmp_path):
    with pytest.raises(SiteError, match="inside the repository"):
        build_site(summary, REPO_ROOT / "site-must-not-be-built-here", CODE)
    build_site(summary, tmp_path / "site", CODE)
    with pytest.raises(SiteError, match="already holds a site"):
        build_site(summary, tmp_path / "site", CODE)
    build_site(summary, tmp_path / "site", CODE, overwrite=True)


def _site_args(store, tmp_path):
    data, _, assignment, results = store
    folds, _ = write_folds(assignment, tmp_path / "folds_v1.csv")
    args = ["site", "build", "--data", str(data), "--label-space", SPACE.id, "--folds", str(folds)]
    return [*args, "--results", str(results), "--out", str(tmp_path / "site")]


@needs_node
def test_va_site_build_takes_the_code_from_the_environment_and_never_prints_it(
    store, tmp_path, monkeypatch, capsys
):
    args = _site_args(store, tmp_path)
    monkeypatch.setenv("VA_SITE_CODE", CODE)
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "P0_null_uniform config" in printed and "[stand-in: not results]" in printed
    assert CODE not in printed
    [run] = json.loads(decrypt((tmp_path / "site" / "data.enc").read_bytes(), CODE))["runs"]
    assert run["model_id"] == "P0_null_uniform"
    assert main(args) == 1
    assert "already holds a site" in capsys.readouterr().err
    assert main([*args, "--overwrite"]) == 0


def test_va_site_build_without_a_code_or_a_terminal_writes_nothing(
    store, tmp_path, monkeypatch, capsys
):
    args = _site_args(store, tmp_path)
    monkeypatch.delenv("VA_SITE_CODE", raising=False)
    assert main(args) == 2
    assert "set VA_SITE_CODE" in capsys.readouterr().err
    assert not (tmp_path / "site").exists()


def test_an_empty_code_is_refused(summary, tmp_path):
    with pytest.raises(SiteError, match="code is empty"):
        build_site(summary, tmp_path / "site", "")


def test_the_page_and_the_encryption_script_agree_and_the_page_injects_no_html():
    page = PAGE.read_text(encoding="utf-8")
    script = CRYPTO_SCRIPT.read_text(encoding="utf-8")
    for token in ('"va-site-1"', '"PBKDF2"', '"SHA-256"', '"AES-GCM"', "length: 256"):
        assert token in page and token in script, token
    assert '"va-runs-1"' in page
    assert "innerHTML" not in page and "eval(" not in page


def test_the_page_explains_the_pipeline_the_columns_and_the_empty_narrative_rule():
    page = PAGE.read_text(encoding="utf-8")
    assert '"P4.1": { title: "Frozen embedding + classifier"' in page
    assert "Embeddings of the narrative unchanged during training + classifier" in page
    assert "function info(text)" in page and 'role: "tooltip"' in page
    for column in RESULT_COLUMNS + PICK_COLUMNS + ENGINE_COLUMNS + LLM_COLUMNS:
        assert f'"{column}": "' in page, column
    assert "function engineRecord(run)" in page and "const ENGINE_TIPS" in page
    assert "function promptedModel(run)" in page and "const LLM_TIPS" in page
    assert "function recordsSection(run)" in page and "const RECORD_TIPS" in page
    # The fusion arms are named, with their sample prompts and the per-fit selection table.
    for token in (
        '"P6.2.1": { title:',
        '"P6.2.2": { title:',
        "l.sample_prompts",
        "l.verbalisation",
        "f.csmf_resampled",
        'verbalisation: "Verbalisation rule"',
    ):
        assert token in page, token
    assert '"va-records-1"' in page and "fetch(`records/${configHash}.enc`" in page
    for column in RECORD_COLUMNS:
        assert f'"{column}": "' in page, column
    for name in ("FOLD_TIP", "NO_NARRATIVE_TIP", "NO_NARRATIVE_RULES", "ANCHOR_STUDY_URL"):
        assert f"const {name}" in page, name
    assert "https://doi.org/10.1371/journal.pgph.0006223" in page
    assert "Nabukalu" in page and "function runNote()" in page


def test_the_page_lists_the_pipelines_in_a_sortable_table_instead_of_a_dropdown():
    page = PAGE.read_text(encoding="utf-8")
    # The table replaces the Pipeline dropdown; the Run dropdown stays, under the table.
    assert 'id="pipeline"' not in page and '$("pipeline")' not in page
    assert '<div id="overview"></div>' in page and '<select id="run"></select>' in page
    assert (
        page.index('<div id="overview">')
        < page.index('id="run-picker"')
        < page.index('<div id="content">')
    )
    for label in (
        "Pipeline",
        "Method/Model",
        "Prompt",
        "Thinking mode",
        "Decoding",
        "Records",
        "Agreement",
        "Coverage",
        "CSMF accuracy",
        "CCCSMF",
        "ECE",
    ):
        assert f'label: "{label}"' in page, label
    # CSMF accuracy and CCCSMF are the resampled figures, the ones the hypotheses use.
    assert 'key: "csmf_shown", label: "CSMF accuracy"' in page
    assert 'key: "cccsmf_shown", label: "CCCSMF"' in page
    # A switch picks the CSMF formula: resampled (ours, the default, what H5 is decided on) or
    # the natural composition (Chu 2025); its tip states both, and the column tips follow it.
    assert (
        'const CSMF_FORMULAS = { resampled: "Resampled (ours)", natural: "Natural (Chu 2025)" };'
        in page
    )
    assert 'picker("CSMF formula", CSMF_FORMULA_TIP, "csmf-formula"' in page
    assert "natural ? m.csmf_accuracy : m.csmf_accuracy_resampled" in page
    assert "Flaxman" in page and "500 random cause mixes" in page and 'csmf: "resampled"' in page
    # Best agreement first, on answer-always over the pooled outer folds, and its row selected.
    assert (
        'const VIEW = { policy: DEFAULT_POLICY, csmf: "resampled", records: "outer", '
        'axes: "zoom", compare: "", arm: "", pipeline: "", level: "", '
        'sort: "agreement", descending: true, selected: null };' in page
    )
    assert 'const DEFAULT_POLICY = "answer-always";' in page
    assert "VIEW.selected = sortedRows()[0].id;" in page
    assert "Click a row to see the run." in page
    # Every column sorts, and a learned arm is named by the family its selection kept.
    assert "function sortBy(column)" in page and '"aria-sort"' in page
    assert "function methodOf(run, base, tag)" in page and 'fit.fold_id === "holdout-model"' in page
    # The two switches explain their options, and the record sets say why they have their sizes.
    assert "const SCORING_TIP" in page and "function recordSetTip()" in page
    assert 'picker("Scoring", SCORING_TIP, "scoring"' in page
    assert 'picker("Records", recordSetTip(), "record-set"' in page
    # The confirmation set is shown again since the interpretability freeze (2026-11-21), with
    # the overview on the pooled outer folds; one switch brings both back.
    assert "const SHOW_CONFIRMATION_SET = true;" in page and 'records: "outer"' in page
    assert '...(SHOW_CONFIRMATION_SET ? [["confirmation set", result.holdout]] : [])' in page
    assert 'table.rows.filter((r) => r.fold !== "holdout")' in page
    assert "${d.labelled - d.holdout} records" in page and "${d.holdout} records, one fifth" in page
    # One row per pipeline and prompt version, so v1 and v2 sit side by side.
    assert (
        "const rowKeyOf = (run) => `${run.model_id}|${promptVersionOf(run)}|"
        "${thinkingOf(run)}|${decodingOf(run)}`;" in page
    )
    # The Thinking mode column: n/a, on or off, with Google's description linked.
    # Script-level constants are read at load: the URL must be defined before the tips that use it.
    assert page.index("const THINKING_URL") < page.index("const OVERVIEW_TIPS")
    assert (
        'label: "Thinking mode"' in page
        and 'const THINKING_URL = "https://ai.google.dev/gemma/docs/capabilities/thinking"' in page
    )
    assert '"Thinking mode": "Whether the model was allowed to reason privately' in page
    assert "function runsOf(rowKey)" in page and ".map(rowKeyOf)" in page
    # The P6.1 options as run under the A6 rule stay in the store, not in the table.
    assert 'new Set(["P6.1.1", "P6.1.2", "P6.1.3", "P6.1.4", "P6.1.0-trained"])' in page
    assert "DATA.runs.filter((run) => !HIDDEN_FROM_TABLE.has(run.model_id))" in page
    # P6.1.6 is outside H1-H5: said in its title, its card, its table row and its chart tooltip.
    assert (
        '"P6.1.6": { title: "Learned fusion: P3 + P4.1, CPU only (exploratory, outside H1–H5)"'
        in page
    )
    assert 'text: "Exploratory, outside H1–H5: never tested as a hypothesis' in page
    assert '"P6.1.6": ["exploratory", "Exploratory: outside H1–H5.' in page
    assert 'class: "row-note", title: noDocs(ROW_NOTES[row.run.model_id][1])' in page
    assert 'if (ROW_NOTES[id]) after += " " + ROW_NOTES[id][1];' in page
    # P6.1.7 and its new input P4.2-e2b-cpu are outside H1-H5 too (p6-1-7-e2b-cpu). The notes are
    # keyed by model id, so the E2B row is tagged and P4.2's row, which shares its base, is not.
    assert (
        '"P6.1.7": { title: "Learned fusion: P3 + P4.1 + Gemma 4 E2B, CPU only (exploratory, '
        'outside H1–H5)"' in page
    )
    assert '"P4.2-e2b-cpu": { title: "LoRA-tuned LLM classifier: Gemma 4 E2B on a CPU' in page
    assert '"P6.1.7": ["exploratory", "Exploratory: outside H1–H5.' in page
    assert '"P4.2-e2b-cpu": ["exploratory", "Exploratory: outside H1–H5.' in page
    assert '"P4.2": ["exploratory"' not in page
    assert '"P4.2-e2b-cpu": "Gemma 4 E2B, LoRA + classification layer, CPU" };' in page
    assert "if (RUN_METHODS[run.model_id]) return RUN_METHODS[run.model_id];" in page
    assert '  } else if (id === "P4.2-e2b-cpu") {' in page
    # Exploratory pipelines are marked in purple: a bar on the table row, a border on the
    # chart mark, the tag, a bar on the tooltip, and a legend entry right after Narrative.
    assert "--explore: #7f2fa8;" in page and "--explore: #d08ad9;" in page
    assert "#b7791f" not in page  # the old amber tag colour is gone
    assert "tr.exploratory > td:first-child { box-shadow: inset 4px 0 0 var(--explore); }" in page
    assert 'class: ROW_NOTES[row.run.model_id] ? "pick exploratory" : "pick"' in page
    # On the chart the mark itself gets a purple border instead of the white one (no extra ring).
    assert '{ class: ROW_NOTES[p.run.model_id] ? "dot exploratory" : "dot",' in page
    assert (
        ".scatter .dot.exploratory, .scatter .dot.exploratory .box { stroke: var(--explore);"
        in page
    )
    assert "explore-ring" not in page
    # Training time: a row after Compute used, only where the store records it.
    assert '...(training ? [["Training time", training]] : [])' in page
    assert "if (run.llm) return null;" in page  # prompted pipelines do not train
    # The choice sentence: the final model's combiner (or rule), the five scored fits' picks, and
    # "A6 rule" as a link whose hover box (with an [x], closing when the pointer leaves) gives the
    # rule as the row ran it, in four points.
    assert (
        "${label} in the final model: ${first}. "
        "In the ${words[outer.length] || outer.length} scored fits" in page
    )
    assert "Each was the highest-agreement ${kind} ${within} (the `" in page
    assert 'choice = choiceParts(run, "combiner");' in page
    assert page.count('choice = choiceParts(run, "rule");') == 2  # P6.2 and P3.2
    assert 'const link = el("a", { href: "#", class: "a6-link" }, "A6 rule");' in page
    assert 'link.addEventListener("mouseenter", () => openA6Box(link, points));' in page
    assert 'el("button", { class: "a6-close", type: "button", "aria-label": "Close" }, "×")' in page
    assert 'box.addEventListener("mouseleave", () => { closeA6Box(); hideTipSoon(null); });' in page
    assert "One is soft voting (the average of the inputs, nothing fitted)." in page
    assert "Soft voting is not among them." in page
    assert (
        "the five inner folds for an outer-fold fit, and the five outer folds for the final model"
        in page
    )
    assert "If no candidate meets this, the one with the highest CSMF accuracy is taken." in page
    assert "A tie goes to the earlier family, then the lower setting number." in page
    # A chart point's tip stays open while the pointer moves into it.
    assert 'hit.addEventListener("mouseleave", () => hideTipSoon(hit));' in page
    # Tooltips never cite the docs.
    assert 'const noDocs = (text) => String(text).replace(/\\s*\\(docs\\/[^)]*\\)/g, "");' in page
    assert "title: noDocs(ROW_NOTES[row.run.model_id][1])" in page
    assert '"aria-label": "What this means: " + noDocs(text)' in page
    assert "chosenSummary" not in page and "Rule chosen in each fold" not in page
    # A fusion's training time adds its inputs that train and have a recorded time (the E2B
    # input's 75 h for P6.1.7), names the inputs with no recorded time, skips prompted inputs,
    # and never adds GPU-hours to CPU hours.
    assert (
        '"P4.2-e2b-cpu": { cpuSeconds: 75.0 * 3600, detail: "31 fits; Apple M2 Max, 8 threads", '
        'name: "Gemma 4 E2B input" },' in page
    )
    assert "if (r && r.llm) continue; // a prompted input does not train" in page
    assert "+ combiner search ${hoursText(combiner)}`);" in page
    assert "`${hoursText(combiner)} on a CPU (combiner search)`" in page
    assert '(missing.length ? `; ${listed(missing)} not recorded` : "")' in page
    assert "inputs trained in their own runs" not in page
    # The chart is 10% taller than it was (450 / 540).
    assert "const height = narrow ? 495 : 594;" in page
    assert "#tip.exploratory { border-left: 4px solid var(--explore); }" in page
    assert '"Exploratory, outside H1–H5"' in page
    assert 'const at = present.indexOf("narrative");' in page
    # A chart point's tip: the title, then Agreement, CSMF accuracy and Compute used as rows,
    # then the text without the figures.
    assert (
        'pointTip(p, [["Agreement", fmt(p.scores.agreement)], '
        "[csmfLabel, fmt(p.scores.csmf_shown)]])" in page
    )
    assert 'rows: [...rows, ["Compute used", computeOf(run)],' in page
    # Compute used: where it runs and what on-premises use needs; a fusion counts its inputs.
    assert 'cpu: "runs on premises on a CPU",' in page
    assert 'gpu: "needs a GPU to run on premises",' in page
    assert 'api: "not on premises: records go to an external API",' in page
    assert '"P4.2-e2b-cpu": { kind: "cpu", note: "CPU (fine-tuned on a CPU, no GPU)" }' in page
    assert '${kinds.length === 1 ? " only" : ""}, incl. inputs`' in page
    # The Prompt column links to the prompt text in a window over the page.
    assert '<dialog id="prompt-modal"' in page and "function showPrompt(run)" in page
    assert "l.prompt_text.system" in page and "dialog.showModal()" in page
    # Stand-in numbers are marked above the table too, not only in a run's details.
    assert page.count("These numbers are not results and must never be reported.") == 2


def test_a_summary_carries_a_link_to_the_data_file_only_when_one_is_given(store):
    data, dataset, assignment, results = store
    plain = summarize_store(results, dataset, assignment, data_path=data)
    assert plain["runs"][0]["data"]["url"] is None
    linked = summarize_store(
        results, dataset, assignment, data_path=data, data_url="https://drive.example/twin.csv"
    )
    assert linked["runs"][0]["data"]["url"] == "https://drive.example/twin.csv"
    assert linked["runs"][0]["data"]["file"] == data.name


def test_a_summary_carries_what_each_fit_leaned_on_and_drops_anything_else(summary):
    [run] = summary["runs"]
    [fold] = run["explanations"]
    assert fold["fold_id"] == "outer-0"
    assert fold["pseudo_r2"] == 0.25
    assert fold["groups"] == [{"group": "3E100", "mean": 0.12, "spread": 0.01}]
    assert fold["coefficients"]["scale"] == "per indicator, 0 to 1"
    assert "secret" not in fold  # only the keys the page knows about travel


def test_a_run_without_an_importance_log_simply_has_none(store, tmp_path):
    data, dataset, assignment, results = store
    [directory] = results.glob("*/*/*")
    (directory / "importance.json").unlink()
    summary = summarize_store(results, dataset, assignment, data_path=data)
    assert summary["runs"][0]["explanations"] == []


def test_the_page_shows_what_a_fit_leaned_on():
    page = PAGE.read_text(encoding="utf-8")
    assert "function explanations(run)" in page
    assert "const EXPLAIN_TIPS" in page and "const EXPLAIN_NOTE" in page
    for column in ("Pseudo-R²", "Mean drop", "Folds", "Question"):
        assert f'"{column}": "' in page, column
    # The honesty line travels with the numbers.
    assert "not causes" in page and "not clinical validation" in page


@needs_node
def test_the_pages_script_parses(tmp_path):
    """A token check cannot see a broken statement; a parser can. The page is one script, so a
    syntax error anywhere stops the whole viewer, including the sign-in form."""
    import re
    import subprocess

    html = PAGE.read_text(encoding="utf-8")
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    module = tmp_path / "page.mjs"
    module.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [shutil.which("node"), "--check", str(module)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_a_summary_carries_the_engine_record_as_aggregates_only(summary):
    [run] = summary["runs"]
    engine = run["engine"]
    assert engine["fits"] == 2 and engine["converged"] is True and engine["reused_fits"] == 1
    assert engine["allow_imprecise"] == ["Pneumonia"]
    assert engine["imprecise_fits"] == [
        {"fold_id": "outer-0", "stage": "outer", "causes": ["Pneumonia"]}
    ]
    assert engine["settings"]["insilicova"]["nsim"] == 40000
    assert [f["nsim_effective"] for f in engine["folds"]] == [160000, 40000]
    assert (
        engine["folds"][0]["imprecise_causes"] == ["Pneumonia"]
        and engine["folds"][1]["reused"] is True
    )
    assert "work_dir" not in engine["folds"][0]
    assert "secret" not in json.dumps(summary)


def test_a_prompted_arm_record_is_summarised_as_aggregates_and_the_prompt_text(tmp_path):
    from va.report import _llm_record

    assert _llm_record(tmp_path) is None
    (tmp_path / "p5.json").write_text(
        json.dumps(
            {
                "config": {
                    "prompt": {"file": "prompts/p5_v1.txt", "version": "p5_v1", "hash": "abc"},
                    "model": "m",
                    "revision": "rev",
                    "decoding": {
                        "temperature": 0.0,
                        "seed": 0,
                        "max_tokens": 1000,
                        "retry_max_tokens": 2000,
                    },
                    "schema_hash": "s",
                    "max_causes": 5,
                    "no_narrative": "uniform",
                    "failed_answer": "retry once at retry_max_tokens, then uniform",
                    "inputs": "narrative only",
                },
                "prompt_text": {
                    "system": "You are a physician.",
                    "user": "Narrative:\n{narrative}",
                },
                "backend": {"served_models": ["m"], "fingerprints": ["vllm-0.29.0-x"]},
                "fits": [
                    {
                        "fold_id": "outer-0",
                        "asked": 40,
                        "cached": 0,
                        "retried": 1,
                        "failed": 0,
                        "no_narrative": 2,
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "backend_seconds": 12.0,
                        "fingerprints": ["vllm-0.29.0-x"],
                        "served_models": ["m"],
                    },
                ],
                "totals": {
                    "asked": 40,
                    "cached": 0,
                    "retried": 1,
                    "failed": 0,
                    "no_narrative": 2,
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "backend_seconds": 12.0,
                    "fingerprints": ["vllm-0.29.0-x"],
                    "served_models": ["m"],
                },
                "seconds": 30.0,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "repeatability.json").write_text(
        json.dumps(
            {
                "records": 6,
                "passes": [0, 1, 2],
                "pairs": [],
                "top_cause_same_min": 1.0,
                "mean_mass_moved_max": 0.0,
                "config": {"secret": "x"},
            }
        ),
        encoding="utf-8",
    )
    record = _llm_record(tmp_path)
    assert record["prompt"]["version"] == "p5_v1" and record["model"] == "m"
    assert record["sample_prompts"] is None and record["verbalisation"] is None
    assert record["prompt_text"]["system"] == "You are a physician."
    assert record["fits"][0]["asked"] == 40 and "served_models" not in record["fits"][0]
    assert record["totals"]["fingerprints"] == ["vllm-0.29.0-x"]
    assert record["repeatability"]["records"] == 6 and "config" not in record["repeatability"]


def test_a_fusion_run_record_is_read_from_prompted_json_with_its_samples(tmp_path):
    from va.report import _llm_record, prompted_record_path

    assert prompted_record_path(tmp_path) is None
    (tmp_path / "prompted.json").write_text(
        json.dumps(
            {
                "config": {
                    "pipeline": "P6.2.1",
                    "prompt": {"file": "prompts/p6_2_v1.txt", "version": "p6_2_v1", "hash": "h"},
                    "model": "m",
                    "verbalisation": {
                        "rules": [{"rule": "V1", "hash": "a", "questions": 3}],
                        "selection": "agreement within the constraint",
                        "order": "demographics, questionnaire, narrative",
                    },
                },
                "prompt_text": {"system": "s", "user": "{demographics}\n{questionnaire}"},
                "sample_prompts": {"V1": "DEMOGRAPHICS: 58-year-old female, site Example."},
                "constraints": {"outer-0": {"comparator": "P3", "csmf_resampled": 0.65}},
                "fits": [{"fold_id": "outer-0", "chosen": "V1", "asked": 3, "cached": 0}],
                "totals": {"asked": 3},
                "seconds": 1.0,
            }
        ),
        encoding="utf-8",
    )
    assert prompted_record_path(tmp_path).name == "prompted.json"
    record = _llm_record(tmp_path)
    assert record["verbalisation"]["rules"][0]["rule"] == "V1"
    assert record["sample_prompts"]["V1"].startswith("DEMOGRAPHICS")
    assert record["constraints"]["outer-0"]["comparator"] == "P3"
    assert record["fits"][0]["chosen"] == "V1"


@needs_node
def test_the_code_is_typed_once_when_it_opens_the_last_build(
    summary, tmp_path, monkeypatch, capsys
):
    from va import cli

    site = build_site(summary, tmp_path / "site", CODE)
    monkeypatch.delenv("VA_SITE_CODE", raising=False)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)

    def typed(*answers):
        queue = list(answers)
        asked = []

        def ask(prompt):
            asked.append(prompt)
            return queue.pop(0)

        monkeypatch.setattr(cli.getpass, "getpass", ask)
        return asked

    # The same code as the last build: asked once.
    asked = typed(CODE)
    assert cli._site_code(site / "data.enc") == CODE and len(asked) == 1
    # A code that does not open the last build (a typo or a new code): asked twice.
    asked = typed("a-new-code", "a-new-code")
    assert cli._site_code(site / "data.enc") == "a-new-code" and len(asked) == 2
    asked = typed("a-typo", "a-new-code")
    assert cli._site_code(site / "data.enc") is None
    # The first build, with nothing to check against: asked twice.
    asked = typed(CODE, CODE)
    assert cli._site_code(tmp_path / "nothing" / "data.enc") == CODE and len(asked) == 2
    assert CODE not in capsys.readouterr().out


def test_the_chart_compares_a_combined_pipeline_with_its_inputs():
    page = PAGE.read_text(encoding="utf-8")
    # Learned fusions from the run's own inputs; same-model triplets from a fixed list.
    assert "const inputs = ((outputs[0].run.config || {}).inputs || [])" in page
    assert 'questionnaire: { id: "P3.3" }, narrative: { id: "P4.2" }, both: { id: "P6.3" }' in page
    assert 'narrative: { id: `P5-${tag}`, prompt: "p5_v2" }' in page
    # The picker, the faded points, the arrows and the caption.
    assert "comparePicker(rows)," in page and 'lit && !lit.has(p.id) ? "faded" : ""' in page
    assert '"marker-end": "url(#arrowhead)"' in page and "comparisonCaption(compared)" in page
    # The arrows come from the Compare picker only: a click on a point selects its row.
    assert "c.outputs.some((r) => r.id === rowKey)" not in page
    # Marks: questionnaire a circle, narrative a square, both a circle in a square.
    assert 'both: { label: "Both (P6, P7)", shape: "boxed" }' in page


def test_the_filters_dim_what_is_outside_an_arm_or_a_pipeline():
    page = PAGE.read_text(encoding="utf-8")
    # Arms as in the workbook, with names; a pipeline is its id, every row of it.
    assert 'A6: "Fusion of questionnaire and narrative (primary)"' in page
    assert 'return match ? `A${match[1]}` : "";' in page
    assert "(!VIEW.pipeline || row.pipeline === VIEW.pipeline)" in page
    # Dimmed, never hidden: in the chart and in the table.
    assert 'filterActive() && !matchesFilter(p) ? "dimmed" : ""' in page
    assert 'if (filterActive() && !matchesFilter(row)) tr.classList.add("dimmed");' in page
    # An arm narrows the pipeline list and clears a pipeline outside it.
    assert 'armOf(VIEW.pipeline) !== VIEW.arm) VIEW.pipeline = "";' in page


def test_the_page_scores_at_a_cause_grouping_and_shows_each_runs_levels(summary):
    # A label space without groupings carries no levels, and the page then shows neither part.
    assert summary["runs"][0]["results"][0]["levels"] == []
    page = PAGE.read_text(encoding="utf-8")
    assert 'picker("Cause grouping", GROUPING_TIP, "cause-grouping"' in page
    assert "if (!levels.length) return null;" in page
    assert "return level ? level[VIEW.records] : null;" in page
    assert 'section("By cause grouping"' in page and "Table 3.6" in page
    assert "H1 and H5, and the target area against P3, are decided on the 34 causes" in page
    for column in ('key: "top5"', 'key: "kappa"', 'key: "f1_weighted"'):
        assert column in page


def test_a_summary_without_saved_tests_carries_none(summary):
    assert summary["hypothesis_tests"] is None


def test_the_confirmation_table_shows_only_with_the_switch_and_saved_figures():
    page = PAGE.read_text(encoding="utf-8")
    assert "function confirmationTable(record)" in page
    assert "if (!SHOW_CONFIRMATION_SET || !conf) return null;" in page
    assert "    confirmationTable(record)," in page
    assert "decides nothing, and the verdicts above stand on the pooled outer folds." in page


def test_each_runs_confusion_matrices_count_the_deaths_its_agreement_counts(summary):
    """One matrix per set and level, under "answer always": the diagonal over the deaths is the
    agreement the summary reports there, and the rows hold every death scored."""
    [run] = summary["runs"]
    confusion = run["confusion"]
    assert confusion["policy"] == "answer-always"
    result = next(r for r in run["results"] if r["policy"] == confusion["policy"])
    reports = {"": result, **{level["key"]: level for level in result["levels"]}}
    assert [level["key"] for level in confusion["levels"]] == list(reports)
    for level in confusion["levels"]:
        assert len(level["causes"]) == len(set(level["causes"]))
        for name in ("outer", "holdout"):
            matrix, report = level[name], reports[level["key"]][name]
            assert (matrix is None) == (report is None)
            if matrix is None:
                continue
            assert len(matrix) == len(level["causes"])
            deaths = sum(map(sum, matrix))
            assert deaths == report["n"]
            assert sum(matrix[i][i] for i in range(len(matrix))) / deaths == report["agreement"]


@needs_node
def test_the_page_writes_the_confusion_matrices_as_an_excel_file_with_a_tab_per_run(
    summary, tmp_path
):
    """The page's own Excel writer (between CM-BEGIN and CM-END), run in Node on a summary: a
    valid .xlsx whose tabs are About and one per run, with the matrices' counts in place."""
    import re
    import subprocess
    import zipfile
    from xml.etree import ElementTree

    html = PAGE.read_text(encoding="utf-8")
    part = re.search(r"// CM-BEGIN.*?\n(.*)// CM-END", html, re.S).group(1)
    runs = summary["runs"] * 2  # two runs with one model id: the second tab gets a suffix
    driver = (
        f"const runs = {json.dumps(runs)};\n"
        "const blob = confusionWorkbook(runs, { withHoldout: true, generated: 'now' });\n"
        "blob.arrayBuffer().then((b) => process.stdout.write(Buffer.from(b)));\n"
    )
    script = tmp_path / "workbook.mjs"
    script.write_text(part + driver, encoding="utf-8")
    result = subprocess.run([shutil.which("node"), str(script)], capture_output=True, check=True)
    path = tmp_path / "matrices.xlsx"
    path.write_bytes(result.stdout)

    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as book:
        assert book.testzip() is None
        for name in book.namelist():
            if name.endswith((".xml", ".rels")):
                ElementTree.fromstring(book.read(name))  # every part is well-formed XML
        sheets = ElementTree.fromstring(book.read("xl/workbook.xml")).findall(".//m:sheet", ns)
        model = runs[0]["model_id"]
        assert [s.get("name") for s in sheets] == ["About", model, f"{model}-2"]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet2.xml"))

    def text(cell):
        value = cell.find("m:v", ns)
        return value.text if value is not None else "".join(cell.itertext())

    rows = [[text(c) for c in row.findall("m:c", ns)] for row in sheet.findall(".//m:row", ns)]
    level = runs[0]["confusion"]["levels"][0]
    matrix = level["outer"]
    header = rows.index(
        ["True cause \\ assigned cause", *level["causes"], "Total", "Correct", "Share correct"]
    )
    assert rows[header - 2] == [f"Pooled outer folds, {level['label']}"]
    for i, counts in enumerate(matrix):
        row = rows[header + 1 + i]
        assert row[0] == level["causes"][i]
        assert [int(v) for v in row[1 : 1 + len(counts)]] == counts
        assert int(row[1 + len(counts)]) == sum(counts)
    assert any(r and r[0] == f"Confirmation set (holdout), {level['label']}" for r in rows) == (
        level["holdout"] is not None
    )


def test_a_dots_tip_links_its_confusion_matrix_and_the_tests_section_offers_the_excel_file():
    html = PAGE.read_text(encoding="utf-8")
    assert "if (run.confusion) parts.push(" in html and "confusionLink(run)" in html
    assert '"Confusion matrix"' in html
    assert "Download the confusion matrices (Excel)" in html
    tests_section = html[html.index('"How to read this"') :]
    assert tests_section.index("confusionDownloadLink()") < tests_section.index(
        "function confirmationTable"
    )


@needs_node
def test_an_open_build_writes_the_summary_unencrypted_and_keeps_the_records_locked(
    summary, tmp_path
):
    """Decision viewer-open-summaries: data.json is the summary as it is, readable without a
    code; the record tables stay encrypted with it; a site never holds both forms."""
    records = {
        "format": "va-records-1",
        "generated_at": "now",
        "runs": {"abc": {"rows": [{"record_id": "SA-00001"}]}},
    }
    site = build_site(summary, tmp_path / "site", CODE, records=records, open_summary=True)
    assert json.loads((site / "data.json").read_text(encoding="utf-8")) == summary
    assert not (site / "data.enc").exists()
    sealed = (site / "records" / "abc.enc").read_bytes()
    assert b"SA-00001" not in sealed
    assert json.loads(decrypt(sealed, CODE))["run"] == records["runs"]["abc"]
    # Back to a locked build: the open summary goes.
    build_site(summary, site, CODE, overwrite=True)
    assert (site / "data.enc").exists() and not (site / "data.json").exists()
    build_site(summary, site, None, overwrite=True, open_summary=True)
    assert (site / "data.json").exists() and not (site / "data.enc").exists()


def test_an_open_build_needs_no_code_but_record_tables_still_do(summary, tmp_path):
    build_site(summary, tmp_path / "open", None, open_summary=True)
    records = {"format": "va-records-1", "generated_at": "now", "runs": {"abc": {"rows": []}}}
    with pytest.raises(SiteError, match="encrypted with the code"):
        build_site(summary, tmp_path / "locked", None, records=records, open_summary=True)
    with pytest.raises(SiteError, match="code is empty"):
        build_site(summary, tmp_path / "plain", None)


def test_va_site_build_open_asks_for_no_code_without_record_tables(
    store, tmp_path, monkeypatch, capsys
):
    args = _site_args(store, tmp_path)
    monkeypatch.delenv("VA_SITE_CODE", raising=False)
    assert main([*args, "--open"]) == 0
    assert "data.json (open: anyone with the link)" in capsys.readouterr().out
    assert [
        run["model_id"] for run in json.loads((tmp_path / "site" / "data.json").read_text())["runs"]
    ] == ["P0_null_uniform"]


def test_the_page_opens_data_json_without_a_code_and_asks_for_it_only_for_records():
    html = PAGE.read_text(encoding="utf-8")
    assert '<meta name="robots" content="noindex, nofollow">' in html
    assert '<section id="login" class="card" hidden>' in html
    script = html[html.index("<script>") :]
    assert script.index('fetch("data.json"') < script.index('fetch("data.enc"')
    assert "That code does not open the records table." in script
    assert "loadRecords(run.config_hash, CODE === null ? codeField.value : CODE)" in script
