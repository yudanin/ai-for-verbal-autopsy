"""Stage 5 of the format twin: write the files, check them, and record how they were made.

``build_format_twin()`` runs stages 1-4, writes the files to a folder outside the repository,
runs every check listed in docs/stand-ins/format-twin.md against what it wrote, and writes
``manifest.yaml`` with the seed, parameters, input and output checksums and check results. It
refuses to write inside the repository (DATA_POLICY.md: no record-level data in git, synthetic
included) and refuses to overwrite a folder that already has files in it.

Run it as ``va synth format-twin --out <folder>``.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from va.paths import REPO_ROOT, InsideRepositoryError, refuse_inside_repository
from va.population import age_band, in_scope
from va.synth.indicators import (
    ABSENT,
    CROSSWALK_FILE,
    DEFAULT_MAX_REDRAWS,
    DEFAULT_MISSING_RATE,
    MISSING,
    PRESENT,
    SYMPTOM_POSITIONS,
    IndicatorRecord,
    clean,
    decode,
    demographic_values,
    draw_indicators,
    load_crosswalk,
)
from va.synth.inputs import (
    PROBBASE3,
    WHO2012_MAPPING,
    WHO2012_MOCK_EXPORT,
    PinnedArtifact,
    ensure_artifact,
    load_probbase,
)
from va.synth.narratives import (
    DEFAULT_MAX_SYMPTOMS,
    DEFAULT_NEGATION_RATE,
    NarrativeRecord,
    build_narratives,
    cause_terms,
    leakage_violations,
)
from va.synth.narratives import DEFAULT_MISSING_RATE as DEFAULT_NARRATIVE_MISSING_RATE
from va.synth.provenance import (
    Check,
    InputArtifact,
    Manifest,
    OutputFile,
    git_state,
    sha256_file,
)
from va.synth.questionnaire import (
    DONT_KNOW,
    NO,
    NOT_ASKED,
    YES,
    QuestionMap,
    answer_records,
    codebook_rows,
    load_question_map,
    lossy_indicators,
    to_indicators,
)
from va.synth.skeleton import (
    DEFAULT_MAX_AGE,
    REPRODUCTIVE_BANDS,
    UNDETERMINED,
    SkeletonRecord,
    build_skeleton,
    maternal_causes,
)
from va.synth.study_shape import SEXES, SHAPE_FILE, StudyShape, load_study_shape

GENERATOR = "format-twin"
GENERATOR_VERSION = "2.1.0"
DEFAULT_SEED = 20260913

#: One row per death, laid out like IHME's gold-standard file: context columns, one column per
#: WHO 2012 question, and the narrative last.
DATA_FILE = "format_twin_who2012.csv"
CODEBOOK_FILE = "format_twin_who2012_codebook.csv"
#: InterVA-4 input, converted from DATA_FILE with pyCrossVA's rules.
INDICATOR_FILE = "who2012_indicators.csv"
TRUTH_FILE = "generator_truth.csv"
#: The indicators as stage 2 drew them, before the round trip through the questionnaire.
TRUTH_INDICATOR_FILE = "generator_indicators.csv"

#: Files a pipeline may read. The generator's files are deliberately not among them.
MANIFEST_FILE = "manifest.yaml"
VISIBLE_FILES = (DATA_FILE, CODEBOOK_FILE, INDICATOR_FILE, MANIFEST_FILE)
TRUTH_FILES = (TRUTH_FILE, TRUTH_INDICATOR_FILE)

STUDY = "format-twin"
MODULE = "adult"
CONTEXT_COLUMNS = (
    "sid",
    "study",
    "site",
    "module",
    "physician_reviewed",
    "physician_cause",
    "year",
    "sex",
    "age_years",
)
NARRATIVE_COLUMN = "narrative"
CODEBOOK_COLUMNS = (
    "variable",
    "question",
    "module",
    "type",
    "coding",
    "interva4_indicators",
    "note",
)
_OUR_NAME = "Column name chosen by this generator; the partner's name is not known yet."


class BuildError(RuntimeError):
    """The build was asked to do something unsafe, or its output failed a check."""


@dataclass(frozen=True)
class BuildConfig:
    seed: int = DEFAULT_SEED
    undetermined: int | None = None
    max_age: int = DEFAULT_MAX_AGE
    indicator_missing_rate: float = DEFAULT_MISSING_RATE
    max_redraws: int = DEFAULT_MAX_REDRAWS
    narrative_missing_rate: float = DEFAULT_NARRATIVE_MISSING_RATE
    max_symptoms: int = DEFAULT_MAX_SYMPTOMS
    negation_rate: float = DEFAULT_NEGATION_RATE


def _clear_previous_build(out: Path) -> None:
    """Delete what an earlier build wrote, so nothing stale survives an overwrite.

    Writing over the files is not enough: a file an older version produced and this one does not
    survives beside the new manifest, which does not list it, and a reader cannot tell it is old.
    The previous manifest names its own outputs, so it says exactly what may be deleted. Anything
    else in the folder is someone's, not a build's, and the overwrite is refused rather than
    guessing.
    """
    manifest = out / MANIFEST_FILE
    if not manifest.is_file():
        raise BuildError(
            f"{out} has files in it but no {MANIFEST_FILE}, so it is not an earlier build and its "
            "contents will not be deleted. Empty it yourself, or build into another folder."
        )
    previous = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    written = {
        str(output["file"])
        for output in previous.get("outputs", [])
        if isinstance(output, dict) and output.get("file")
    }
    mine = written | {MANIFEST_FILE, "README.md"}
    strangers = sorted(p.name for p in out.iterdir() if p.name not in mine)
    if strangers:
        raise BuildError(
            f"{out} holds file(s) that {MANIFEST_FILE} does not account for: "
            f"{', '.join(strangers)}. Empty it yourself, or build into another folder."
        )
    for name in sorted(mine):
        (out / name).unlink(missing_ok=True)


def build_format_twin(
    out_dir: str | Path,
    config: BuildConfig | None = None,
    *,
    cache_dir: str | Path | None = None,
    download: bool = True,
    overwrite: bool = False,
) -> Manifest:
    """Build, write and check the format twin. Returns the manifest it wrote."""
    config = config or BuildConfig()
    try:
        out = refuse_inside_repository(out_dir, "The format twin, synthetic included,")
    except InsideRepositoryError as exc:
        # One guard for every writer, so a second clone or a worktree is refused here too.
        raise BuildError(str(exc)) from exc
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise BuildError(f"{out} already has files in it; pass overwrite=True to replace them")
        _clear_previous_build(out)
    out.mkdir(parents=True, exist_ok=True)

    shape = load_study_shape()
    probbase_path = ensure_artifact(PROBBASE3, cache_dir, download=download)
    mapping_path = ensure_artifact(WHO2012_MAPPING, cache_dir, download=download)
    export_path = ensure_artifact(WHO2012_MOCK_EXPORT, cache_dir, download=download)
    probbase = load_probbase(probbase_path, mapping_path)
    crosswalk = load_crosswalk(probbase, shape.cause_names)
    qmap = load_question_map(probbase, mapping_path, export_path)

    skeleton = build_skeleton(
        shape, seed=config.seed, undetermined=config.undetermined, max_age=config.max_age
    )
    indicators = draw_indicators(
        skeleton,
        probbase,
        crosswalk,
        seed=config.seed,
        missing_rate=config.indicator_missing_rate,
        max_redraws=config.max_redraws,
    )
    narratives, own_texts = build_narratives(
        skeleton,
        indicators,
        probbase,
        seed=config.seed,
        missing_rate=config.narrative_missing_rate,
        max_symptoms=config.max_symptoms,
        negation_rate=config.negation_rate,
    )
    answers = answer_records(indicators, probbase, qmap)

    outputs = _write(out, shape, skeleton, indicators, narratives, answers, probbase, qmap)
    checks = run_checks(
        shape, config, skeleton, indicators, narratives, own_texts, probbase, qmap, out
    )

    manifest = Manifest(
        generator=GENERATOR,
        generator_version=GENERATOR_VERSION,
        seed=config.seed,
        parameters={
            **asdict(config),
            "undetermined": config.undetermined
            if config.undetermined is not None
            else shape.undetermined,
            "crosswalk_hiv": crosswalk.hiv,
            "crosswalk_malaria": crosswalk.malaria,
            "crosswalk_verified": crosswalk.verified,
        },
        inputs=[
            _repo_input("Study shape (Nabukalu et al. 2026, Tables 1-3, S2)", SHAPE_FILE),
            _repo_input("Study cause to InterVA-4 cause crosswalk", CROSSWALK_FILE),
            _pinned_input(PROBBASE3, probbase_path),
            _pinned_input(WHO2012_MAPPING, mapping_path),
            _pinned_input(WHO2012_MOCK_EXPORT, export_path),
        ],
        outputs=outputs,
        checks=checks,
    )
    manifest.write(out / MANIFEST_FILE)
    (out / "README.md").write_text(_readme(manifest), encoding="utf-8")
    return manifest


def codebook(shape: StudyShape, qmap: QuestionMap) -> list[dict[str, str]]:
    """Every column of the data file, in order, described the way IHME's codebook does."""

    def row(variable, question, module, type_, coding="", indicators="", note=""):
        return dict(
            zip(
                CODEBOOK_COLUMNS,
                (variable, question, module, type_, coding, indicators, note),
                strict=True,
            )
        )

    def quoted(values):
        return " ".join(f'"{v}"' for v in values)

    context = [
        row("sid", "Record ID", "general", "sid", note=_OUR_NAME),
        row("study", "Study; every record is synthetic", "general", "categorical", quoted([STUDY])),
        row("site", "Site", "general", "categorical", quoted(s.name for s in shape.sites)),
        row("module", "Questionnaire module", "general", "categorical", quoted([MODULE])),
        row(
            "physician_reviewed",
            "Did a physician review the verbal autopsy?",
            "general",
            "categorical",
            '0 "No" 1 "Yes"',
            note=_OUR_NAME,
        ),
        row(
            "physician_cause",
            "Cause of death from physician review; empty when not reviewed",
            "general",
            "categorical",
            quoted([*shape.cause_names, UNDETERMINED]),
            note=_OUR_NAME,
        ),
        row("year", "Year of death", "general", "numeric", note=_OUR_NAME),
        row("sex", "Sex of the deceased", "general", "categorical", quoted(SEXES), note=_OUR_NAME),
        row("age_years", "Age at death in completed years", "general", "numeric", note=_OUR_NAME),
    ]
    if [c["variable"] for c in context] != list(CONTEXT_COLUMNS):
        raise BuildError("the codebook's context columns differ from CONTEXT_COLUMNS")
    narrative = row(
        NARRATIVE_COLUMN,
        "Open-ended narrative of the illness and death, in English; empty when none was recorded",
        MODULE,
        "text",
        note=_OUR_NAME,
    )
    return [*context, *codebook_rows(qmap, module=MODULE), narrative]


def _write(
    out: Path,
    shape: StudyShape,
    skeleton: Sequence[SkeletonRecord],
    indicators: Sequence[IndicatorRecord],
    narratives: Sequence[NarrativeRecord],
    answers: dict[str, tuple[str, ...]],
    probbase,
    qmap: QuestionMap,
) -> list[OutputFile]:
    ind_by_id = {r.record_id: r for r in indicators}
    text_by_id = {n.record_id: n.text or "" for n in narratives}
    names = [ind.name for ind in probbase.indicators]
    entries = codebook(shape, qmap)

    def context(r: SkeletonRecord) -> list[object]:
        return [
            r.record_id,
            STUDY,
            r.site,
            MODULE,
            int(r.reviewed),
            r.physician_cause or "",
            r.year,
            r.sex,
            r.age,
        ]

    def converted(record_id: str) -> list[str]:
        values = to_indicators(dict(zip(qmap.columns, answers[record_id], strict=True)), qmap)
        return [PRESENT if values[n] else ABSENT for n in names]

    tables: dict[str, tuple[list[str], list[list[object]]]] = {
        DATA_FILE: (
            [c["variable"] for c in entries],
            [[*context(r), *answers[r.record_id], text_by_id[r.record_id]] for r in skeleton],
        ),
        CODEBOOK_FILE: (
            list(CODEBOOK_COLUMNS),
            [[c[k] for k in CODEBOOK_COLUMNS] for c in entries],
        ),
        INDICATOR_FILE: (
            ["ID", *names],
            [[r.record_id, *converted(r.record_id)] for r in skeleton],
        ),
        TRUTH_FILE: (
            ["record_id", "latent_cause", "interva4_cause", "indicator_redraws"],
            [
                [
                    r.record_id,
                    r.latent_cause,
                    ind_by_id[r.record_id].interva_code,
                    ind_by_id[r.record_id].redraws,
                ]
                for r in skeleton
            ],
        ),
        TRUTH_INDICATOR_FILE: (
            ["ID", *names],
            [[r.record_id, *ind_by_id[r.record_id].values] for r in skeleton],
        ),
    }
    outputs = []
    for name, (header, body) in tables.items():
        path = out / name
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")  # LF, so line-based tools read it cleanly
            writer.writerow(header)
            writer.writerows(body)
        outputs.append(OutputFile(file=name, rows=len(body), sha256=sha256_file(path)))
    return outputs


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def run_checks(
    shape: StudyShape,
    config: BuildConfig,
    skeleton: Sequence[SkeletonRecord],
    indicators: Sequence[IndicatorRecord],
    narratives: Sequence[NarrativeRecord],
    own_texts: dict[str, str],
    probbase,
    qmap: QuestionMap,
    out: Path,
) -> list[Check]:
    checks: list[Check] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append(Check(name=name, passed=bool(passed), detail=detail))

    # Stage 1 — the published shape
    n_und = config.undetermined if config.undetermined is not None else shape.undetermined
    year_ok = sex_ok = True
    for site in shape.sites:
        mine = [r for r in skeleton if r.site == site.name]
        years = Counter(r.year for r in mine)
        year_ok &= all(years.get(y, 0) == n for y, n in site.vas_by_year.items())
        for sex in SEXES:
            for band, n in site.vas_by_sex_age[sex].items():
                sex_ok &= sum(r.sex == sex and r.age_band == band for r in mine) == n
                if site.physician_review:
                    got = sum(r.sex == sex and r.age_band == band and r.reviewed for r in mine)
                    sex_ok &= got == site.reviewed_by_sex_age[sex][band]
        if site.physician_review:
            reviewed_years = Counter(r.year for r in mine if r.reviewed)
            year_ok &= all(reviewed_years.get(y, 0) == n for y, n in site.reviewed_by_year.items())
    add(
        "records match the published totals",
        len(skeleton) == shape.n_vas and sum(r.reviewed for r in skeleton) == shape.n_reviewed,
        f"{len(skeleton)} records, {sum(r.reviewed for r in skeleton)} reviewed",
    )
    add("records per year match Table 1", year_ok)
    add("records per sex and age band match Table 2", sex_ok)
    und = [r for r in skeleton if r.physician_cause == UNDETERMINED]
    add(
        "undetermined deaths match the parameter and are all reviewed",
        len(und) == n_und and all(r.reviewed for r in und),
        f"{len(und)} undetermined",
    )
    add(
        "every record is an adult in its age band",
        all(in_scope(r.age) and age_band(r.age) == r.age_band for r in skeleton),
    )
    maternal = maternal_causes(shape)
    add(
        "maternal causes only for women aged 15-49",
        all(
            r.sex == "female" and r.age_band in REPRODUCTIVE_BANDS
            for r in skeleton
            if r.latent_cause in maternal
        ),
    )

    # Stage 2 — indicators as drawn
    ind_by_id = {r.record_id: r for r in indicators}
    coding_ok = all(v in (PRESENT, ABSENT, MISSING) for r in indicators for v in r.values)
    add("drawn indicator values use WHO 2012 coding (Y, empty, .)", coding_ok)
    demo_ok = clean_ok = True
    symptomless = 0
    neonatal = 0
    for rec in skeleton:
        values = decode(ind_by_id[rec.record_id].values, probbase)
        expected = demographic_values(rec.age, rec.sex)
        demo_ok &= all(values[k] == v for k, v in expected.items())
        clean_ok &= clean(values, probbase) == values
        symptomless += not any(
            values[ind.probbase_name]
            for ind in probbase.indicators
            if ind.position in SYMPTOM_POSITIONS
        )
        neonatal += any(
            values[ind.probbase_name]
            for ind in probbase.indicators
            if ind.position in range(13, 17) or ind.position in range(161, 211)
        )
    add("demographic indicators agree with age and sex", demo_ok)
    add("drawn indicators already satisfy InterVA-4's skip rules", clean_ok)
    add(
        "no neonatal or birth indicator is present for any adult",
        neonatal == 0,
        f"{neonatal} records",
    )
    add(
        "every record has at least one symptom InterVA-4 will accept",
        symptomless == 0,
        f"{symptomless} without",
    )

    # Stage 3 — narratives
    terms = cause_terms(shape.cause_names)
    leaks = {
        n.record_id: leakage_violations(n.text, own_texts[n.record_id], terms)
        for n in narratives
        if n.text
    }
    leaking = {k: v for k, v in leaks.items() if v}
    add(
        "no narrative gives the cause away",
        not leaking,
        "; ".join(f"{k}: {v}" for k, v in list(leaking.items())[:5]),
    )
    n = len(narratives)
    missing = sum(1 for x in narratives if x.text is None)
    p = config.narrative_missing_rate
    add(
        "records without a narrative are the parameter's share exactly",
        missing == round(p * n),
        f"{missing}/{n} missing, parameter {p}",
    )

    # Stage 4 — the questionnaire, read back from the files
    names = [ind.name for ind in probbase.indicators]
    name_of = {ind.probbase_name: ind.name for ind in probbase.indicators}
    _, entries = _read(out / CODEBOOK_FILE)
    data_header, data = _read(out / DATA_FILE)
    _, published_rows = _read(out / INDICATOR_FILE)
    variables = [e["variable"] for e in entries]
    add(
        "the data file's columns are the codebook's variables: context, the WHO 2012 questions "
        "of pyCrossVA's mock export in its order, then the narrative",
        data_header == variables == [*CONTEXT_COLUMNS, *qmap.columns, NARRATIVE_COLUMN],
        f"{len(qmap.columns)} questions",
    )
    allowed = {YES, NO, DONT_KNOW, NOT_ASKED}
    bad = Counter(row[q] for row in data for q in qmap.columns if row[q] not in allowed)
    add(
        "answers use WHO 2012 export coding (yes, no, dk, or empty when not asked)",
        not bad,
        ", ".join(f"{k!r} {v}" for k, v in bad.most_common(5)),
    )
    converted = {row["sid"]: to_indicators(row, qmap) for row in data}
    add(
        "converted sex and age-group indicators agree with the sex and age columns",
        all(
            converted[row["sid"]][name_of[k]] == v
            for row in data
            for k, v in demographic_values(int(row["age_years"]), row["sex"]).items()
        ),
    )
    lossy = lossy_indicators(qmap, probbase)
    differences = Counter(
        ind.name
        for rec in indicators
        for ind, value in zip(probbase.indicators, rec.values, strict=True)
        if converted.get(rec.record_id, {}).get(ind.name) != int(value == PRESENT)
    )
    add(
        "converted indicators differ from the drawn ones only where pyCrossVA's mapping "
        "cannot carry them",
        set(differences) <= lossy,
        "; ".join(f"{k} in {v} records" for k, v in differences.most_common()) or "none differ",
    )
    published = {row["ID"]: row for row in published_rows}
    add(
        f"{INDICATOR_FILE} is exactly pyCrossVA's conversion of the data file",
        set(published) == set(converted)
        and all(
            published[rid][n] == (PRESENT if values[n] else ABSENT)
            for rid, values in converted.items()
            for n in names
        ),
    )
    lost = sum(
        not any(
            values[ind.name] for ind in probbase.indicators if ind.position in SYMPTOM_POSITIONS
        )
        for values in converted.values()
    )
    add(
        "every record still has a symptom InterVA-4 will accept after conversion",
        lost == 0,
        f"{lost} without",
    )

    # Stage 5 — files
    ids = [r.record_id for r in skeleton]
    file_ids = [
        [row[key] for row in _read(out / name)[1]]
        for name, key in (
            (DATA_FILE, "sid"),
            (INDICATOR_FILE, "ID"),
            (TRUTH_FILE, "record_id"),
            (TRUTH_INDICATOR_FILE, "ID"),
        )
    ]
    add(
        "record ids are unique and agree across files",
        len(set(ids)) == len(ids)
        and all(sorted(found) == sorted(ids) for found in file_ids)
        and set(ids) == set(ind_by_id) == {x.record_id for x in narratives},
    )
    text_by_id = {x.record_id: x.text or "" for x in narratives}
    add(
        "each narrative in the data file is the one stage 3 wrote for that record",
        all(row[NARRATIVE_COLUMN] == text_by_id.get(row["sid"]) for row in data),
    )
    visible_headers = []
    for name in VISIBLE_FILES:
        path = out / name
        if path.suffix == ".csv" and path.exists():
            visible_headers += _read(path)[0]
    add(
        "generator truth is absent from every file a pipeline reads",
        not {"latent_cause", "interva4_cause", "interva_code", "indicator_redraws"}
        & set(visible_headers),
    )
    return checks


def _repo_input(name: str, path: Path) -> InputArtifact:
    state = git_state()
    return InputArtifact(
        name=name,
        source=str(path.relative_to(REPO_ROOT)),
        version=f"git {state['commit']}{' (uncommitted changes)' if state['dirty'] else ''}",
        sha256=sha256_file(path),
        license="MIT (this repository)",
    )


def _pinned_input(artifact: PinnedArtifact, path: Path) -> InputArtifact:
    return InputArtifact(
        name=artifact.name,
        source=artifact.url,
        version=f"{artifact.repository}@{artifact.commit}",
        sha256=sha256_file(path),
        license=artifact.license,
        note="Fetched at build time into a cache outside the repository; never committed.",
    )


def _readme(manifest: Manifest) -> str:
    status = "all passed" if manifest.all_checks_passed else "SOME FAILED — do not use"
    return (
        "# Format twin\n\n"
        "Synthetic stand-in for the partner's verbal autopsy data. "
        "**Never report a result from it.**\n"
        "How it was built: docs/stand-ins/format-twin.md in the ai-for-verbal-autopsy repository.\n"
        f"Exactly this copy: manifest.yaml (seed {manifest.seed}, checks {status}).\n\n"
        f"- `{DATA_FILE}`: one row per death, WHO 2012 questionnaire answers and narrative.\n"
        f"- `{CODEBOOK_FILE}`: what every column of the data file means.\n"
        f"- `{INDICATOR_FILE}`: InterVA-4 input converted from the data file.\n"
        f"- `{TRUTH_FILE}` and `{TRUTH_INDICATOR_FILE}` are the generator's. "
        "No pipeline may read them.\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="va synth format-twin", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--out", required=True, help="output folder, outside the repository")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--undetermined", type=int, default=None)
    parser.add_argument("--indicator-missing-rate", type=float, default=DEFAULT_MISSING_RATE)
    parser.add_argument(
        "--narrative-missing-rate", type=float, default=DEFAULT_NARRATIVE_MISSING_RATE
    )
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = BuildConfig(
        seed=args.seed,
        undetermined=args.undetermined,
        indicator_missing_rate=args.indicator_missing_rate,
        narrative_missing_rate=args.narrative_missing_rate,
    )
    try:
        manifest = build_format_twin(
            args.out,
            config,
            cache_dir=args.cache_dir,
            download=not args.no_download,
            overwrite=args.overwrite,
        )
    except (BuildError, RuntimeError, ValueError) as exc:
        print(f"format twin build failed: {exc}")
        return 1
    for check in manifest.checks:
        mark = "ok  " if check.passed else "FAIL"
        print(f"  {mark} {check.name}{f' — {check.detail}' if check.detail else ''}")
    for output in manifest.outputs:
        print(f"  wrote {output.file}: {output.rows} rows")
    print(f"manifest: {Path(args.out) / MANIFEST_FILE}")
    return 0 if manifest.all_checks_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
