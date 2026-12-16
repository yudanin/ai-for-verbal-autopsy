"""Command-line entry point.

Inspection, fold-building, running and scoring commands. ``va run`` puts an arm through every
fold of a fold file and stores its predictions; ``va score`` reads what it stored; ``va site
build`` writes the run viewer from it (docs/run-viewer.md).

    va --version
    va labels list
    va labels show phmrc_adult_gs34
    va labels verify phmrc_adult_gs34 --data <csv> --column gs_text34
    va labels verify study34 --data <csv> --column physician_cause --ignore Undetermined
    va folds build --data <data file> --label-space study34 --out <folder>/folds_v1.csv
    va folds show <path>/folds_v1.csv
    va convert who2016 --data <data file> --label-space study34
    va openva build
    va openva smoke --out <folder outside the repository>
    va openva run --model interva5 --indicators <who2016_indicators.csv> --out <folder>
    va embed download
    va embed narratives --data <data file> --label-space study34
    va run p1 --data <data file> --label-space study34 --folds <file> --results <folder>
        --work <folder outside the repository>
    va run p2 --data <data file> --label-space study34 --folds <file> --results <folder>
        --work <folder outside the repository> [--nsim 10000 --seed 1]
    va run p3 --data <data file> --label-space study34 --folds <file> --results <folder>
    va run p4.1 --data <data file> --label-space study34 --folds <file> --results <folder>
    va score --data <data file> --label-space study34 --folds <fold file> --results <folder>
    va site build --data <data file> --label-space study34 --folds <file> --results <folder>
        --out <folder outside the repository>
    va synth format-twin --out <folder outside the repository>
    va selfcheck
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path

from va import __version__, cli_finetune, cli_interpret, cli_llm, cli_probe
from va.contract import Stage, validate
from va.cv import RunError, check_fold_file
from va.folds import (
    PUBLIC_LABEL_SPACES,
    FoldConfig,
    FoldError,
    build_folds,
    coverage_report,
    read_folds,
    write_folds,
)
from va.ingest import UNDETERMINED, load_dataset
from va.labels import available_label_spaces, get_label_space
from va.paths import InsideRepositoryError, refuse_inside_repository
from va.pipelines.null import NullRandom, NullUniform
from va.score import decide, score_arm
from va.store import find_arm_runs, load_arm_run
from va.synth.provenance import sha256_file


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:2] == ["model", "export"]:
        from va.export import main as export_main

        return export_main(arguments[2:])
    if arguments[:1] == ["predict"] and "--package" in arguments:
        from va.predict import main as predict_main

        return predict_main(arguments[1:])
    if arguments[:1] in (["model"], ["predict"]):
        from va.deployment import main as deployment_main

        return deployment_main(arguments)
    if arguments[:2] == ["package", "check-input"]:
        from va.checks import main as check_input_main

        return check_input_main(arguments[2:])
    if arguments[:2] == ["package", "template"]:
        from va.templates import main as template_main

        return template_main(arguments[2:])
    if arguments[:1] == ["package"]:
        from va.package import main as package_main

        return package_main(arguments[1:])
    if arguments[:1] == ["workflow"]:
        from va.workflow import main as workflow_main

        return workflow_main(arguments[1:])
    if arguments[:2] == ["synth", "format-twin"]:
        # Its own argument parser; imported lazily so the rest of the CLI does not need rdata.
        from va.synth.build import main as build_format_twin

        return build_format_twin(arguments[2:])

    parser = argparse.ArgumentParser(prog="va", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"va {__version__}")
    sub = parser.add_subparsers(dest="command")

    labels = sub.add_parser("labels", help="inspect label spaces")
    labels_sub = labels.add_subparsers(dest="labels_command", required=True)
    labels_sub.add_parser("list", help="list label spaces shipped with the repo")
    show = labels_sub.add_parser("show", help="print a label space and its hash")
    show.add_argument("name")
    verify = labels_sub.add_parser(
        "verify", help="check a label space against the distinct values in a data file"
    )
    verify.add_argument("name")
    verify.add_argument("--data", required=True, help="path to a CSV")
    verify.add_argument("--column", required=True, help="column holding the gold-standard cause")
    verify.add_argument(
        "--encoding",
        default="latin-1",
        help="file encoding (default latin-1, which the IMMCMC codebook needs)",
    )
    verify.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="VALUE",
        help=f"a value in the column that is not a cause, such as {UNDETERMINED}; repeatable",
    )

    folds = sub.add_parser("folds", help="build or inspect a fold file")
    folds_sub = folds.add_subparsers(dest="folds_command", required=True)
    folds_build = folds_sub.add_parser(
        "build", help="cut the fold file over a data file's labelled records"
    )
    folds_build.add_argument("--data", required=True, help="the data file")
    folds_build.add_argument("--label-space", required=True, help="label space id")
    folds_build.add_argument(
        "--out",
        required=True,
        help="path of folds_vN.csv; outside the repository unless the label space is public",
    )
    folds_build.add_argument("--codebook", help="the data file's codebook, to check its columns")
    folds_build.add_argument("--seed", type=int, default=0, help="fold seed (default 0)")
    folds_show = folds_sub.add_parser(
        "show", help="print a fold file's hash, configuration and per-stratum coverage"
    )
    folds_show.add_argument("path", help="path to folds_vN.csv")

    convert = sub.add_parser("convert", help="convert the data file's answers for another tool")
    convert_sub = convert.add_subparsers(dest="convert_command", required=True)
    convert_who2016 = convert_sub.add_parser(
        "who2016",
        help="WHO 2016 indicators for InterVA-5 (P1) and InSilicoVA (P2), from WHO 2012 answers",
    )
    convert_who2016.add_argument("--data", required=True, help="the data file")
    convert_who2016.add_argument("--label-space", required=True, help="label space id")
    convert_who2016.add_argument(
        "--out",
        help="path of the indicator file, outside the repository "
        "(default: who2016_indicators.csv beside the data file)",
    )
    convert_who2016.add_argument(
        "--codebook", help="the data file's codebook, to check its columns"
    )
    convert_who2016.add_argument(
        "--overwrite", action="store_true", help="replace an existing indicator file"
    )
    convert_who2016.add_argument(
        "--no-download",
        action="store_true",
        help="use only the cached pinned inputs; fail if they are not cached",
    )
    convert_who2016.add_argument(
        "--source",
        default="who2012",
        choices=("who2012", "phmrc-short"),
        help="which questionnaire the answers are on (default: who2012, read from --data)",
    )
    convert_who2016.add_argument(
        "--answers",
        help="for --source phmrc-short: the file holding that questionnaire's answers, since the "
        "data file does not carry them",
    )
    convert_who2016.add_argument(
        "--answers-id-column", default="sid", help="the answers file's record id column"
    )
    convert_who2016.add_argument(
        "--answers-id-prefix",
        default="",
        help="prefix to strip from the answers file's ids to match the data file's "
        "(IHME's 2020 release writes Adult1205 for the record its 2013 release calls 1205)",
    )
    convert_who2016.add_argument(
        "--answers-encoding", default="latin-1", help="the answers file's encoding"
    )
    convert_who2016.add_argument(
        "--answers-from-data",
        action="append",
        default=[],
        metavar="QUESTION=COLUMN",
        help="answer one of the mapping's questions from the data file instead, for example "
        "gen_5_4h=age_years when the answers file has no age-in-years column (repeatable)",
    )
    convert_who2016.add_argument(
        "--allow-missing-questions",
        action="store_true",
        help="read a question the answers file does not have as never asked, making its "
        "indicators missing (IHME's 2020 release omits three neonatal age columns)",
    )
    convert_who2016.add_argument(
        "--allow-missing-answers",
        action="store_true",
        help="leave out records the answers file has no row for (P1 and P2 then need "
        "--allow-missing-records, and those records take the run's cause fractions)",
    )

    openva = sub.add_parser(
        "openva", help="the openVA engine behind P1 (InterVA-5) and P2 (InSilicoVA)"
    )
    openva_sub = openva.add_subparsers(dest="openva_command", required=True)
    openva_build = openva_sub.add_parser("build", help="build the engine's Docker image")
    openva_build.add_argument("--image", default=None, help="image tag (default va-openva:local)")
    openva_smoke = openva_sub.add_parser(
        "smoke",
        help="check the image: both models on InterVA-5's RandomVA5 sample, seed and repeat checks",
    )
    openva_smoke.add_argument("--out", required=True, help="work folder outside the repository")
    openva_smoke.add_argument("--image", default=None, help="image tag (default va-openva:local)")
    openva_run = openva_sub.add_parser(
        "run", help="run one model over a WHO 2016 indicator file (va convert who2016)"
    )
    openva_run.add_argument("--model", required=True, choices=("interva5", "insilicova"))
    openva_run.add_argument("--indicators", required=True, help="who2016_indicators.csv")
    openva_run.add_argument("--out", required=True, help="work folder outside the repository")
    openva_run.add_argument("--image", default=None, help="image tag (default va-openva:local)")
    openva_run.add_argument("--hiv", default="h", choices=("h", "l", "v"), help="InterVA-5")
    openva_run.add_argument("--malaria", default="h", choices=("h", "l", "v"), help="InterVA-5")
    openva_run.add_argument("--nsim", type=int, default=10000, help="InSilicoVA (default 10000)")
    openva_run.add_argument("--burnin", type=int, help="InSilicoVA (default nsim / 2)")
    openva_run.add_argument("--thin", type=int, help="InSilicoVA (default 20 at nsim >= 10000)")
    openva_run.add_argument("--seed", type=int, default=1, help="InSilicoVA (default 1)")
    openva_run.add_argument(
        "--conv-csmf", type=float, default=0.02, help="InSilicoVA convergence threshold"
    )
    openva_run.add_argument(
        "--overwrite", action="store_true", help="replace an earlier run in the work folder"
    )
    openva_run.add_argument(
        "--allow-unconverged",
        action="store_true",
        help="keep an InSilicoVA run that fails the convergence check (never for a result)",
    )

    score = sub.add_parser("score", help="score stored arm runs against the physician cause")
    score.add_argument("--data", required=True, help="the data file")
    score.add_argument("--label-space", required=True, help="label space id")
    score.add_argument("--folds", required=True, help="the fold file the runs were produced under")
    score.add_argument("--results", required=True, help="the result store's root folder")
    score.add_argument("--codebook", help="the data file's codebook, to check its columns")
    score.add_argument(
        "--levels",
        action="store_true",
        help="also print each arm at the label space's cause-grouping levels (va.cause_groups): "
        "the predictions summed into groups; H1 and H5 stay on the full cause list",
    )
    score.add_argument(
        "--stage",
        choices=["outer", "oof"],
        default="outer",
        help=(
            "outer (default): the pooled outer folds and the holdout, the reportable figures. "
            "oof: each outer fold's out-of-fold set, the development records — for comparing "
            "prompt or configuration versions without reading a test fold"
        ),
    )
    score.add_argument(
        "--family",
        action="append",
        default=[],
        metavar="NAME=MODEL",
        help="an H1 family member and its stored model id, for example P6.1=<model id>",
    )
    score.add_argument(
        "--comparator",
        action="append",
        default=[],
        metavar="MODEL",
        help="a stored A1-A3 model id; repeat in tie-break order",
    )

    hyp = sub.add_parser(
        "hypotheses",
        help="run H1 and H5 (and the separate Claude test, and H2-H4) on stored predictions; "
        "prints the verdicts only, never a holdout figure",
    )
    hyp.add_argument("--data", required=True, help="the data file")
    hyp.add_argument("--label-space", required=True, help="label space id")
    hyp.add_argument("--folds", required=True, help="the fold file the runs were produced under")
    hyp.add_argument("--results", required=True, help="the result store's root folder")
    hyp.add_argument("--codebook", help="the data file's codebook, to check its columns")
    hyp.add_argument(
        "--family",
        action="append",
        default=[],
        metavar="NAME=MODEL",
        required=True,
        help="an H1 family member and its stored model id: P6.1=<id> and P6.2=<id>",
    )
    hyp.add_argument(
        "--claude",
        action="append",
        default=[],
        metavar="NAME=MODEL",
        help="a hosted-model variant for the separate test (docs/decisions.md, "
        "h1-claude-secondary-test): P6.1.1, P6.1.2, P6.1.3, P6.2.1 and P6.2.2",
    )
    hyp.add_argument(
        "--secondary",
        action="append",
        default=[],
        metavar="ROLE=MODEL",
        help="the secondary family H2-H4 (docs/decisions.md, h2-h4-tests): tested=<id> (P6.1.4) "
        "and control=<id> (P6.1.0-trained)",
    )
    hyp.add_argument(
        "--pair",
        action="append",
        default=[],
        metavar="NAME=MODEL,MODEL",
        help="a descriptive pair for H2-H4, intervals only; either model may be 'comparator'",
    )
    hyp.add_argument(
        "--comparator",
        action="append",
        default=[],
        metavar="MODEL",
        required=True,
        help="a stored A1-A3 model id with out-of-fold sets; repeat in tie-break order",
    )
    hyp.add_argument(
        "--save",
        action="store_true",
        help="write the verdicts to <results>/hypothesis_tests.json for the run viewer",
    )
    hyp.add_argument(
        "--confirmation",
        action="store_true",
        help="also H1's and H5's figures on the confirmation set (holdout), descriptive; only "
        "after the decision interpretability-plan-frozen",
    )

    embed = sub.add_parser("embed", help="the frozen narrative embedder P4.1 uses")
    embed_sub = embed.add_subparsers(dest="embed_command", required=True)
    embed_sub.add_parser(
        "download", help="download e5-large-v2 at its pinned revision (about 1.34 GB)"
    )
    narratives = embed_sub.add_parser(
        "narratives", help="embed a data file's labelled narratives into the cache"
    )
    narratives.add_argument("--data", required=True, help="the data file")
    narratives.add_argument("--label-space", required=True, help="label space id")
    narratives.add_argument("--codebook", help="the data file's codebook, to check its columns")
    narratives.add_argument(
        "--cache", help="embedding cache folder (default ~/.cache/va/embeddings)"
    )

    run = sub.add_parser("run", help="run an arm through every fold and store its predictions")
    run_sub = run.add_subparsers(dest="arm", required=True)
    p1 = run_sub.add_parser("p1", help="P1: InterVA-5 through the openVA engine")
    p1.add_argument("--data", required=True, help="the data file")
    p1.add_argument("--label-space", required=True, help="label space id")
    p1.add_argument("--folds", required=True, help="the fold file")
    p1.add_argument("--results", required=True, help="the result store's root folder")
    p1.add_argument(
        "--work",
        required=True,
        help="the engine's work folder, outside the repository: it holds record-level files",
    )
    p1.add_argument("--codebook", help="the data file's codebook, to check its columns")
    p1.add_argument(
        "--indicators",
        help="an existing WHO 2016 indicator file; one is written into --work when left out",
    )
    p1.add_argument("--image", default=None, help="image tag (default va-openva:local)")
    p1.add_argument("--hiv", default="h", choices=("h", "l", "v"), help="InterVA-5 HIV level")
    p1.add_argument(
        "--malaria", default="h", choices=("h", "l", "v"), help="InterVA-5 malaria level"
    )
    p1.add_argument(
        "--phmrc-questionnaire",
        default=None,
        help="run openVA's PHMRC mode on this questionnaire file instead of WHO 2016 indicators. "
        "The arm then TRAINS, fitted per fold (docs/decisions.md, phmrc-conventional-arms-train)",
    )
    p1.add_argument(
        "--phmrc-id-column",
        default="newid",
        help="the questionnaire's record id column, matching the data file's ids (default: newid)",
    )
    p1.add_argument(
        "--phmrc-module",
        default="adult",
        choices=("adult", "child", "neonate"),
        help="which PHMRC questionnaire the file holds (default: adult)",
    )
    p1.add_argument(
        "--cause-map",
        default=None,
        help="cause map file in cause_maps/ (default: the map for study34)",
    )
    p1.add_argument(
        "--allow-missing-records",
        action="store_true",
        help="accept labelled records the engine returned no row for (they take the fallback)",
    )
    p1.add_argument(
        "--overwrite", action="store_true", help="replace a stored run and the work folder"
    )
    p1.add_argument(
        "--reuse",
        action="store_true",
        help=(
            "read back a finished fit in the work folder whose configuration and inputs match "
            "instead of running it again (fits are seeded, so it would come out identical)"
        ),
    )

    p2 = run_sub.add_parser("p2", help="P2: InSilicoVA through the openVA engine")
    p2.add_argument("--data", required=True, help="the data file")
    p2.add_argument("--label-space", required=True, help="label space id")
    p2.add_argument("--folds", required=True, help="the fold file")
    p2.add_argument("--results", required=True, help="the result store's root folder")
    p2.add_argument(
        "--work",
        required=True,
        help="the engine's work folder, outside the repository: it holds record-level files",
    )
    p2.add_argument("--codebook", help="the data file's codebook, to check its columns")
    p2.add_argument(
        "--indicators",
        help="an existing WHO 2016 indicator file; one is written into --work when left out",
    )
    p2.add_argument("--image", default=None, help="image tag (default va-openva:local)")
    p2.add_argument("--nsim", type=int, default=10000, help="draws (default 10000)")
    p2.add_argument("--burnin", type=int, help="default nsim / 2")
    p2.add_argument("--thin", type=int, help="default 20 at nsim >= 10000")
    p2.add_argument("--seed", type=int, default=1, help="sampler seed (default 1)")
    p2.add_argument(
        "--conv-csmf", type=float, default=0.02, help="convergence threshold (default 0.02)"
    )
    p2.add_argument(
        "--allow-unconverged",
        action="store_true",
        help="store a run that fails the convergence check (never for a result)",
    )
    p2.add_argument(
        "--allow-imprecise",
        action="append",
        default=[],
        metavar="CAUSE",
        help=(
            "accept a fit in which this cause alone fails the half-width test while its "
            "stationarity passes; recorded in the run (insilicova-convergence). Repeatable"
        ),
    )
    p2.add_argument(
        "--phmrc-questionnaire",
        default=None,
        help="run openVA's PHMRC mode on this questionnaire file instead of WHO 2016 indicators. "
        "The arm then TRAINS, fitted per fold (docs/decisions.md, phmrc-conventional-arms-train)",
    )
    p2.add_argument(
        "--phmrc-id-column",
        default="newid",
        help="the questionnaire's record id column, matching the data file's ids (default: newid)",
    )
    p2.add_argument(
        "--phmrc-module",
        default="adult",
        choices=("adult", "child", "neonate"),
        help="which PHMRC questionnaire the file holds (default: adult)",
    )
    p2.add_argument(
        "--cause-map",
        default=None,
        help="cause map file in cause_maps/ (default: the map for study34)",
    )
    p2.add_argument(
        "--allow-missing-records",
        action="store_true",
        help="accept labelled records the engine returned no row for (they take the fallback)",
    )
    p2.add_argument(
        "--overwrite", action="store_true", help="replace a stored run and the work folder"
    )
    p2.add_argument(
        "--reuse",
        action="store_true",
        help=(
            "read back a finished fit in the work folder whose configuration and inputs match "
            "instead of running it again (fits are seeded, so it would come out identical)"
        ),
    )

    p3 = run_sub.add_parser("p3", help="P3: the supervised baseline on the coded responses")
    p3.add_argument("--data", required=True, help="the data file")
    p3.add_argument("--label-space", required=True, help="label space id")
    p3.add_argument("--folds", required=True, help="the fold file")
    p3.add_argument("--results", required=True, help="the result store's root folder")
    p3.add_argument("--codebook", help="the data file's codebook, to check its columns")
    p3.add_argument("--jobs", type=int, default=1, help="fits run in parallel (default 1)")
    p3.add_argument(
        "--overwrite", action="store_true", help="replace a stored run of the same configuration"
    )

    p4_1 = run_sub.add_parser(
        "p4.1", help="P4.1: frozen e5-large-v2 embeddings plus the selected classifier"
    )
    p4_1.add_argument("--data", required=True, help="the data file")
    p4_1.add_argument("--label-space", required=True, help="label space id")
    p4_1.add_argument("--folds", required=True, help="the fold file")
    p4_1.add_argument("--results", required=True, help="the result store's root folder")
    p4_1.add_argument("--codebook", help="the data file's codebook, to check its columns")
    p4_1.add_argument("--cache", help="embedding cache folder (default ~/.cache/va/embeddings)")
    p4_1.add_argument("--jobs", type=int, default=1, help="fits run in parallel (default 1)")
    p4_1.add_argument(
        "--overwrite", action="store_true", help="replace a stored run of the same configuration"
    )

    p6_1 = run_sub.add_parser(
        "p6.1",
        help="P6.1: learned fusion of stored arms' out-of-fold predictions (P6.1.1 to P6.1.7, and "
        "P6.1.0, H4's control over P3 alone)",
    )
    p6_1.add_argument(
        "--name",
        required=True,
        help="the option's pipeline id: P6.1.1 to P6.1.7, or P6.1.0 (one input); with "
        "--combiners, add the family as a suffix (P6.1.4-xgboost)",
    )
    p6_1.add_argument(
        "--combiners",
        nargs="+",
        default=None,
        help="restrict the combiners to these families (soft_vote, logistic, random_forest, "
        "xgboost, mlp); default: all five, chosen by the A6 rule",
    )
    p6_1.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="stored arms to combine, as <model id> or <model id>@<config hash> (for an arm "
        "stored under several configurations), in the order their columns are joined",
    )
    p6_1.add_argument("--data", required=True, help="the data file")
    p6_1.add_argument("--label-space", required=True, help="label space id")
    p6_1.add_argument("--folds", required=True, help="the fold file")
    p6_1.add_argument("--results", required=True, help="the result store's root folder")
    p6_1.add_argument("--codebook", help="the data file's codebook, to check its columns")
    p6_1.add_argument("--jobs", type=int, default=1, help="fits run in parallel (default 1)")
    p6_1.add_argument(
        "--per-family",
        type=int,
        default=None,
        help="searched settings per classifier family (default: P3's, 20); a smaller list is a "
        "different configuration",
    )
    p6_1.add_argument(
        "--overwrite", action="store_true", help="replace a stored run of the same configuration"
    )

    p7 = run_sub.add_parser(
        "p7",
        help="P7: P1 or P2 with a narrative model, combined by one of P3's four families",
    )
    p7.add_argument("--name", required=True, help="the option's pipeline id: P7, P7.1, P7.2")
    p7.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="P1 or P2 and a narrative arm, as <model id> or <model id>@<config hash>, in the "
        "order their columns are joined",
    )
    p7.add_argument("--data", required=True, help="the data file")
    p7.add_argument("--label-space", required=True, help="label space id")
    p7.add_argument("--folds", required=True, help="the fold file")
    p7.add_argument("--results", required=True, help="the result store's root folder")
    p7.add_argument("--codebook", help="the data file's codebook, to check its columns")
    p7.add_argument("--jobs", type=int, default=1, help="fits run in parallel (default 1)")
    p7.add_argument(
        "--per-family",
        type=int,
        default=None,
        help="searched settings per classifier family (default: P3's, 20)",
    )
    p7.add_argument(
        "--overwrite", action="store_true", help="replace a stored run of the same configuration"
    )

    cli_llm.add_parsers(run_sub, sub)
    cli_finetune.add_parsers(run_sub, sub)
    cli_probe.add_parsers(sub)
    cli_interpret.add_parsers(sub)
    cli_interpret.add_deletion_parsers(sub)

    site = sub.add_parser("site", help="the run viewer: stored runs in a site locked with a code")
    site_sub = site.add_subparsers(dest="site_command", required=True)
    site_build = site_sub.add_parser(
        "build",
        help="summarize the stored runs and write the viewer; the code comes from VA_SITE_CODE "
        "or a prompt",
    )
    site_build.add_argument("--data", required=True, help="the data file")
    site_build.add_argument("--label-space", required=True, help="label space id")
    site_build.add_argument("--folds", required=True, help="the fold file the runs used")
    site_build.add_argument("--results", required=True, help="the result store's root folder")
    site_build.add_argument("--out", required=True, help="the site folder, outside the repository")
    site_build.add_argument("--codebook", help="the data file's codebook, to check its columns")
    site_build.add_argument(
        "--data-url",
        help="a link to the data file, shown on the page. Give one only for a file everyone "
        "with the access code may open",
    )
    site_build.add_argument(
        "--overwrite", action="store_true", help="replace a site already in the folder"
    )
    site_build.add_argument(
        "--records",
        action="store_true",
        help="also write the per-record tables of the prompted arms' answers (records/*.enc); "
        "public label spaces only",
    )
    site_build.add_argument(
        "--cache", help="the model-answer cache the table reads (default ~/.cache/va/llm)"
    )
    site_build.add_argument(
        "--open",
        action="store_true",
        help="write the summaries unencrypted (data.json), so anyone with the link opens the "
        "page; the per-record tables stay encrypted with the code",
    )

    sub.add_parser("synth", help="build a stand-in dataset: va synth format-twin --out <folder>")

    sub.add_parser("selfcheck", help="run the null pipelines through the contract")
    sub.add_parser("workflow", help="plan, run, inspect, or chat with a pipeline workflow")
    sub.add_parser(
        "package",
        help="model packages: va package check | template | check-input",
    )
    sub.add_parser("model", help="va model export: a stored run's final model as a checked package")
    sub.add_parser("predict", help="predict new records using a saved P3 model, without refitting")

    args = parser.parse_args(arguments)

    if args.command == "labels":
        if args.labels_command == "list":
            code = 0
            for name in available_label_spaces():
                try:
                    space = get_label_space(name)
                except (FileNotFoundError, ValueError) as exc:
                    print(f"{name}  UNREADABLE: {exc}")
                    code = 1
                    continue
                mark = "verified" if space.verified else "UNVERIFIED"
                print(f"{name}  n={len(space):<3} hash={space.hash}  [{mark}]")
            return code
        if args.labels_command == "show":
            return _show_labels(args.name)
        if args.labels_command == "verify":
            return _verify_labels(args.name, args.data, args.column, args.encoding, args.ignore)

    if args.command == "folds" and args.folds_command == "build":
        return _build_folds(args.data, args.label_space, args.out, args.codebook, args.seed)

    if args.command == "folds" and args.folds_command == "show":
        return _show_folds(args.path)

    if args.command == "convert" and args.convert_command == "who2016":
        return _convert_who2016(args)

    if args.command == "openva":
        return _openva(args)

    handled = cli_llm.dispatch(args, _progress)
    if handled is not None:
        return handled
    handled = cli_finetune.dispatch(args, _progress)
    if handled is not None:
        return handled
    handled = cli_probe.dispatch(args, _progress)
    if handled is not None:
        return handled
    handled = cli_interpret.dispatch(args, _progress)
    if handled is not None:
        return handled
    handled = cli_interpret.dispatch_deletion(args, _progress)
    if handled is not None:
        return handled

    if args.command == "score":
        return _score(
            args.data,
            args.label_space,
            args.folds,
            args.results,
            args.codebook,
            args.family,
            args.comparator,
            stage=args.stage,
            levels=args.levels,
        )

    if args.command == "hypotheses":
        return _hypotheses(args)
    if args.command == "embed" and args.embed_command == "download":
        return _embed_download()

    if args.command == "embed" and args.embed_command == "narratives":
        return _embed_narratives(args.data, args.label_space, args.codebook, args.cache)

    if args.command == "run" and args.arm == "p1":
        return _run_p1(args)

    if args.command == "run" and args.arm == "p2":
        return _run_p2(args)

    if args.command == "run" and args.arm == "p3":
        return _run_p3(args)

    if args.command == "run" and args.arm in ("p6.1", "p7"):
        return _run_p6_1(args)

    if args.command == "run" and args.arm == "p4.1":
        return _run_p4_1(
            args.data,
            args.label_space,
            args.folds,
            args.results,
            args.codebook,
            args.cache,
            args.jobs,
            args.overwrite,
        )

    if args.command == "site" and args.site_command == "build":
        return _site_build(
            args.data,
            args.label_space,
            args.folds,
            args.results,
            args.out,
            args.codebook,
            args.data_url,
            args.overwrite,
            records=args.records,
            cache=args.cache,
            open_summary=args.open,
        )

    if args.command == "synth":
        print("usage: va synth format-twin --out <folder outside the repository> [--help]")
        return 2

    if args.command == "selfcheck":
        return _selfcheck()

    parser.print_help()
    return 1


def _strip_bom(field: str) -> str:
    """Drop a byte-order mark from a header field.

    A CSV exported from Excel often starts with a UTF-8 BOM, and read as latin-1 that turns
    the first header into 'ï»¿gs_reporting'. Without this, verifying a label space against
    such a file reports the column as missing when it is present — a confusing failure in
    the one command that gates every confirmatory run.
    """
    return field.lstrip("\ufeff\u00ef\u00bb\u00bf")


def _load_label_space(name: str):
    """The named label space, or ``None`` after printing why it cannot be loaded."""
    try:
        return get_label_space(name)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return None


def _show_labels(name: str) -> int:
    space = _load_label_space(name)
    if space is None:
        return 2
    print(f"{space.id} v{space.version}  n={len(space)}  hash={space.hash}")
    print(f"verified: {space.verified}")
    if space.source:
        print(f"source: {space.source.strip()}")
    for i, cause in enumerate(space.causes):
        print(f"{i:>3}  {cause}")
    return 0


def _verify_labels(
    name: str,
    data_path: str,
    column: str,
    encoding: str = "latin-1",
    ignore: Sequence[str] = (),
) -> int:
    space = _load_label_space(name)
    if space is None:
        return 2
    try:
        handle = open(data_path, encoding=encoding, newline="")
    except LookupError:
        print(f"unknown encoding {encoding!r}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"cannot read {data_path}: {exc}", file=sys.stderr)
        return 2
    try:
        with handle as fh:
            reader = csv.DictReader(fh)
            fieldnames = [_strip_bom(f) for f in (reader.fieldnames or [])]
            if column not in fieldnames:
                print(f"column {column!r} not in {data_path}", file=sys.stderr)
                print(f"columns found ({len(fieldnames)}): {fieldnames[:12]}", file=sys.stderr)
                if any(f.strip() == column for f in fieldnames):
                    print("  (a column matches after trimming whitespace)", file=sys.stderr)
                return 2
            key = (reader.fieldnames or [])[fieldnames.index(column)]
            observed = {row[key].strip() for row in reader if row.get(key) and row[key].strip()}
    except (UnicodeDecodeError, csv.Error) as exc:
        print(
            f"cannot read {data_path} as {encoding}: {exc}. Pass --encoding to match the file.",
            file=sys.stderr,
        )
        return 2

    ignored = sorted(observed & set(ignore))
    observed -= set(ignore)
    declared = set(space.causes)
    missing = sorted(declared - observed)  # in the file, absent from the data
    extra = sorted(observed - declared)  # in the data, absent from the file

    print(f"label space {space.id} (n={len(space)}, hash={space.hash})")
    print(f"distinct values in {column}: {len(observed)}")
    if ignored:
        print(f"left out as not causes: {', '.join(ignored)}")
    if not missing and not extra:
        print("MATCH — set the label space's `verified: true` and record the data file's hash.")
        return 0
    if missing:
        print(f"\ndeclared but not observed ({len(missing)}):")
        for cause in missing:
            print(f"  - {cause}")
    if extra:
        print(f"\nobserved but not declared ({len(extra)}):")
        for cause in extra:
            print(f"  + {cause}")
    print(
        "\nMISMATCH — investigate before any confirmatory run. Do not silently edit the "
        "list to match: a difference here may be a real difference in the data release."
    )
    return 1


def _build_folds(
    data: str, label_space_name: str, out: str, codebook: str | None, seed: int
) -> int:
    """Cut the fold file over the data file's labelled records, with the pre-registered folds."""
    space = _load_label_space(label_space_name)
    if space is None:
        return 2
    public = space.id in PUBLIC_LABEL_SPACES
    if not public:
        try:
            refuse_inside_repository(out, "A fold file for a label space that is not public")
        except InsideRepositoryError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    try:
        dataset = load_dataset(data, space, codebook=codebook)
        ids = dataset.labelled_ids
        config = FoldConfig(seed=seed, public_strata=public, label_space=space.id)
        assignment = build_folds(ids, [dataset.truth[r] for r in ids], config=config)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        csv_path, meta_path = write_folds(assignment, out)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"{len(dataset)} records: {len(ids)} labelled, {len(dataset.undetermined_ids)} "
        f"{UNDETERMINED}, {len(dataset.unreviewed_ids)} not reviewed; "
        f"{dataset.out_of_scope} outside the study population dropped"
    )
    print(f"wrote {csv_path} and {meta_path.name}, hash {assignment.hash}")
    print(coverage_report(assignment))
    return 0


def _indicator_file_ids(path: str | Path) -> set[str]:
    """The record ids in a WHO 2016 indicator file: its first column, ``ID``."""
    with Path(path).open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        if not header or header[0] != "ID":
            raise RunError(f"{path} is not a WHO 2016 indicator file: its first column is not ID")
        return {row[0] for row in reader if row and row[0]}


def _convert_who2016(args: argparse.Namespace) -> int:
    """Write the WHO 2016 indicators P1 and P2 read, beside the data file unless told otherwise.

    The answers come from the data file when they are on the WHO 2012 questionnaire, and from a
    separate file when they are not: the PHMRC short form's columns are not the ones a PHMRC
    structured release publishes, so `--answers` names the file that has them.
    """
    from collections import Counter

    from va.convert import who2016

    space = _load_label_space(args.label_space)
    if space is None:
        return 2
    answers_format = who2016.FORMATS[args.source]
    if (args.source == "phmrc-short") != bool(args.answers):
        print(
            "--answers is for --source phmrc-short, and that source needs it: the WHO 2012 "
            "answers are read from --data, the PHMRC short form's from --answers.",
            file=sys.stderr,
        )
        return 2
    target = (
        Path(args.out) if args.out else Path(args.data).resolve().parent / who2016.DEFAULT_FILENAME
    )
    try:
        refuse_inside_repository(target, "A WHO 2016 indicator file")
    except InsideRepositoryError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    unreadable: Counter[str] = Counter()
    try:
        mapping = who2016.load_mapping(download=not args.no_download, answers=answers_format)
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        answers_source = None
        if args.answers:
            rows, absent_questions = who2016.read_answers(
                args.answers,
                mapping,
                id_column=args.answers_id_column,
                id_prefix=args.answers_id_prefix,
                encoding=args.answers_encoding,
                allow_missing_questions=args.allow_missing_questions,
            )
            from_data = {}
            for pair in args.answers_from_data:
                question, _, column = pair.partition("=")
                if not question or not column:
                    print(
                        f"--answers-from-data reads QUESTION=COLUMN, got {pair!r}", file=sys.stderr
                    )
                    return 2
                from_data[question] = column
            if from_data:
                who2016.fill_from_dataset(rows, dataset, from_data)
            table, without_answers = who2016.convert_records(
                dataset.record_ids,
                rows,
                mapping,
                unreadable,
                skip_missing=args.allow_missing_answers,
            )
            answers_source = {
                "file": Path(args.answers).name,
                "sha256": sha256_file(args.answers),
                "id_column": args.answers_id_column,
                "id_prefix": args.answers_id_prefix,
                "rows": len(rows),
                "records_without_answers": len(without_answers),
                "questions_not_in_the_file": list(absent_questions),
                "questions_answered_from_the_data_file": dict(from_data),
            }
        else:
            without_answers = ()
            table = who2016.convert_dataset(dataset, mapping, unreadable)
        csv_path, meta_path = who2016.write_who2016(
            table,
            target,
            mapping=mapping,
            source=args.data,
            out_of_scope=dataset.out_of_scope,
            overwrite=args.overwrite,
            answers_source=answers_source,
            unreadable=unreadable,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    counts = table.value_counts()
    cells = sum(counts.values())
    print(
        f"{len(table.rows)} records converted; {dataset.out_of_scope} outside the study "
        "population dropped"
    )
    print(
        f"{len(mapping.order)} indicators: {len(mapping.sourced)} from {len(mapping.questions)} "
        f"{mapping.answers.id} questions, {len(mapping.unsourced)} with no source "
        "(always missing)"
    )
    print("cells: " + ", ".join(f"{code} {n} ({n / cells:.1%})" for code, n in counts.items()))
    if args.answers and from_data:
        print(
            "answered from the data file instead of the answers file: "
            + ", ".join(f"{q} from {c}" for q, c in from_data.items())
        )
    if args.answers and absent_questions:
        print(
            f"{len(absent_questions)} question(s) the mapping reads are not in the answers file "
            f"and were read as never asked: {', '.join(absent_questions)}"
        )
    if without_answers:
        print(
            f"{len(without_answers)} record(s) left out because the answers file has no row for "
            f"them, the first being {without_answers[0]}"
        )
    if unreadable:
        worst = ", ".join(f"{q} in {n}" for q, n in unreadable.most_common(5))
        print(
            f"{sum(unreadable.values())} cell(s) in {len(unreadable)} question(s) held no single "
            f"value and were read as missing: {worst}"
        )
    print(f"wrote {csv_path} and {meta_path.name}")
    print("UNVERIFIED: the anchor study's conversion has not been confirmed to be this mapping.")
    return 0


def _openva(args: argparse.Namespace) -> int:
    """Build, smoke-test or run the openVA engine (docs/openva-engine.md)."""
    from va.engines import openva

    image = args.image or openva.DEFAULT_IMAGE
    try:
        if args.openva_command == "build":
            openva.build_image(image)
            print(f"built {image}, scripts {openva.scripts_sha256()[:16]}")
            return 0
        if args.openva_command == "smoke":
            return _openva_smoke(Path(args.out), image)
        if args.model == "interva5":
            config = openva.EngineConfig.for_interva5(hiv=args.hiv, malaria=args.malaria)
        else:
            config = openva.EngineConfig.for_insilicova(
                nsim=args.nsim,
                burnin=args.burnin,
                thin=args.thin,
                seed=args.seed,
                conv_csmf=args.conv_csmf,
            )
        output = openva.run_engine(
            args.indicators,
            config,
            args.out,
            image=image,
            overwrite=args.overwrite,
            require_convergence=not args.allow_unconverged,
        )
    except (openva.EngineError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    _print_engine_run(output)
    return 0


def _print_engine_run(output) -> None:
    meta = output.meta
    counts = meta["output"]
    session = meta["r_session"]
    print(
        f"{meta['config']['model']}: {counts['records']} of {meta['input']['records']} records "
        f"returned, {counts['dropped_records']} dropped, {counts['causes']} causes, "
        f"{session.get('seconds')} s"
    )
    print(
        f"rows: {counts['zero_sum_rows']} sum to zero, {counts['rows_not_summing_to_one']} do "
        f"not sum to 1, {counts['non_finite_rows']} not finite"
    )
    if output.converged is not None:
        convergence = session["convergence"]
        state = "converged" if output.converged else "NOT CONVERGED"
        print(
            f"convergence: {state} ({len(convergence['causes_failed'])} of "
            f"{convergence['causes_tested']} causes failed)"
        )
    versions = ", ".join(f"{k} {v}" for k, v in session["versions"].items())
    print(f"versions: {versions}")
    print(f"config {meta['config_hash']}; wrote {output.work_dir}")


def _openva_smoke(out: Path, image: str) -> int:
    """Both models on RandomVA5: the image works, InterVA-5 repeats exactly, the seed matters."""
    import numpy as np

    from va.engines import openva

    sample = openva.export_sample(out / "sample", image=image)
    print(f"exported {sample}")
    checks: list[tuple[str, bool]] = []

    def run(name: str, config) -> openva.EngineOutput:
        output = openva.run_engine(
            sample, config, out / name, image=image, overwrite=True, require_convergence=False
        )
        _print_engine_run(output)
        return output

    interva_a = run("interva5-a", openva.EngineConfig.for_interva5())
    interva_b = run("interva5-b", openva.EngineConfig.for_interva5())
    checks.append(("InterVA-5 returns probabilities", interva_a.probs.size > 0))
    checks.append(
        (
            "InterVA-5 gives identical output on a repeat run",
            interva_a.record_ids == interva_b.record_ids
            and np.array_equal(interva_a.probs, interva_b.probs, equal_nan=True),
        )
    )
    short = {"nsim": 4000, "burnin": 2000, "thin": 10}
    seed_1a = run("insilicova-seed1-a", openva.EngineConfig.for_insilicova(seed=1, **short))
    seed_1b = run("insilicova-seed1-b", openva.EngineConfig.for_insilicova(seed=1, **short))
    seed_2 = run("insilicova-seed2", openva.EngineConfig.for_insilicova(seed=2, **short))
    checks.append(
        (
            "InSilicoVA gives identical output with the same seed",
            np.array_equal(seed_1a.probs, seed_1b.probs, equal_nan=True),
        )
    )
    checks.append(
        (
            "InSilicoVA gives different output with a different seed",
            seed_1a.probs.shape != seed_2.probs.shape
            or not np.array_equal(seed_1a.probs, seed_2.probs, equal_nan=True),
        )
    )
    checks.append(("InSilicoVA reports a convergence result", seed_1a.converged in (True, False)))
    for name, passed in checks:
        print(f"  {'ok  ' if passed else 'FAIL'} {name}")
    print("The smoke test's chains are short; its convergence result is not meaningful.")
    return 0 if all(passed for _, passed in checks) else 1


def _show_folds(path: str) -> int:
    """Print a fold file. Reading it also re-checks its hash against the meta file."""
    try:
        assignment = read_folds(path)
    except FoldError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(coverage_report(assignment))
    config = ", ".join(f"{key}={value}" for key, value in assignment.config.as_dict().items())
    print(f"\nconfig: {config}")
    if not assignment.stratum_names:
        print("\nStrata are shown as codes: this file was written with public_strata=false.")
    return 0


def _labelled(line: str, model_id: str, key: str) -> str:
    """A score line with the store key in place of the model id when an arm is stored under
    several configurations (``P5-x@<config hash>``), so two configurations read apart."""
    return line if key == model_id else line.replace(model_id, key, 1)


def _oof_lines(run, truth, space) -> list[str]:
    """One line per outer fold's out-of-fold set, in the answer-always run, and their mean."""
    from va.metrics import evaluate
    from va.policy import ANSWER_ALWAYS

    lines = []
    agreements = []
    if not run.oof:
        return [f"oof          {run.model_id}: no out-of-fold set (the arm makes none)"]
    for oof in run.oof:
        report = evaluate(ANSWER_ALWAYS.apply(oof), truth, space)
        agreements.append(report.agreement.agreement)
        lines.append(f"oof {oof.provenance.fold_id:<9} {report.summary()}")
    if agreements:
        lines.append(
            f"oof mean     {run.model_id}: agreement {sum(agreements) / len(agreements):.3f} "
            f"over {len(agreements)} folds (min {min(agreements):.3f}, max {max(agreements):.3f})"
        )
    return lines


def _score(
    data: str,
    label_space_name: str,
    folds_path: str,
    results: str,
    codebook: str | None,
    family_args: Sequence[str],
    comparators: Sequence[str],
    stage: str = "outer",
    levels: bool = False,
) -> int:
    """Score every stored arm run under the fold file, and the decisions when asked."""
    space = _load_label_space(label_space_name)
    if space is None:
        return 2
    family: dict[str, str] = {}
    for item in family_args:
        name, sep, model = item.partition("=")
        if not sep or not name or not model:
            print(f"--family expects NAME=MODEL, got {item!r}", file=sys.stderr)
            return 2
        family[name] = model
    try:
        dataset = load_dataset(data, space, codebook=codebook)
        assignment = read_folds(folds_path)
        check_fold_file(assignment, dataset)
        stored = find_arm_runs(results, assignment.hash)
        runs = {model: load_arm_run(directory, space) for model, directory in stored.items()}
        if not runs:
            print(
                f"no stored run under fold scheme {assignment.hash} in {results}", file=sys.stderr
            )
            return 1
        missing = sorted({*family.values(), *comparators} - set(runs))
        if missing:
            print(f"not in the store under this fold scheme: {missing}", file=sys.stderr)
            return 1
        truth = dataset.truth
        print(
            f"fold scheme {assignment.hash}; reference: the physician cause of {len(truth)} "
            "labelled records"
        )
        if stage == "oof":
            print(
                "DEVELOPMENT RECORDS: each outer fold's out-of-fold set. Not reportable; for "
                "choosing between versions without reading a test fold."
            )
            for model in sorted(runs):
                for line in _oof_lines(runs[model], truth, space):
                    print(_labelled(line, runs[model].model_id, model))
            return 0
        for model in sorted(runs):
            for scores in score_arm(runs[model], truth, space):
                for line in scores.lines(levels=levels):
                    print(_labelled(line, runs[model].model_id, model))
        if family or comparators:
            decisions = decide(
                {name: runs[model] for name, model in family.items()},
                {model: runs[model] for model in comparators},
                truth,
                space,
            )
            print(f"comparator picks by outer fold: {', '.join(decisions.picks)}")
            for name in sorted(decisions.h1):
                print(f"H1 {name}: {_describe(decisions.h1[name])}")
            for name in sorted(decisions.h5):
                print(f"H5 {name}: {_describe(decisions.h5[name])}")
    except (ValueError, RunError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _pairs(items: list[str], flag: str) -> dict[str, str] | None:
    out: dict[str, str] = {}
    for item in items:
        name, sep, model = item.partition("=")
        if not sep or not name or not model:
            print(f"{flag} expects NAME=MODEL, got {item!r}", file=sys.stderr)
            return None
        out[name] = model
    return out


def _hypotheses(args: argparse.Namespace) -> int:
    """Run the hypothesis tests on stored predictions and print the verdicts."""
    from va import hypotheses

    space = _load_label_space(args.label_space)
    if space is None:
        return 2
    family = _pairs(args.family, "--family")
    claude = _pairs(args.claude, "--claude")
    secondary = _pairs(args.secondary, "--secondary")
    pair_specs = _pairs(args.pair, "--pair")
    if family is None or claude is None or secondary is None or pair_specs is None:
        return 2
    if secondary and set(secondary) != {"tested", "control"}:
        print("--secondary needs exactly tested=<id> and control=<id>", file=sys.stderr)
        return 2
    pairs = {name: tuple(spec.split(",")) for name, spec in pair_specs.items()}
    if any(len(models) != 2 or not all(models) for models in pairs.values()):
        print("--pair expects NAME=MODEL,MODEL", file=sys.stderr)
        return 2
    try:
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        stored = find_arm_runs(args.results, assignment.hash)
        from va.hypotheses import COMPARATOR

        named = [*secondary.values(), *(m for models in pairs.values() for m in models)]
        wanted = list(
            dict.fromkeys(
                [*family.values(), *claude.values(), *args.comparator]
                + [m for m in named if m != COMPARATOR]
            )
        )
        missing = sorted(set(wanted) - set(stored))
        if missing:
            print(f"not in the store under this fold scheme: {missing}", file=sys.stderr)
            return 1
        runs = {model: load_arm_run(stored[model], space) for model in wanted}
        configs = {model: stored[model].parent.name for model in wanted}
        record = hypotheses.run_tests(
            runs,
            configs,
            family,
            list(args.comparator),
            dataset.truth,
            space,
            claude=claude or None,
            secondary=secondary or None,
            pairs=pairs or None,  # type: ignore[arg-type]
        )
        if args.confirmation:
            record["confirmation"] = hypotheses.confirmation(runs, family, dataset.truth, space)
    except (ValueError, RunError, OSError) as exc:
        print(f"{type(exc).__name__}: {exc}" if str(exc) else repr(exc), file=sys.stderr)
        return 1
    print(
        f"fold scheme {assignment.hash}; nothing re-run; "
        + (
            "holdout read for the confirmation figures only"
            if args.confirmation
            else "holdout not read"
        )
    )
    for line in hypotheses.describe(record):
        print(line)
    if args.save:
        print(f"saved {hypotheses.save(args.results, record)}")
    return 0


def _embed_download() -> int:
    """Download the pinned embedder's files into the local model cache."""
    from va.embeddings import MODEL_ID, REVISION, download_model

    print(
        f"downloading {MODEL_ID} at revision {REVISION[:8]}: model.safetensors (about 1.34 GB) "
        "and its config and tokenizer files"
    )
    try:
        path = download_model()
    except (RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"model files in {path}")
    return 0


def _embed_narratives(
    data: str, label_space_name: str, codebook: str | None, cache_dir: str | None
) -> int:
    """Embed a data file's labelled narratives into the cache. It loads torch, so it runs alone."""
    space = _load_label_space(label_space_name)
    if space is None:
        return 2
    from va.embeddings import E5Embedder, EmbeddingCache

    try:
        dataset = load_dataset(data, space, codebook=codebook)
        embedder = E5Embedder()
        cache = EmbeddingCache(cache_dir)
        narratives = [n for n in dataset.subset(dataset.labelled_ids).narratives() if n]
        start = time.perf_counter()
        new = cache.missing(narratives, embedder.spec)
        cache.vectors(narratives, embedder)
    except (ValueError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"embedded {len(new)} new narratives ({len(set(narratives))} distinct in all) in "
        f"{time.perf_counter() - start:.0f}s: {cache.path(embedder.spec)}"
    )
    return 0


def _progress(line: str) -> None:
    """One milestone line, timestamped, to stderr and flushed, so a log file shows it at once."""
    print(f"[{time.strftime('%H:%M:%S')}] {line}", file=sys.stderr, flush=True)


def _run_p6_1(args: argparse.Namespace) -> int:
    """Run one P6.1 or P7 option through every fold, store it, and log its combiner choices."""
    space = _load_label_space(args.label_space)
    if space is None:
        return 2
    from va.classifiers import FAMILIES, N_CANDIDATES, draw_candidates
    from va.cv import run_arm
    from va.pipelines.base import PipelineError
    from va.pipelines.p6_1_fusion import (
        COMBINER_FAMILIES,
        SOFT_VOTE_FAMILY,
        ConventionalNarrativeFusion,
        FusionInput,
        LearnedFusion,
    )

    # P7 is P6.1's machinery with P1 and P2 required and no soft voting (p7-reopened).
    fusion_class = ConventionalNarrativeFusion if args.arm == "p7" else LearnedFusion
    combiners = getattr(args, "combiners", None)
    from va.select_a6 import comparator_constraints
    from va.store import StoreError, arm_run, save_arm_run

    made: list[LearnedFusion] = []
    try:
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        stored = find_arm_runs(args.results, assignment.hash)
        inputs = []
        for spec in args.inputs:
            model_id, _, config_hash = spec.partition("@")
            directory = arm_run(stored, model_id, config_hash or None)
            if directory is None:
                raise StoreError(
                    f"{spec} is not stored under fold scheme {assignment.hash} in {args.results}"
                )
            inputs.append(
                FusionInput(model_id, directory.parent.name, load_arm_run(directory, space))
            )
        constraints = comparator_constraints(args.results, dataset, assignment)
        # Always the full list, filtered: the list is drawn family by family from one generator,
        # so drawing one family alone would give it different settings.
        candidates = draw_candidates(n=args.per_family or N_CANDIDATES)
        soft_vote = args.arm != "p7"
        if combiners:
            known = set(COMBINER_FAMILIES)
            unknown = sorted(set(combiners) - known)
            if unknown:
                raise ValueError(
                    f"unknown combiner families {unknown}; choose from {sorted(known)}"
                )
            candidates = tuple(c for c in candidates if c.family in combiners)
            soft_vote = SOFT_VOTE_FAMILY in combiners
            # All four trained families and no soft voting is named "-trained": H4's control
            # (P6.1.0-trained, h2-h4-tests), where soft voting over one input is that input.
            trained = set(combiners) == set(FAMILIES)
            suffix = "-trained" if trained else "-" + "-".join(sorted(combiners))
            if not args.name.endswith(suffix):
                raise ValueError(f"a run restricted to {combiners} is named <option>{suffix}")

        def make() -> LearnedFusion:
            arm = fusion_class(
                space,
                name=args.name,
                inputs=inputs,
                constraints=constraints,
                candidates=candidates,
                n_jobs=args.jobs,
                soft_vote=soft_vote,
            )
            made.append(arm)
            return arm

        start = time.perf_counter()
        arm_run_ = run_arm(make, dataset, assignment, progress=_progress)
        directory = save_arm_run(arm_run_, args.results, overwrite=args.overwrite)
        log = {"config": made[0].config(), "fits": [arm.selection_summary() for arm in made]}
        (directory / "selection.json").write_text(
            json.dumps(log, indent=2) + "\n", encoding="utf-8"
        )
        # Aggregates only: how much each input carried, never a record.
        (directory / "importance.json").write_text(
            json.dumps({"folds": list(arm_run_.explanations)}, indent=2) + "\n", encoding="utf-8"
        )
    except (ValueError, RunError, RuntimeError, OSError, PipelineError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not constraints:
        print(
            "no comparator run (P1, P2, P3) is stored; the combiners were chosen with no CSMF "
            "constraint"
        )
    for fit in log["fits"]:
        print(
            f"{fit['fold_id']}: chose {fit['chosen']['name']}, agreement "
            f"{fit['chosen_agreement']:.3f} and resampled CSMF accuracy "
            f"{fit['chosen_csmf_resampled']:.3f} on its selection folds"
            + (" (no combiner met the CSMF constraint)" if fit["constraint_fallback"] else "")
        )
    for fold in arm_run_.explanations:
        carried = ", ".join(f"{g['group']} {g['mean']:+.3f}" for g in fold.get("groups", []))
        if carried:
            print(f"{fold['fold_id']}: agreement lost when an input is shuffled: {carried}")
    print(f"stored {arm_run_.model_id} in {time.perf_counter() - start:.0f}s under {directory}")
    return 0


def _run_p3(args: argparse.Namespace) -> int:
    """Run P3 through every fold, store the run, and log the selection and the explanations."""
    space = _load_label_space(args.label_space)
    if space is None:
        return 2
    from va.cv import run_arm
    from va.pipelines.p3_structured import StructuredSupervised
    from va.store import save_arm_run

    made: list[StructuredSupervised] = []

    def make() -> StructuredSupervised:
        arm = StructuredSupervised(space, n_jobs=args.jobs)
        made.append(arm)
        return arm

    try:
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        start = time.perf_counter()
        arm_run = run_arm(make, dataset, assignment, progress=_progress)
        directory = save_arm_run(arm_run, args.results, overwrite=args.overwrite)
        log = {"config": made[0].config(), "fits": [arm.selection_summary() for arm in made]}
        (directory / "selection.json").write_text(
            json.dumps(log, indent=2) + "\n", encoding="utf-8"
        )
        # Aggregates only: group names and score drops, never a record.
        (directory / "importance.json").write_text(
            json.dumps({"folds": list(arm_run.explanations)}, indent=2) + "\n", encoding="utf-8"
        )
    except (ValueError, RunError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for fit in log["fits"]:
        print(
            f"{fit['fold_id']}: chose {fit['chosen']['name']} on {fit['features']} columns, "
            f"agreement {fit['chosen_agreement']:.3f} on its selection folds"
        )
    for fold in arm_run.explanations:
        top = ", ".join(f"{g['group']} {g['mean']:+.3f}" for g in fold.get("groups", [])[:3])
        print(
            f"{fold['fold_id']}: pseudo-R2 {fold['pseudo_r2']:.3f}"
            + (f"; most used: {top}" if top else "")
        )
    print(f"stored {arm_run.model_id} in {time.perf_counter() - start:.0f}s under {directory}")
    return 0


def _run_p4_1(
    data: str,
    label_space_name: str,
    folds_path: str,
    results: str,
    codebook: str | None,
    cache_dir: str | None,
    jobs: int,
    overwrite: bool,
) -> int:
    """Embed every labelled narrative once, run P4.1 through every fold, and store the run."""
    space = _load_label_space(label_space_name)
    if space is None:
        return 2
    from va.cv import run_arm
    from va.embeddings import E5Embedder, EmbeddingCache
    from va.pipelines.p4_1_embedding import FrozenEmbeddingClassifier
    from va.store import save_arm_run

    try:
        dataset = load_dataset(data, space, codebook=codebook)
        assignment = read_folds(folds_path)
        check_fold_file(assignment, dataset)
        embedder = E5Embedder()
        cache = EmbeddingCache(cache_dir)
        narratives = [n for n in dataset.subset(dataset.labelled_ids).narratives() if n]
        start = time.perf_counter()
        if cache.missing(narratives, embedder.spec):
            # In its own process: the embedder loads torch, and XGBoost crashes beside torch.
            command = [sys.executable, "-m", "va.cli", "embed", "narratives", "--data", data]
            command += ["--label-space", label_space_name, "--cache", str(cache.directory)]
            if codebook:
                command += ["--codebook", codebook]
            if subprocess.run(command).returncode != 0:
                print("embedding the narratives failed", file=sys.stderr)
                return 1
        left = cache.missing(narratives, embedder.spec)
        if left:
            print(f"{len(left)} narratives still have no embedding", file=sys.stderr)
            return 1
        print(
            f"embeddings for {len(narratives)} narratives of {len(dataset.labelled_ids)} labelled "
            f"records ready in {time.perf_counter() - start:.0f}s: {cache.path(embedder.spec)}"
        )
        made = []

        def make() -> FrozenEmbeddingClassifier:
            arm = FrozenEmbeddingClassifier(space, embedder=embedder, cache=cache, n_jobs=jobs)
            made.append(arm)
            return arm

        start = time.perf_counter()
        arm_run = run_arm(make, dataset, assignment, progress=_progress)
        directory = save_arm_run(arm_run, results, overwrite=overwrite)
        log = {"config": made[0].config(), "fits": [arm.selection_summary() for arm in made]}
        (directory / "selection.json").write_text(
            json.dumps(log, indent=2) + "\n", encoding="utf-8"
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for fit in log["fits"]:
        print(
            f"{fit['fold_id']}: chose {fit['chosen']['name']}, agreement "
            f"{fit['chosen_agreement']:.3f} on its selection folds"
        )
    print(f"stored {arm_run.model_id} in {time.perf_counter() - start:.0f}s under {directory}")
    return 0


def _site_build(
    data: str,
    label_space_name: str,
    folds_path: str,
    results: str,
    out: str,
    codebook: str | None,
    data_url: str | None,
    overwrite: bool,
    *,
    records: bool = False,
    cache: str | None = None,
    open_summary: bool = False,
) -> int:
    """Summarize every stored run under the fold file and write the viewer, locked with the code.

    With ``open_summary`` the summaries are written unencrypted (decision
    ``viewer-open-summaries``); the code is then asked for only when the record tables are built.

    With ``records``, the per-record table of the prompted arm's answers goes beside the
    summaries as ``records/<config hash>.enc`` — public label spaces only (DATA_POLICY.md).
    """
    space = _load_label_space(label_space_name)
    if space is None:
        return 2
    code = None
    if records or not open_summary:
        # The last build's encrypted summary, or in an open build one of its record tables.
        previous = Path(out) / "data.enc"
        if open_summary:
            previous = next(iter(sorted((Path(out) / "records").glob("*.enc"))), previous)
        code = _site_code(previous)
        if code is None:
            return 2
    from va.report import summarize_store
    from va.site import build_site

    tables = None
    try:
        dataset = load_dataset(data, space, codebook=codebook)
        assignment = read_folds(folds_path)
        summary = summarize_store(results, dataset, assignment, data_path=data, data_url=data_url)
        if not summary["runs"]:
            print(
                f"no stored run under fold scheme {assignment.hash} in {results}", file=sys.stderr
            )
            return 1
        if records:
            from va.llm import AnswerCache
            from va.records import record_tables

            tables = record_tables(results, dataset, assignment, cache=AnswerCache(cache))
        directory = build_site(
            summary, out, code, overwrite=overwrite, records=tables, open_summary=open_summary
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for run in summary["runs"]:
        stand_in = " [stand-in: not results]" if run["stand_in"] else ""
        print(
            f"{run['model_id']} config {run['config_hash']}, created {run['created_at']}: "
            f"{len(run['fits'])} selection fits logged{stand_in}"
        )
    files = (
        "index.html, data.json (open: anyone with the link) and .nojekyll"
        if open_summary
        else "index.html, data.enc (encrypted with the code) and .nojekyll"
    )
    if tables is not None:
        for table in tables["runs"].values():
            print(
                f"records/{table['config_hash']}.enc: {len(table['rows'])} rows for "
                f"{table['model_id']} (record-level, public data)"
            )
        files += ", and records/<config hash>.enc per prompted run"
    print(f"wrote {directory}: {files}")
    print(f"preview: python -m http.server --directory {directory}, then http://localhost:8000")
    return 0


def _site_code(previous: Path | None = None) -> str | None:
    """The site code from VA_SITE_CODE, or typed at a prompt. It is never printed.

    Typed once when it opens ``previous``, the last build's encrypted summary: then it is the
    code that site already uses, and a typo cannot pass. Typed twice otherwise (the first build,
    or a new code), so a typo cannot lock a site that nobody can open."""
    code = os.environ.get("VA_SITE_CODE")
    if code:
        return code
    if not sys.stdin.isatty():
        print("no code: set VA_SITE_CODE, or run this in a terminal to type it", file=sys.stderr)
        return None
    code = getpass.getpass("site code: ")
    if not code:
        print("the code is empty", file=sys.stderr)
        return None
    if previous is not None and _opens(previous, code):
        print("the code opens the last build; building with it")
        return code
    if previous is not None and previous.exists():
        print("the code does not open the last build: a new code, or a typo")
    if getpass.getpass("the code again: ") != code:
        print("the two codes differ", file=sys.stderr)
        return None
    return code


def _opens(envelope: Path, code: str) -> bool:
    """Whether ``code`` decrypts the encrypted summary at ``envelope``."""
    from va.site import SiteError, decrypt

    try:
        decrypt(envelope.read_bytes(), code)
    except (OSError, SiteError, ValueError):
        return False
    return True


def _run_p1(args: argparse.Namespace) -> int:
    """P1: InterVA through openVA — one run over every record, or one fit per fold on PHMRC."""
    from va.engines import openva
    from va.pipelines.p1_openva import InterVA5Pipeline

    if args.phmrc_questionnaire:
        from va.pipelines.openva_phmrc import InterVA5PhmrcPipeline

        return _run_openva_phmrc_arm(
            args,
            InterVA5PhmrcPipeline,
            openva.EngineConfig.for_phmrc(
                openva.INTERVA5,
                phmrc_type=args.phmrc_module,
                hiv=args.hiv,
                malaria=args.malaria,
            ),
            require_convergence=False,
        )

    def make_config():
        return openva.EngineConfig.for_interva5(hiv=args.hiv, malaria=args.malaria)

    return _run_openva_arm(args, InterVA5Pipeline, make_config, require_convergence=False)


def _run_p2(args: argparse.Namespace) -> int:
    """P2: InSilicoVA through openVA — one run over every record, or one fit per fold on PHMRC."""
    from va.engines import openva
    from va.pipelines.p2_insilicova import InSilicoVAPipeline

    if args.phmrc_questionnaire:
        from va.pipelines.openva_phmrc import InSilicoVAPhmrcPipeline

        return _run_openva_phmrc_arm(
            args,
            InSilicoVAPhmrcPipeline,
            openva.EngineConfig.for_phmrc(
                openva.INSILICOVA,
                phmrc_type=args.phmrc_module,
                nsim=args.nsim,
                burnin=args.burnin,
                thin=args.thin,
                seed=args.seed,
                conv_csmf=args.conv_csmf,
            ),
            require_convergence=not args.allow_unconverged,
        )

    def make_config():
        return openva.EngineConfig.for_insilicova(
            nsim=args.nsim,
            burnin=args.burnin,
            thin=args.thin,
            seed=args.seed,
            conv_csmf=args.conv_csmf,
        )

    return _run_openva_arm(
        args,
        InSilicoVAPipeline,
        make_config,
        require_convergence=not args.allow_unconverged,
    )


def _run_openva_phmrc_arm(
    args: argparse.Namespace,
    arm_class: type,
    config,
    *,
    require_convergence: bool,
) -> int:
    """Run one conventional arm on the PHMRC questionnaire: one engine fit per fold.

    On PHMRC input openVA trains, so the arm is fitted inside every fold the runner asks for —
    the outer folds, the inner folds that make the out-of-fold matrix, and the holdout. That is
    31 engine runs for a 5x5 scheme, which for InterVA takes minutes: the fit is fast and the cost
    is the container and the conversion (docs/decisions.md, phmrc-conventional-arms-train).
    """
    from va.cv import run_arm
    from va.engines import openva
    from va.pipelines.openva_phmrc import read_questionnaire
    from va.store import save_arm_run

    space = _load_label_space(args.label_space)
    if space is None:
        return 2
    try:
        refuse_inside_repository(args.work, "The engine's work folder")
    except InsideRepositoryError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        questionnaire = read_questionnaire(args.phmrc_questionnaire, id_column=args.phmrc_id_column)
        absent = questionnaire.missing(dataset.labelled_ids)
        if absent and not args.allow_missing_records:
            raise RunError(
                f"{args.phmrc_questionnaire} has no answers for {len(absent)} of the "
                f"{len(dataset.labelled_ids)} labelled records, the first being {absent[0]}. It "
                "may be another release or another module; pass --allow-missing-records to accept "
                "records the engine cannot answer."
            )
        work = Path(args.work)
        allow_imprecise = tuple(getattr(args, "allow_imprecise", None) or ())
        unknown = sorted(set(allow_imprecise) - set(space.causes))
        if unknown:
            raise RunError(
                f"--allow-imprecise names cause(s) not in label space {space.id!r}: {unknown}"
            )
        arms: list[object] = []

        def make():
            arm = arm_class(
                space,
                questionnaire=questionnaire,
                config=config,
                work_root=work / f"fit-{len(arms):02d}",
                image=args.image or openva.DEFAULT_IMAGE,
                require_convergence=require_convergence,
                allow_imprecise=allow_imprecise,
                overwrite=args.overwrite,
                reuse=bool(getattr(args, "reuse", False)),
            )
            arms.append(arm)
            return arm

        start = time.perf_counter()
        arm_run = run_arm(make, dataset, assignment, progress=_progress)
        seconds = time.perf_counter() - start
        directory = save_arm_run(arm_run, args.results, overwrite=args.overwrite)
        folds = [run.as_dict() for arm in arms for run in arm.fold_runs]
        converged = [arm.converged for arm in arms if arm.converged is not None]
        imprecise = [
            {"fold_id": f["fold_id"], "stage": f["stage"], "causes": f["imprecise_causes"]}
            for f in folds
            if f.get("imprecise_causes")
        ]
        log = {
            "config": arms[0].config(),
            "engine_fits": len(folds),
            "seconds": round(seconds, 1),
            "folds": folds,
            "converged": (all(converged) if converged else None),
            "allow_imprecise": list(allow_imprecise),
            "imprecise_fits": imprecise,
            "reused_fits": sum(1 for f in folds if f.get("reused")),
        }
        (directory / f"{arm_class.id.lower()}.json").write_text(
            json.dumps(log, indent=2) + "\n", encoding="utf-8"
        )
    except (ValueError, RunError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    scored = sum(f["scored_records"] for f in folds)
    no_row = sum(f["records_without_a_row"] for f in folds)
    print(
        f"stored {arm_class.id} in {directory}: {len(folds)} engine fits, {scored} records scored, "
        f"{no_row} of them answered by their fit's cause frequencies, {seconds / 60:.1f} min"
    )
    print(
        f"TRAINED: on PHMRC input openVA fits a model per fold, so {arm_class.id} is a trained "
        "conventional arm here (docs/decisions.md, phmrc-conventional-arms-train)."
    )
    if converged and not all(converged):
        print("STORED WITHOUT CONVERGENCE: this run is not a result (insilicova-convergence).")
    if imprecise:
        named = sorted({c for fit in imprecise for c in fit["causes"]})
        print(
            f"ACCEPTED AS IMPRECISE: {', '.join(named)} in {len(imprecise)} of {len(folds)} fits — "
            "the half-width test failed for those causes alone, with stationarity passing; every "
            "other cause converged. Report their CSMF as not identified by the model on this data "
            "(insilicova-convergence, addendum of 2026-09-28)."
        )
    return 0


def _run_openva_arm(
    args: argparse.Namespace,
    arm_class: type,
    make_config,
    *,
    require_convergence: bool,
) -> int:
    """Run one conventional arm: convert, run the engine once, map, slice, store.

    The engine runs over every record, not once per fold. Neither arm trains on our labels, so a
    fold cannot leak, and InSilicoVA estimates the group's cause fractions jointly.
    """
    space = _load_label_space(args.label_space)
    if space is None:
        return 2
    from va.convert import who2016
    from va.cv import run_arm
    from va.engines import openva
    from va.pipelines.openva_base import CauseMap
    from va.store import save_arm_run

    try:
        refuse_inside_repository(args.work, "The engine's work folder")
    except InsideRepositoryError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        dataset = load_dataset(args.data, space, codebook=args.codebook)
        assignment = read_folds(args.folds)
        check_fold_file(assignment, dataset)
        cause_map = CauseMap.load(args.cause_map) if args.cause_map else CauseMap.load()
        cause_map.check_against(space)
        work = Path(args.work)
        work.mkdir(parents=True, exist_ok=True)
        indicators = Path(args.indicators) if args.indicators else None
        if indicators is None:
            mapping = who2016.load_mapping()
            table = who2016.convert_dataset(dataset, mapping)
            indicators, _ = who2016.write_who2016(
                table,
                work / who2016.DEFAULT_FILENAME,
                mapping=mapping,
                source=args.data,
                out_of_scope=dataset.out_of_scope,
                # Not unconditionally: the file must keep matching the run stored beside it.
                overwrite=args.overwrite,
            )
            print(f"{len(table.rows)} records converted to WHO 2016 indicators: {indicators}")
        absent = sorted(set(dataset.labelled_ids) - _indicator_file_ids(indicators))
        if absent and not args.allow_missing_records:
            # A stale or foreign indicator file would otherwise pass quietly: the records it lacks
            # take the run's cause fractions, and only a count in the last line would show it.
            raise RunError(
                f"{indicators} has no row for {len(absent)} of the {len(dataset.labelled_ids)} "
                f"labelled records, the first being {absent[0]}. It may come from another data "
                "file or an older conversion, and the records it lacks would be scored by the "
                "run's cause fractions. Convert again, or pass --allow-missing-records."
            )
        start = time.perf_counter()
        config = make_config()
        output = openva.run_engine(
            indicators,
            config,
            work / arm_class.id.lower(),
            image=args.image or openva.DEFAULT_IMAGE,
            overwrite=args.overwrite,
            require_convergence=require_convergence,
        )
        _print_engine_run(output)
        arm = arm_class.from_engine(output, cause_map, space)
        missing = arm.records_without_a_row(dataset.labelled_ids)
        arm_run = run_arm(
            lambda: arm_class.from_engine(output, cause_map, space),
            dataset,
            assignment,
            progress=_progress,
        )
        directory = save_arm_run(arm_run, args.results, overwrite=args.overwrite)
        log = {
            "config": {
                "engine": output.meta["config"],
                "engine_config_hash": output.meta["config_hash"],
                "image": output.meta["image"],
                "cause_map": {
                    "id": cause_map.id,
                    "version": cause_map.version,
                    "hash": cause_map.hash,
                    "verified": cause_map.verified,
                    "source": cause_map.source,
                },
                "versions": output.meta["r_session"]["versions"],
            },
            "mapping": arm.report.as_dict(),
            "labelled_records_without_a_row_of_their_own": len(missing),
        }
        if arm.converged is not None:
            log["convergence"] = {
                "converged": arm.converged,
                **output.meta["r_session"]["convergence"],
            }
        (directory / f"{arm_class.id.lower()}.json").write_text(
            json.dumps(log, indent=2) + "\n", encoding="utf-8"
        )
    except (ValueError, RunError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    report = arm.report
    print(
        f"mapped to {len(space)} causes: {report.dropped_by_engine} records dropped by the "
        f"engine, {report.without_probability} left with no probability; {len(missing)} "
        "labelled records got the run's cause fractions instead"
    )
    print(
        "probability dropped as outside the study population (neonatal and stillbirth "
        f"causes): mean {report.out_of_population_mass_mean:.4f}, "
        f"most {report.out_of_population_mass_max:.4f}; "
        f"{report.out_of_population_top_records} record(s) had such a cause on top"
    )
    if arm.converged is False:
        print("STORED WITHOUT CONVERGENCE: this run is not a result (decision 4).")
    if not cause_map.verified:
        print(f"UNVERIFIED cause map {cause_map.id} {cause_map.hash}: check it before reporting.")
    print(f"stored {arm_run.model_id} in {time.perf_counter() - start:.0f}s under {directory}")
    return 0


def _describe(result: object) -> str:
    if is_dataclass(result) and not isinstance(result, type):
        return ", ".join(f"{item.name}={getattr(result, item.name)}" for item in fields(result))
    return str(result)


def _selfcheck() -> int:
    space = get_label_space("phmrc_adult_gs34")
    records = [f"selfcheck-{i:04d}" for i in range(100)]
    for pipeline in (NullUniform(space), NullRandom(space, seed=17)):
        pipeline.fit(records)
        predictions = pipeline.predict(records, stage=Stage.DEV)
        validate(predictions, space)
        top = predictions.top_cause(space)
        print(
            f"{pipeline.id:<18} n={len(predictions)} causes={predictions.n_causes} "
            f"distinct_top={len(set(top))} contract=ok"
        )
    print(f"label space {space.id} hash={space.hash} verified={space.verified}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
