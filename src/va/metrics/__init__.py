"""Metric layer: individual agreement, CSMF accuracy, CCCSMF, calibration, comparison.

Defined once and used by every arm and every report, so that a number in one table means
the same as a number in another. The choices that had to be pinned live in the submodule
docstrings and in HARNESS.md §4-§6:

* CSMF is probability-aggregated by default — close to, but not identical to, what openVA
  reports (see :mod:`va.metrics.csmf`);
* CSMF accuracy is reported twice: on the test set's natural composition, which any calibrated
  model matches on a stratified fold, and averaged over 500 resampled Dirichlet compositions
  (Murray et al. 2011), which is the figure that carries evidence and the one H5 is decided on;
* abstention counts as disagreement in the all-records agreement number, and per-cause rates
  and CCC are conditional on answering, with coverage shown beside them;
* per-cause rates below 10 answered records are withheld, with the denominators shown;
* paired differences use a 10,000-replicate bootstrap with records resampled jointly.

The acceptance test for this layer is the null pipelines: an uninformative arm must land at
chance. See :data:`va.metrics.csmf.CHANCE_CSMF_ACCURACY` for what "chance" means here, and
why it is an expectation over random true CSMFs rather than a property of any one dataset.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from va.contract import PredictionSet, validate
from va.labels import LabelSpace
from va.metrics.agreement import (
    MIN_CAUSE_SUPPORT,
    Agreement,
    CauseRate,
    Discordance,
    assigned_causes,
    chance_corrected_concordance,
    discordance,
    individual_agreement,
    per_cause_sensitivity,
)
from va.metrics.calibration import (
    N_BINS,
    Bin,
    Reliability,
    reliability_curve,
    top_label_confidence,
)
from va.metrics.classification import (
    Classification,
    classification_scores,
    pccc,
    top_k_agreement,
)
from va.metrics.csmf import (
    ASSIGNMENT,
    CHANCE_CSMF_ACCURACY,
    COMPOSITION_SEED,
    N_COMPOSITIONS,
    NATURAL,
    PROBABILITY,
    RESAMPLED,
    MetricError,
    cccsmf,
    compositions,
    csmf,
    csmf_accuracy,
    csmf_accuracy_resampled,
    csmf_from_causes,
    csmf_from_probs,
    truth_vector,
)
from va.metrics.inference import (
    BOOTSTRAP_SEED,
    CLAUDE_FAMILY,
    H1_ALPHA,
    H1_FAMILY,
    H1_FIRST_STEP_ALPHA,
    H1_LEVEL,
    H1_MARGIN,
    H1_ONE_SIDED_ALPHA,
    H5_COMPOSITION,
    H5_CSMF_MARGIN,
    H5_LEVEL,
    N_BOOTSTRAP,
    H1Result,
    H5Result,
    HolmResult,
    Interval,
    Outcome,
    bootstrap_p_above_margin,
    h1_claude_decision,
    h1_decision,
    h5_claude_decision,
    h5_decision,
    holm,
    mcnemar_p,
    minimum_detectable_effect,
    minimum_effect_for_superiority,
    paired_bootstrap,
    paired_bootstrap_statistic,
    paired_csmf_difference,
    superiority_power,
)

__all__ = [
    "ASSIGNMENT",
    "BOOTSTRAP_SEED",
    "CHANCE_CSMF_ACCURACY",
    "COMPOSITION_SEED",
    "H1_ALPHA",
    "CLAUDE_FAMILY",
    "H1_FAMILY",
    "H1_FIRST_STEP_ALPHA",
    "H1_LEVEL",
    "H1_MARGIN",
    "H1_ONE_SIDED_ALPHA",
    "H5_COMPOSITION",
    "H5_CSMF_MARGIN",
    "H5_LEVEL",
    "MIN_CAUSE_SUPPORT",
    "N_BINS",
    "N_BOOTSTRAP",
    "N_COMPOSITIONS",
    "NATURAL",
    "PROBABILITY",
    "RESAMPLED",
    "Agreement",
    "ArmReport",
    "Bin",
    "CauseRate",
    "Discordance",
    "H1Result",
    "H5Result",
    "HolmResult",
    "Interval",
    "MetricError",
    "Outcome",
    "Reliability",
    "assigned_causes",
    "bootstrap_p_above_margin",
    "cccsmf",
    "chance_corrected_concordance",
    "compositions",
    "csmf",
    "csmf_accuracy",
    "csmf_accuracy_resampled",
    "csmf_from_causes",
    "csmf_from_probs",
    "discordance",
    "evaluate",
    "h1_claude_decision",
    "h1_decision",
    "h5_claude_decision",
    "h5_decision",
    "holm",
    "individual_agreement",
    "mcnemar_p",
    "minimum_detectable_effect",
    "minimum_effect_for_superiority",
    "paired_bootstrap",
    "paired_bootstrap_statistic",
    "paired_csmf_difference",
    "per_cause_sensitivity",
    "reliability_curve",
    "superiority_power",
    "top_label_confidence",
    "truth_vector",
]


#: The k of the top-k agreement reported beside top-1 (Chen et al. 2025 report Top-5).
TOP_K = 5


@dataclass(frozen=True)
class ArmReport:
    """Everything the harness reports for one arm on one set of records.

    Carries provenance so that a stored report can never be separated from the stage,
    fold and configuration that produced it.
    """

    model_id: str
    stage: str
    fold_id: str | None
    #: Which threshold policy set the abstention flags. ``None`` when none has run, which
    #: means every number here is an answer-everything number whether or not it says so.
    abstention_policy: str | None
    agreement: Agreement
    #: Chance-corrected concordance, averaged over the causes that reach the support floor.
    #: ``None`` when no cause does.
    ccc: float | None
    #: How many causes :attr:`ccc` averages over. A CCC over 3 causes and one over 30 are
    #: different numbers, so the count travels with the value. 0 when ``ccc`` is ``None``.
    ccc_n_causes: int
    #: CSMF accuracy against the records' own cause composition. Descriptive only: on a
    #: stratified fold a calibrated model matches that composition whether or not it reads a
    #: single record, so a high value here is not evidence (:mod:`va.metrics.csmf`).
    csmf_accuracy: float
    cccsmf: float
    #: CSMF accuracy averaged over 500 resampled Dirichlet compositions (Murray et al. 2011),
    #: fixed by seed so every arm meets the same compositions. The H5 figure.
    csmf_accuracy_resampled: float
    cccsmf_resampled: float
    calibration: Reliability
    per_cause: tuple[CauseRate, ...]
    #: Measures other studies report, for comparison (:mod:`va.metrics.classification`):
    #: top-5 agreement (``None`` when there are five causes or fewer), PCCC(1), and precision,
    #: recall, F1 and Cohen's kappa on the assigned top causes.
    top5: float | None = None
    pccc1: float | None = None
    classification: Classification | None = None
    #: The chance level CCCSMF subtracts: 0.632 for the cause list, the simulated value for a
    #: grouped level (:func:`va.metrics.csmf.chance_csmf_accuracy`).
    csmf_chance: float = CHANCE_CSMF_ACCURACY

    def summary(self) -> str:
        conditional = self.agreement.conditional_agreement
        conditional_text = "n/a" if conditional is None else f"{conditional:.3f}"
        policy = self.abstention_policy or "none"
        return (
            f"{self.model_id} [{self.stage}] policy={policy} "
            f"agreement={self.agreement.agreement:.3f} "
            f"(coverage={self.agreement.coverage:.3f}, answered={conditional_text}) "
            f"CSMFacc={self.csmf_accuracy_resampled:.3f} CCCSMF={self.cccsmf_resampled:+.3f} "
            f"(natural composition {self.csmf_accuracy:.3f}/{self.cccsmf:+.3f}) "
            f"ECE={self.calibration.ece:.3f}"
            + (f" top5={self.top5:.3f}" if self.top5 is not None else "")
            + (f" PCCC1={self.pccc1:+.3f}" if self.pccc1 is not None else "")
            + (
                f" kappa={self.classification.kappa:.3f} F1w={self.classification.f1_weighted:.3f}"
                if self.classification is not None
                else ""
            )
        )


def evaluate(
    predictions: PredictionSet,
    truth: Mapping[str, str],
    label_space: LabelSpace,
    *,
    csmf_method: str = PROBABILITY,
    min_support: int = MIN_CAUSE_SUPPORT,
    csmf_chance: float = CHANCE_CSMF_ACCURACY,
    top_k: int = TOP_K,
) -> ArmReport:
    """Score one arm against the reference standard. One call per arm, per stage.

    Records are scored exactly as the prediction set defines them; a record without a
    reference cause is an error, not a silent drop, because dropping records changes the
    CSMF denominator.

    Abstention is applied per the split documented in :mod:`va.metrics.agreement`: as
    disagreement in the all-records agreement number, and conditional-on-answering in the
    per-cause rates and CCC. The policy that produced the flags is carried into the report,
    so a cutoff run and a no-cutoff run can never be confused for each other.
    """
    # Re-check the contract here, not only on the way out of a pipeline. This is the
    # reporting entry point, and the label-space hash check is what stops a set produced
    # against one cause list being scored against a reordered one — which yields a
    # plausible-looking number rather than an error.
    validate(predictions, label_space)

    predicted, reference = assigned_causes(predictions, label_space, truth)
    assert reference is not None  # truth was given

    agreement = individual_agreement(predicted, reference, predictions.abstain)
    predicted_csmf = csmf(predictions, method=csmf_method)
    reference_csmf = truth_vector(predictions.record_ids, truth, label_space)
    accuracy = csmf_accuracy(predicted_csmf, reference_csmf)
    truth_index = np.array(
        [label_space.index(truth[r]) for r in predictions.record_ids], dtype=np.int64
    )
    resampled = csmf_accuracy_resampled(
        predictions.probs, truth_index, len(label_space), method=csmf_method
    )

    confidence = top_label_confidence(predictions.probs)
    matched = [p == r for p, r in zip(predicted, reference, strict=True)]

    try:
        ccc = chance_corrected_concordance(
            predicted,
            reference,
            label_space,
            abstain=predictions.abstain,
            min_support=min_support,
        )
    except MetricError:
        ccc = None  # no cause reaches the support floor; report the per-cause table instead

    per_cause = tuple(
        per_cause_sensitivity(
            predicted,
            reference,
            label_space,
            abstain=predictions.abstain,
            min_support=min_support,
        )
    )
    return ArmReport(
        model_id=predictions.provenance.model_id,
        stage=predictions.provenance.stage.value,
        fold_id=predictions.provenance.fold_id,
        abstention_policy=predictions.provenance.abstention_policy,
        agreement=agreement,
        ccc=ccc,
        # The same rows CCC averaged over: same abstention flags, same support floor.
        ccc_n_causes=0 if ccc is None else sum(rate.reportable for rate in per_cause),
        csmf_accuracy=accuracy,
        cccsmf=cccsmf(accuracy, chance=csmf_chance),
        csmf_accuracy_resampled=resampled,
        cccsmf_resampled=cccsmf(resampled, chance=csmf_chance),
        # Calibration deliberately ignores abstention: it measures the raw probability the
        # policy acts on, so thresholding its input would be circular.
        calibration=reliability_curve(confidence, matched),
        per_cause=per_cause,
        # Top-k only where k leaves something to rank: a grouped level of five groups or fewer
        # would score 1 by construction.
        top5=(
            top_k_agreement(predictions.probs, truth_index, top_k)
            if len(label_space) > top_k
            else None
        ),
        pccc1=pccc(agreement.agreement, len(label_space)),
        classification=classification_scores(predicted, reference, predictions.abstain),
        csmf_chance=csmf_chance,
    )
