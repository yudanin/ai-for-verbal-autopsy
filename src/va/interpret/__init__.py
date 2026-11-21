"""The interpretability analysis (docs/interpretability-plan.md), on stored predictions.

Every method reads the stored prediction sets of the pipelines H1–H5 use (:mod:`va.interpret.scope`)
for one record set: the pooled outer folds, or, after the plan is frozen, the holdout
(:func:`va.interpret.data.require_freeze`). Nothing here re-runs a pipeline. Each method returns a
plain dictionary of aggregates that :mod:`va.interpret.output` writes as JSON beside the store.

Terms follow the plan: "cases" for the data and the metrics, "deaths" for the people and their
causes.
"""
