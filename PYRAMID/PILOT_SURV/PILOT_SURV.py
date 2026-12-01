"""
PILOT_SURV: leakage-safe time-to-event analysis of ONE fully pre-specified pipeline
(one transformation, one feature selection, one survival model), with the same design as
PILOT in fixed-validation mode:

  - the inner CV of the training set (stratified on the event) only tunes the
    hyperparameters of that pipeline (feature-selection grid included);
  - no selection among models: the reported metrics are those of the pre-specified
    pipeline (criterion "prespecified" in the outputs);
  - the test set is used once; clinical reference model, bootstrap and archetypes as in
    NESTOR_SURV.

Thin wrapper around PYRAMID._engine.surv_engine, as PILOT is around engine.run_nested_cv.
With the same data, seed and settings it reproduces the corresponding pipeline of the
NESTOR_SURV pool. For users who do not want to run the whole NESTOR_SURV search.
"""

from .._engine import surv_engine


def run(parser, args):

	cfg = surv_engine.config_from_args(
		args,
		transformations=[args.transformation],
		fs_algorithms=[args.fs_algorithm],
		models=[args.model],
		selection_criteria=['prespecified'],
		primary_criterion='prespecified',
	)
	surv_engine.run_search(cfg, module='PILOT_SURV')
