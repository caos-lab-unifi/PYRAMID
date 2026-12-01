"""
NESTOR_SURV: leakage-safe time-to-event pipeline search over the full search space
(transformations x feature selection x survival models), with the same design as
NESTOR in fixed-validation mode: everything fitted inside the inner CV of the training
set, selection on inner scores only, the test set used once.

Thin wrapper around PYRAMID._engine.surv_engine (see its docstring for the design and
the outputs), as NESTOR is around engine.run_nested_cv.
"""

from .._engine import surv_engine


def run(parser, args):

	cfg = surv_engine.config_from_args(args)
	surv_engine.run_search(cfg, module='NESTOR_SURV')
