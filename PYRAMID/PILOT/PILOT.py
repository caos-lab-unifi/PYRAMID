"""
PILOT: leakage-safe nested cross-validation of ONE fully pre-specified radiomics pipeline
(one transformation, one sampler, one feature selection, one classifier).

The inner CV only tunes the hyperparameters of that pipeline (feature-selection grid
included); there is no selection among models, so the reported metrics are those of the
pre-specified pipeline (criterion "prespecified" in the outputs). With the same data, seed
and settings, PILOT reproduces the corresponding pipeline of the NESTOR pool (same engine).
"""

import sys
import os
import json
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass

from ..utils import log, warn, error, mergeDFs, CustomFormat
from .._engine import engine
from ..NESTOR.NESTOR import load_dataset as _load_dataset, load_features_and_label, summarize_results, log_environment


@dataclass
class Config:

	INPUT: str = ''
	metadata: str = ''
	label: str = ''
	OUT: str = ''
	json: str = ''
	additional: str = ''

	validation: str = ''
	metadata_validation: str = ''
	additional_validation: str = ''

	outer_n_splits: int = 5
	outer_n_repeats: int = 5
	inner_n_splits: int = 3
	inner_n_repeats: int = 1

	transformation: str = 'none'
	sampler: str = 'none'
	fs_algorithm: str = 'ANOVA'
	classifier: str = ''
	fs_consensus_algorithms: list = None
	fs_consensus_min_support: int = None

	fs_n_features_grid: list = None
	fs_C_grid: list = None
	fs_features_per_cluster: int = 5

	save_models: bool = False
	full_fs_sweep: bool = False

	search: str = 'RandomizedSearchCV'
	metric: str = 'f1'
	n_iter: int = 20
	n_bootstrap: int = 2000
	threshold_selection: str = 'fixed'
	fn_fp_cost_ratio: float = 1.0
	calibrate_probabilities: bool = False

	sampling_strategy: str = 'auto'
	neighbors: int = 5
	robust_parameter: list = None
	n_quantiles: int = 100

	seed: int = None
	threads: int = 1
	verbose: bool = False


def load_dataset(cfg: Config, dropped_log=None):

	'''Delegates to NESTOR.load_dataset - PILOT reads data the same way.'''

	return _load_dataset(cfg, dropped_log=dropped_log)


def run(parser, args):

	# See NESTOR.run() for the full rationale - same reasoning, both modules
	# share engine.run_nested_cv and can hit the same "Too many open files" failure mode.
	try:

		import resource
		soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)

		if soft < hard:
			resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
			log(f'Raised the open-file limit (RLIMIT_NOFILE) from {soft} to {hard} for this run')

	except (ImportError, ValueError, OSError) as e:

		warn(f'Could not raise the open-file limit (RLIMIT_NOFILE): {e}. A very long/wide run may hit '
			 f'"Too many open files" - if it does, try raising it manually before launching '
			 f'(e.g. "ulimit -n 65536"), subject to your system/cluster\'s hard limit.')

	cfg = Config(
		INPUT=args.input,
		metadata=args.metadata,
		label=args.label,
		OUT=args.output,
		json=args.json,
		additional=args.additional,
		validation=args.validation,
		metadata_validation=args.metadata_validation,
		additional_validation=args.additional_validation,
		outer_n_splits=args.outer_n_splits,
		outer_n_repeats=args.outer_n_repeats,
		inner_n_splits=args.inner_n_splits,
		inner_n_repeats=args.inner_n_repeats,
		transformation=args.transformation,
		sampler=args.sampler,
		fs_algorithm=args.fs_algorithm,
		classifier=args.classifier,
		fs_consensus_algorithms=args.fs_consensus_algorithms,
		fs_consensus_min_support=args.fs_consensus_min_support,
		fs_n_features_grid=args.fs_n_features_grid,
		fs_C_grid=args.fs_C_grid,
		fs_features_per_cluster=args.fs_features_per_cluster,
		save_models=args.save_models,
		full_fs_sweep=args.full_fs_sweep,
		search=args.search,
		metric=args.metric,
		n_iter=args.n_iter,
		n_bootstrap=args.n_bootstrap,
		threshold_selection=args.threshold_selection,
		fn_fp_cost_ratio=args.fn_fp_cost_ratio,
		calibrate_probabilities=args.calibrate_probabilities,
		sampling_strategy=args.sampling_strategy,
		neighbors=args.neighbors,
		robust_parameter=args.robust_parameter,
		n_quantiles=args.n_quantiles,
		seed=args.seed,
		threads=args.threads,
		verbose=args.verbose,
	)

	if cfg.fs_algorithm == 'consensus' and (not cfg.fs_consensus_algorithms or len(cfg.fs_consensus_algorithms) < 2):

		error("--fs-algorithm consensus requires --fs-consensus-algorithms with at least 2 algorithms "
			  "(a consensus of 1 algorithm has no achievable min_support and silently keeps all features - see engine.ConsensusSelector)")
		sys.exit(1)

	if not os.path.exists(cfg.OUT):

		try:

			os.makedirs(cfg.OUT)

		except Exception as e:

			error('Cannot create the output folder: ' + str(e))
			sys.exit(1)

	else:

		if not os.access(os.path.abspath(cfg.OUT), os.W_OK):

			error('Missing write permissions on the output folder')
			sys.exit(1)

		elif os.listdir(os.path.abspath(cfg.OUT)):

			error('The output folder is not empty: specify another output folder or clean the current one')
			sys.exit(1)

	# Same traceability as NESTOR: interpreter and library
	# versions in the log and in environment.txt.
	log_environment(cfg.OUT)

	if not cfg.verbose:

		log('Disable scikit-learn warnings')
		warnings.simplefilter('ignore')
		os.environ['PYTHONWARNINGS'] = 'ignore'

	else:

		log('Enable scikit-learn warnings (formatted as [date][Warning] like the rest of the log)')
		from ..utils import redirect_python_warnings
		redirect_python_warnings()

	# Every patient removed while loading, training and validation, with the reason
	# - written to dropped_patients.tsv as in NESTOR.
	dropped_patients = []

	try:

		X, y = load_dataset(cfg, dropped_log=dropped_patients)

	except Exception as e:

		error('Unable to load dataset: ' + str(e))
		sys.exit(1)

	log(f'Loaded dataset: {X.shape[0]} samples, {X.shape[1]} features, label "{cfg.label}"')

	X_filtered, removed_features = engine.spearman_prefilter(X)

	with open(os.path.join(cfg.OUT, 'removed.spearman.txt'), 'w') as fout:

		for feature in removed_features:

			fout.write(feature + '\n')

	engine.plot_correlation_matrix(X, cfg.OUT)
	# NOTE: unlike the original standalone SLIC->FS sequence, sampling never touches
	# the whole training set here - it only happens inside each fold's Pipeline.fit(),
	# refit per fold, never as a standalone upfront step. This file is therefore just
	# the Spearman-filtered raw training set (never resampled) - named accordingly,
	# not "sampled".
	X_filtered.assign(**{cfg.label: y}).to_csv(os.path.join(cfg.OUT, 'train.filtered.tsv'), sep='\t', index=True)

	X_validation, y_validation = None, None

	if cfg.validation:

		try:

			X_validation, y_validation = load_features_and_label(
				cfg.validation, cfg.metadata_validation, cfg.label, cfg.additional_validation,
				set_name='validation', dropped_log=dropped_patients)

		except Exception as e:

			error('Unable to load validation dataset: ' + str(e))
			sys.exit(1)

		missing_in_val = [c for c in X_filtered.columns if c not in X_validation.columns]

		if missing_in_val:

			error(f'Validation set is missing {len(missing_in_val)} feature(s) present in training '
				  f'after the Spearman prefilter: {missing_in_val[:10]}{"..." if len(missing_in_val) > 10 else ""}')
			sys.exit(1)

		X_validation = X_validation[X_filtered.columns]

		log(f'Loaded fixed external validation set: {X_validation.shape[0]} samples '
			f'(never used for candidate selection, only for the final held-out evaluation)')

	pd.DataFrame(dropped_patients, columns=['set', 'ptid', 'reason']).to_csv(
		os.path.join(cfg.OUT, 'dropped_patients.tsv'), sep='\t', index=False)

	try:

		with open(cfg.json, 'r') as f:
			params = json.load(f)

	except Exception as e:

		error('Unable to read JSON parameters file ' + cfg.json + ': ' + str(e))
		sys.exit(1)

	# Only the grid of the pre-specified classifier is used; the JSON may hold others
	# (e.g. the full parameters.json of NESTOR), which are ignored and listed in the log.
	key = f'parameters_{cfg.classifier}'

	if key not in params:

		error(f'{cfg.json} has no "{key}" entry: the hyperparameter grid of --classifier {cfg.classifier} '
			  f'is required (entries found: {", ".join(params) or "none"})')
		sys.exit(1)

	ignored = [k for k in params if k != key]

	if ignored:
		log(f'JSON: using {key}; {len(ignored)} other entr{"y" if len(ignored) == 1 else "ies"} ignored '
			f'({", ".join(k.replace("parameters_", "") for k in ignored)})')

	params = {key: params[key]}
	classifier_names = [cfg.classifier]

	robust_range = tuple(cfg.robust_parameter) if cfg.robust_parameter else (25.0, 75.0)

	pipeline_desc = f'{cfg.transformation} / {cfg.sampler} / {cfg.fs_algorithm}'

	if cfg.fs_algorithm == 'consensus':
		pipeline_desc += (f' ({"+".join(cfg.fs_consensus_algorithms)}, min_support='
						  f'{cfg.fs_consensus_min_support if cfg.fs_consensus_min_support is not None else "majority of effective voters"})')

	pipeline_desc += f' / {cfg.classifier}'

	log(f'Pre-specified pipeline: {pipeline_desc} (the inner CV tunes its hyperparameters only)')
	log(f'Outer CV: {cfg.outer_n_splits}-fold x {cfg.outer_n_repeats} repeat(s); '
		f'Inner CV: {cfg.inner_n_splits}-fold x {cfg.inner_n_repeats} repeat(s)')

	if cfg.validation:

		log('Fixed external validation mode: --outer-n-splits/--outer-n-repeats are ignored '
			'(a single training/validation split is used, as provided)')

	log('No selection among models: the metrics are those of the pre-specified pipeline (criterion "prespecified")')
	log(f'Threshold selection: {cfg.threshold_selection}' +
		(f' (fn_fp_cost_ratio={cfg.fn_fp_cost_ratio})' if cfg.threshold_selection == 'clinical-cost' else '') +
		(' - exploratory, not the default reported methodology' if cfg.threshold_selection != 'fixed' else '') +
		(', probabilities recalibrated (Platt-style, training-only)' if cfg.calibrate_probabilities else ''))

	if cfg.fs_algorithm == 'consensus':
		fs_algorithms = []
		fs_consensus = True
		fs_consensus_algorithms = cfg.fs_consensus_algorithms
	else:
		fs_algorithms = [cfg.fs_algorithm]
		fs_consensus = False
		fs_consensus_algorithms = None

	out = engine.run_nested_cv(
		X_filtered, y,
		classifier_names=classifier_names,
		params=params,
		transformations=[cfg.transformation],
		samplers=[cfg.sampler],
		fs_algorithms=fs_algorithms,
		fs_consensus=fs_consensus,
		fs_consensus_algorithms=fs_consensus_algorithms,
		fs_consensus_min_support=cfg.fs_consensus_min_support,
		outer_n_splits=cfg.outer_n_splits, outer_n_repeats=cfg.outer_n_repeats,
		inner_n_splits=cfg.inner_n_splits, inner_n_repeats=cfg.inner_n_repeats,
		search=cfg.search, metric=cfg.metric,
		selection_criteria=('prespecified',),
		seed=cfg.seed, threads=cfg.threads, n_iter=cfg.n_iter, n_bootstrap=cfg.n_bootstrap,
		threshold_selection=cfg.threshold_selection, fn_fp_cost_ratio=cfg.fn_fp_cost_ratio,
		calibrate_probabilities=cfg.calibrate_probabilities,
		robust_range=robust_range, n_quantiles=cfg.n_quantiles,
		sampling_strategy=cfg.sampling_strategy, neighbors=cfg.neighbors,
		fs_n_features_grid=cfg.fs_n_features_grid, fs_C_grid=cfg.fs_C_grid,
		fs_features_per_cluster=cfg.fs_features_per_cluster,
		evaluate_full_pool=False,
		X_validation=X_validation, y_validation=y_validation,
		plot_dir=os.path.join(cfg.OUT, 'plots'),
		table_dir=os.path.join(cfg.OUT, 'tables'),
		save_models=cfg.save_models, full_fs_sweep=cfg.full_fs_sweep,
	)

	summary = summarize_results(out['results'])
	summary.to_csv(os.path.join(cfg.OUT, 'outer_fold_results.tsv'), sep='\t', index=False)

	if not summary.empty:

		log(f'Summary across outer folds: AUC = {summary["roc_auc"].mean():.4f} +/- {summary["roc_auc"].std():.4f} '
			f'(n={len(summary)} outer folds)')

	else:

		warn('No outer fold produced a usable result - check failures.tsv')

	if out['clinical_metrics_summary']:

		clinical_summary = pd.concat(out['clinical_metrics_summary'].values(), ignore_index=True)
		clinical_summary.to_csv(os.path.join(cfg.OUT, 'clinical_metrics_summary.tsv'), sep='\t', index=False)
		log(f'Wrote clinical_metrics_summary.tsv (accuracy/sensitivity/specificity/PPV/NPV/F1/ROC-AUC/PR-AUC/'
			f'Brier score/log loss/calibration slope+intercept, each with a patient-level bootstrap 95% CI, '
			f'pooled across all outer folds - pre-specified pipeline)')

	else:

		warn('No pooled clinical-metrics summary produced - check the log above for why')

	if not out['ensemble_export_rows']:

		# The single pre-specified pipeline failed on every outer fold (e.g. the feature selection kept
		# no feature for any sampled hyperparameter): nothing to evaluate. Stop with the reason instead
		# of failing later on an empty table.
		if out['failures']:
			pd.DataFrame(out['failures']).to_csv(os.path.join(cfg.OUT, 'failures.tsv'), sep='\t', index=False)
		error('The pre-specified pipeline could not be fitted on any outer fold: no model to evaluate. '
			  'See the warnings above and failures.tsv (e.g. widen --fs-C-grid / --fs-n-features-grid or raise --n-iter)')
		sys.exit(1)

	engine.save_ensemble_export(
		out['ensemble_export_rows'],
		os.path.join(cfg.OUT, 'ensemble_export.prespecified.tsv'),
		criterion='prespecified',
	)

	if out.get('consensus_diagnostics_rows'):

		diag_df = pd.DataFrame(out['consensus_diagnostics_rows'])
		diag_df.to_csv(os.path.join(cfg.OUT, 'consensus_diagnostics.tsv'), sep='\t', index=False)
		log(f'Wrote {diag_df.shape[0]} row(s) to consensus_diagnostics.tsv (votes of every consensus fit: '
			f'per-voter selections, failed voters, support reached)')

	if out['failures']:

		pd.DataFrame(out['failures']).to_csv(os.path.join(cfg.OUT, 'failures.tsv'), sep='\t', index=False)
		warn(f"{len(out['failures'])} failure(s) recorded during the run, see failures.tsv")

	log('PILOT done')
	sys.exit(0)