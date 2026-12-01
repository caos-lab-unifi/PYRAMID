import sys
import os
import json
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional

from ..utils import log, warn, error, mergeDFs, CustomFormat
from .._engine import engine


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

	transformations: list = None
	samplers: list = None
	fs_algorithms: list = None
	fs_consensus: bool = False
	fs_consensus_min_support: int = None
	fs_n_features_grid: list = None
	fs_C_grid: list = None
	fs_features_per_cluster: int = 5

	save_models: bool = False
	full_fs_sweep: bool = False
	export_candidate_pool: bool = False

	search: str = 'RandomizedSearchCV'
	metric: str = 'f1'
	n_iter: int = 20
	n_bootstrap: int = 2000
	ensemble_weighting: str = 'uniform'
	ensemble_temperature: float = 1.0
	threshold_selection: str = 'fixed'
	fn_fp_cost_ratio: float = 1.0
	calibrate_probabilities: bool = False

	selection_criteria: list = None
	one_se_simplicity: str = 'complexity'

	sampling_strategy: str = 'auto'
	neighbors: int = 5
	robust_parameter: list = None
	n_quantiles: int = 100

	seed: int = None
	threads: int = 1
	verbose: bool = False


def load_features_and_label(input_path, metadata_path, label, additional_path=None, set_name='training', dropped_log=None):

	'''
	Load one feature matrix + label, following the same conventions as the rest of
	PYRAMID (ptid index when available, extraction_ID/diagnostics columns dropped,
	numeric-only, NaN rows dropped). Shared by the training and the (optional) fixed
	external validation set - both must go through identical loading logic so that
	nothing about how the data is read differs between the two.

	Every patient removed on the way is reported (rows with a missing value, or absent
	from the metadata/additional table, are never dropped silently). The counts are
	logged per step; if dropped_log (a list) is
	given, one {'set', 'ptid', 'reason'} record per removed patient is appended to it
	(written to dropped_patients.tsv by run()).
	'''

	try:

		df = pd.read_csv(input_path, sep='\t', index_col='ptid')

	except Exception:

		warn('ptid column not in ' + input_path + ', trying without searching for ptid column')
		df = pd.read_csv(input_path, sep='\t', index_col=None)

	n_read = df.shape[0]
	dropped = []

	untracked = []

	def _track(before_index, after_index, reason):
		after = set(after_index)
		before_set = set(before_index)
		if len(after) and not (after & before_set):
			# The step replaced the index (no common ids): patient-level tracking impossible
			# here, only the count is known.
			untracked.append(f'{reason}: {len(before_set) - len(after)}')
			return
		lost = [p for p in before_index if p not in after]
		dropped.extend({'set': set_name, 'ptid': p, 'reason': reason} for p in lost)

	df = df.drop(columns=[col for col in df.columns if "extraction_ID" in col or "diagnostics" in col])
	df = df.select_dtypes(include=['number'])

	before = list(df.index)
	df.dropna(inplace=True)
	_track(before, df.index, 'nan_in_features')

	if additional_path:

		additional = pd.read_csv(additional_path, sep='\t', index_col='ptid')
		before = list(df.index)
		df = mergeDFs(df, additional)
		_track(before, df.index, 'missing_in_additional')
		before = list(df.index)
		df.dropna(inplace=True)
		_track(before, df.index, 'nan_in_additional')

	metadata = pd.read_csv(metadata_path, sep='\t', index_col='ptid')
	before = list(df.index)
	merged = mergeDFs(df, metadata[[label]])
	_track(before, merged.index, 'missing_in_metadata')
	before = list(merged.index)
	merged.dropna(inplace=True)
	_track(before, merged.index, 'missing_label')

	X = merged.drop(columns=label)
	y = merged[label]

	counts = pd.Series([d['reason'] for d in dropped]).value_counts().to_dict() if dropped else {}
	msg = (f'{set_name} set: {n_read} row(s) read from {os.path.basename(input_path)}, {X.shape[0]} kept, '
		   f'{n_read - X.shape[0]} dropped' + (f' ({", ".join(f"{k}={v}" for k, v in counts.items())})' if counts else ''))

	if untracked:
		msg += f'; not trackable by ptid (index changed by the merge): {", ".join(untracked)}'

	if dropped and set_name != 'training':
		warn(msg + ' - patients removed from the evaluation set, see dropped_patients.tsv')
	else:
		log(msg)

	if dropped_log is not None:
		dropped_log.extend(dropped)

	return X, y


def load_dataset(cfg: Config, dropped_log=None):

	'''Loads the training set. See load_features_and_label for the shared logic.'''

	return load_features_and_label(cfg.INPUT, cfg.metadata, cfg.label, cfg.additional,
								   set_name='training', dropped_log=dropped_log)


def log_environment(outdir):

	'''
	Record exactly which interpreter and library versions produced the run, so that a
	run started from the wrong installation (e.g. a base environment instead of the
	PYRAMID one) can be recognised. Key versions go to the log; the full list of
	installed distributions to environment.txt.
	'''

	import platform
	import socket
	import tempfile
	from importlib import metadata as importlib_metadata

	def _v(name):
		try:
			return importlib_metadata.version(name)
		except Exception:
			return 'not installed'

	key = ['numpy', 'scipy', 'pandas', 'scikit-learn', 'imbalanced-learn', 'joblib', 'matplotlib', 'seaborn']
	log(f'Python {platform.python_version()} ({sys.executable}) on {socket.gethostname()}, '
		f'CONDA_PREFIX={os.environ.get("CONDA_PREFIX", "unset")}, TMPDIR={tempfile.gettempdir()}')
	log('Library versions: ' + ', '.join(f'{k} {_v(k)}' for k in key))

	try:

		dists = sorted({(d.metadata['Name'] or '?', d.version) for d in importlib_metadata.distributions()},
					   key=lambda t: t[0].lower())

		with open(os.path.join(outdir, 'environment.txt'), 'w') as fout:
			fout.write(f'python\t{platform.python_version()}\t{sys.executable}\n')
			fout.write(f'host\t{socket.gethostname()}\n')
			fout.write(f'CONDA_PREFIX\t{os.environ.get("CONDA_PREFIX", "unset")}\n')
			fout.write(f'TMPDIR\t{tempfile.gettempdir()}\n')
			for name, version in dists:
				fout.write(f'{name}\t{version}\n')

	except Exception as e:

		warn(f'Could not write environment.txt: {e}')


def summarize_results(results: dict) -> pd.DataFrame:

	'''One row per (criterion, outer_fold), with all reported metrics as columns.'''

	rows = []

	for crit, fold_results in results.items():

		for fr in fold_results:

			row = {'criterion': crit, 'outer_fold': fr['outer_fold'], 'n_selected': fr['n_selected'],
				   'n_used': fr.get('n_used', fr['n_selected'])}
			row.update(fr['metrics'])
			rows.append(row)

	return pd.DataFrame(rows)


def run(parser, args):

	# Raised as early as possible, automatically - no user action needed. Complements
	# the threading backend in engine.py's run_inner_search (which drastically reduces
	# how many open files/processes a run needs in the first place): this raises the
	# ceiling too, in case anything else in a long run (matplotlib figures, the joblib.
	# Memory pipeline cache, log/output files) still adds up. Can only raise the SOFT
	# limit up to the HARD limit already granted to this user/job by the OS/scheduler -
	# it cannot bypass a hard cap set by the cluster, hence Level 2 doing the heavier
	# lifting of just needing fewer files in the first place.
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
		transformations=args.transformations,
		samplers=args.samplers,
		fs_algorithms=args.fs_algorithms,
		fs_consensus=args.fs_consensus,
		fs_consensus_min_support=args.fs_consensus_min_support,
		fs_n_features_grid=args.fs_n_features_grid,
		fs_C_grid=args.fs_C_grid,
		fs_features_per_cluster=args.fs_features_per_cluster,
		save_models=args.save_models,
		full_fs_sweep=args.full_fs_sweep,
		export_candidate_pool=args.export_candidate_pool,
		search=args.search,
		metric=args.metric,
		n_iter=args.n_iter,
		n_bootstrap=args.n_bootstrap,
		ensemble_weighting=args.ensemble_weighting,
		ensemble_temperature=args.ensemble_temperature,
		threshold_selection=args.threshold_selection,
		fn_fp_cost_ratio=args.fn_fp_cost_ratio,
		calibrate_probabilities=args.calibrate_probabilities,
		selection_criteria=args.selection_criteria,
		one_se_simplicity=getattr(args, 'one_se_simplicity', 'complexity'),
		sampling_strategy=args.sampling_strategy,
		neighbors=args.neighbors,
		robust_parameter=args.robust_parameter,
		n_quantiles=args.n_quantiles,
		seed=args.seed,
		threads=args.threads,
		verbose=args.verbose,
	)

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

	log_environment(cfg.OUT)

	if not cfg.verbose:

		log('Disable scikit-learn warnings')
		warnings.simplefilter('ignore')
		os.environ['PYTHONWARNINGS'] = 'ignore'

	else:

		log('Enable scikit-learn warnings (formatted as [date][Warning] like the rest of the log)')
		from ..utils import redirect_python_warnings
		redirect_python_warnings()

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

	# Cheap, once-only outputs matching FS.py's preprocessing section (computed once
	# upfront, not per fold - unlike the feature-selection plots, which are per
	# winning pipeline per fold and live under plots/<criterion>/outer_fold_N/).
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

		# Apply the SAME Spearman-kept feature set chosen on the training data - the
		# validation set never contributes to which features are kept.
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

	classifier_names = [k.replace('parameters_', '') for k in params.keys()]

	robust_range = tuple(cfg.robust_parameter) if cfg.robust_parameter else (25.0, 75.0)

	log(f'Search space: {len(cfg.transformations)} transformation(s) x {len(cfg.samplers)} sampler(s) x '
		f'{len(cfg.fs_algorithms)} FS algorithm(s)' + (' + consensus' if cfg.fs_consensus else '') +
		f' x {len(classifier_names)} classifier(s)')
	log(f'Outer CV: {cfg.outer_n_splits}-fold x {cfg.outer_n_repeats} repeat(s); '
		f'Inner CV: {cfg.inner_n_splits}-fold x {cfg.inner_n_repeats} repeat(s)')

	if cfg.validation:

		log('Fixed external validation mode: --outer-n-splits/--outer-n-repeats are ignored '
			'(a single training/validation split is used, as provided)')

	import tempfile
	log(f'Inner search: {cfg.search}, metric={cfg.metric}' +
		(f', n_iter={cfg.n_iter}' if cfg.search == 'RandomizedSearchCV' else '') +
		f', seed={cfg.seed}, threads={cfg.threads}')
	log(f'Feature selection grids: n_features={cfg.fs_n_features_grid}, C={cfg.fs_C_grid}, '
		f'features_per_cluster={cfg.fs_features_per_cluster}' +
		(f', consensus min_support={cfg.fs_consensus_min_support if cfg.fs_consensus_min_support is not None else "majority of effective voters"}'
		 if cfg.fs_consensus else ''))
	log(f'Temporary directory for the pipeline cache: {tempfile.gettempdir()}')
	if cfg.fs_consensus:
		log('Consensus voters: each algorithm with its standalone default settings - Lasso/ElasticNet vote with a '
			'fixed C=1.0 (--fs-C-grid applies only to the standalone Lasso/ElasticNet candidates)')
	log(f'Selection criteria: {", ".join(cfg.selection_criteria)}')
	if 'one-se' in cfg.selection_criteria:
		log('one-se: SE = sd/sqrt(J) of the best candidate\'s inner-fold scores; simplest = ' +
			('classifier complexity class, then number of features' if cfg.one_se_simplicity == 'complexity'
			 else 'number of features (classifier complexity class not used)') +
			f', then inner score [--one-se-simplicity {cfg.one_se_simplicity}] '
			'(whole band exported: ensemble_export.one-se-band.tsv)')
	log(f'Solver iteration caps: LogisticRegression max_iter={engine.LR_MAX_ITER}, '
		f'SVC max_iter={engine.SVC_MAX_ITER}, Perceptron max_iter={engine.PERCEPTRON_MAX_ITER} - convergence of every '
		f'final refit recorded in candidate_pool.tsv')
	log(f'Ensemble weighting: {cfg.ensemble_weighting}' +
		(f' (temperature={cfg.ensemble_temperature})' if cfg.ensemble_weighting == 'softmax' else '') +
		(' - exploratory, not the default reported methodology' if cfg.ensemble_weighting != 'uniform' else ''))
	log(f'Threshold selection: {cfg.threshold_selection}' +
		(f' (fn_fp_cost_ratio={cfg.fn_fp_cost_ratio})' if cfg.threshold_selection == 'clinical-cost' else '') +
		(' - exploratory, not the default reported methodology' if cfg.threshold_selection != 'fixed' else '') +
		(', probabilities recalibrated (Platt-style, training-only)' if cfg.calibrate_probabilities else ''))

	if not cfg.validation:

		n_folds_estimate = cfg.outer_n_splits * cfg.outer_n_repeats

		if n_folds_estimate > 5:

			warn(f'Plots are generated for every outer fold x criterion combination '
				 f'(~{n_folds_estimate * len(cfg.selection_criteria)} plot sets here) - this can produce '
				 f'many files/take noticeably longer. Consider a smaller --outer-n-splits/--outer-n-repeats '
				 f'for exploratory runs.')

	out = engine.run_nested_cv(
		X_filtered, y,
		classifier_names=classifier_names,
		params=params,
		transformations=cfg.transformations,
		samplers=cfg.samplers,
		fs_algorithms=cfg.fs_algorithms,
		fs_consensus=cfg.fs_consensus,
		fs_consensus_min_support=cfg.fs_consensus_min_support,
		outer_n_splits=cfg.outer_n_splits, outer_n_repeats=cfg.outer_n_repeats,
		inner_n_splits=cfg.inner_n_splits, inner_n_repeats=cfg.inner_n_repeats,
		search=cfg.search, metric=cfg.metric,
		selection_criteria=tuple(cfg.selection_criteria),
		seed=cfg.seed, threads=cfg.threads, n_iter=cfg.n_iter, n_bootstrap=cfg.n_bootstrap,
		ensemble_weighting=cfg.ensemble_weighting, ensemble_temperature=cfg.ensemble_temperature,
		threshold_selection=cfg.threshold_selection, fn_fp_cost_ratio=cfg.fn_fp_cost_ratio,
		calibrate_probabilities=cfg.calibrate_probabilities,
		robust_range=robust_range, n_quantiles=cfg.n_quantiles,
		sampling_strategy=cfg.sampling_strategy, neighbors=cfg.neighbors,
		fs_n_features_grid=cfg.fs_n_features_grid, fs_C_grid=cfg.fs_C_grid,
		fs_features_per_cluster=cfg.fs_features_per_cluster,
		X_validation=X_validation, y_validation=y_validation,
		plot_dir=os.path.join(cfg.OUT, 'plots'),
		table_dir=os.path.join(cfg.OUT, 'tables'),
		save_models=cfg.save_models, full_fs_sweep=cfg.full_fs_sweep,
		export_candidate_pool=cfg.export_candidate_pool,
		one_se_simplicity=cfg.one_se_simplicity,
	)

	summary = summarize_results(out['results'])
	summary.to_csv(os.path.join(cfg.OUT, 'outer_fold_results.tsv'), sep='\t', index=False)

	if not summary.empty:

		agg = summary.drop(columns=['outer_fold']).groupby('criterion').agg(['mean', 'std', 'count'])
		agg.to_csv(os.path.join(cfg.OUT, 'summary_by_criterion.tsv'), sep='\t')

		log('Summary across outer folds:')

		for crit in cfg.selection_criteria:

			crit_rows = summary[summary['criterion'] == crit]

			if crit_rows.empty:
				continue

			log(f'  {crit}: AUC = {crit_rows["roc_auc"].mean():.4f} +/- {crit_rows["roc_auc"].std():.4f} '
				f'(n={len(crit_rows)} outer folds)')

	else:

		warn('No outer fold produced a usable result for any criterion - check failures.tsv')

	if out['clinical_metrics_summary']:

		clinical_summary = pd.concat(out['clinical_metrics_summary'].values(), ignore_index=True)
		clinical_summary.to_csv(os.path.join(cfg.OUT, 'clinical_metrics_summary.tsv'), sep='\t', index=False)
		log(f'Wrote clinical_metrics_summary.tsv (accuracy/balanced accuracy/sensitivity/specificity/PPV/NPV/F1/ROC-AUC/PR-AUC/'
			f'Brier score/log loss/calibration slope+intercept, each with a patient-level bootstrap 95% CI, '
			f'pooled across all outer folds - one block per selection criterion)')

	else:

		warn('No criterion produced a pooled clinical-metrics summary - check the log above for why')

	export_criteria = list(cfg.selection_criteria) + (['one-se-band'] if 'one-se' in cfg.selection_criteria else [])

	for crit in export_criteria:

		engine.save_ensemble_export(
			out['ensemble_export_rows'],
			os.path.join(cfg.OUT, f'ensemble_export.{crit}.tsv'),
			criterion=crit,
		)

	if out.get('full_pool_validation_rows'):

		pool_val = pd.DataFrame(out['full_pool_validation_rows'])
		pool_val.to_csv(os.path.join(cfg.OUT, 'full_pool_validation_predictions.tsv'), sep='\t', index=False)
		pd.DataFrame({'ptid': out['full_pool_validation_ptid']}).to_csv(
			os.path.join(cfg.OUT, 'full_pool_validation_ptid.tsv'), sep='\t', index=False)
		log(f'Wrote {pool_val.shape[0]} row(s) to full_pool_validation_predictions.tsv (validation probabilities of every '
			f'pipeline, in the patient order of full_pool_validation_ptid.tsv - descriptive only, never used for selection)')

	if cfg.export_candidate_pool and out['candidate_pool_rows']:

		pool_df = pd.DataFrame(out['candidate_pool_rows'])
		pool_df.to_csv(os.path.join(cfg.OUT, 'candidate_pool.tsv'), sep='\t', index=False)
		log(f'Wrote {pool_df.shape[0]} row(s) to candidate_pool.tsv (every candidate explored, inner scores only - '
			f'for downstream enrichment analysis)')

	if out.get('search_space_rows'):

		space_df = pd.DataFrame(out['search_space_rows']).fillna(0)
		space_df.to_csv(os.path.join(cfg.OUT, 'search_space_effective.tsv'), sep='\t', index=False)
		log(f'Wrote search_space_effective.tsv (pipelines declared vs. completed per sampler and per '
			f'transformation, failures broken down by reason)')

	if out.get('consensus_diagnostics_rows'):

		diag_df = pd.DataFrame(out['consensus_diagnostics_rows'])
		diag_df.to_csv(os.path.join(cfg.OUT, 'consensus_diagnostics.tsv'), sep='\t', index=False)
		log(f'Wrote {diag_df.shape[0]} row(s) to consensus_diagnostics.tsv (votes of every consensus fit: '
			f'per-voter selections, failed voters, support reached)')

	if out['failures']:

		failures_df = pd.DataFrame(out['failures'])
		failures_df.to_csv(os.path.join(cfg.OUT, 'failures.tsv'), sep='\t', index=False)
		warn(f"{len(out['failures'])} failure(s) recorded during the run, see failures.tsv")

		stage = failures_df['stage'].fillna('fold') if 'stage' in failures_df.columns else pd.Series('fold', index=failures_df.index)
		reason = failures_df['reason'].fillna('unknown') if 'reason' in failures_df.columns else pd.Series('unknown', index=failures_df.index)

		for (st, rs), cnt in pd.crosstab(stage, reason).stack().items():
			if cnt:
				log(f'  failures - stage={st}, reason={rs}: {cnt}')

	log('NESTOR done')
	sys.exit(0)