"""
Shared survival engine of NESTOR_SURV and PILOT_SURV (leakage-safe time-to-event
pipeline search with a fixed training/test split). Not a CLI command: NESTOR_SURV
(full search space) and PILOT_SURV (one pre-specified transformation + feature
selection, survival models compared) are thin wrappers around run_search(), as
NESTOR and PILOT are around engine.run_nested_cv().

Does not modify, and is not used by, NESTOR/PILOT (engine.py): it only reuses
engine.make_transformer, engine.spearman_prefilter and engine.select_top_fraction.

Design (read before extending)
------------------------------
  - Training and test set are provided by the user (a fixed split).
    The test set is touched ONCE, after every choice has been made on the training
    set, and never influences any of them.
  - Unsupervised cleaning only, once, upfront, on the training set: zero-variance
    columns and the Spearman prefilter (engine.spearman_prefilter, the same function
    NESTOR uses). Neither looks at the outcome.
  - Everything that looks at the outcome or is fitted on data is a step of one
    scikit-learn Pipeline (transform -> select -> model), refit on every inner fold:
    data transformation, VIF cleaning, univariate Cox ranking, Lasso/ElasticNet Cox
    selection, the survival model and its hyperparameters. In the former SURV module
    (flat workflow, removed from PYRAMID) the transformation,
    univariate Cox, VIF and the Coxnet alpha path were computed once on the whole
    training set before the CV used for tuning.
  - Inner CV: repeated K-fold stratified on the EVENT indicator (the former SURV module stratified on
    the (event, time) pairs, i.e. effectively not at all). Score: Harrell's c-index
    (the estimator's own score(), which handles the direction of the prediction).
  - Selection: pipelines ranked by mean inner c-index; criteria best / top1 / top5 /
    top10 (top-k = top k% of the completed pipelines, engine.select_top_fraction,
    same tie policy as NESTOR) and one-se (same rule as NESTOR's engine.select_one_se:
    SE = sd/sqrt(J) of the best pipeline's inner-fold scores; within the band, the
    simplest = model complexity class (SURV_COMPLEXITY), then number of features, then
    inner score). Pre-specified primary criterion (--primary-criterion).
  - Risk direction is a property of the model, never estimated from data: risk =
    predict(X), times -1 when scikit-survival flags that predict() is on the time
    scale (FastSurvivalSVM with rank_ratio < 1). The former SURV module flipped any c-index < 0.5 to
    1 - c on the test set instead.
  - Ensembles: each member's score is standardized with the mean/SD of its own
    out-of-fold (OOF) training scores, then averaged with equal weights.
  - OOF training scores (K-fold on training only, each member refit per fold) are
    used for everything that needs a training-set risk score: archetype quartiles,
    the clinical + radiomics model, internal c-index. In-sample training scores of
    flexible models (RSF) are overfitted and are not used.
  - Archetypes (procedure of the former SURV module; with one archetype per group the
    archetype is the group centroid, computed directly): archetypes of the top and bottom OOF
    risk quartiles, projection axis, threshold chosen by a sweep on the TRAINING set
    only (smallest log-rank p, or largest lower 95% CI bound of the HR); the test patients are projected once. The KM curve, log-rank
    test and HR are computed on the test set only for the pre-specified criteria.
  - Clinical baseline: a Cox model with clinical covariates only (--clinical), fitted
    on training, plus a clinical + radiomic-score model. Paired patient bootstrap of
    the c-index differences on the same test patients.
  - Every candidate is attempted; failures are recorded (failures.tsv), never abort.

Outputs (in --output)
---------------------
  environment.txt
  tables/   dropped_patients.tsv, removed.constant.txt, removed.spearman.txt,
            candidate_pool.tsv (every pipeline, inner scores only), search_space_effective.tsv,
            failures.tsv, selection.<crit>.tsv, one_se_band.tsv, validation_metrics.tsv,
            validation_comparisons.tsv, risk_scores.<crit>.tsv, train_oof_risk.<crit>.tsv,
            risk_groups.tsv, clinical_model.tsv, archetypes/archetype_threshold.<crit>.tsv,
            selected/<pipeline>/{tuning,model_weights}.tsv,
            full_pool_validation_risk.tsv + full_pool_validation_ptid.tsv (test risk of every
            pipeline - DESCRIPTIVE ONLY, never used for selection)
  plots/    pool/        inner c-index by component; test vs inner c-index (descriptive only)
            validation/  forest plots of Harrell/Uno c-index and of the hazard ratios, td-AUC
            archetypes/  KM curves, archetype-space scatter, training threshold sweep
            selected/<pipeline>/  tuning, feature selection, final-model weights
  Feature files with a column that looks like a row index ("X", "Unnamed: ...", or an
  integer column strictly increasing in ptid order) stop the run.
"""

import sys
import os
import json
import time
import shutil
import hashlib
import tempfile
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.exceptions import FitFailedWarning
from joblib import Memory

from ..utils import log, warn, error
from . import engine


EVENT_FIELD = 'Status'
TIME_FIELD = 'Survival_time'

SURV_MODELS = ['CoxPH', 'RSF', 'GBS', 'CWGB', 'SSVM']
SURV_FS = ['none', 'vif', 'univariate', 'lasso', 'elasticnet']
# 'prespecified': PILOT_SURV only (a single pre-specified pipeline, evaluated as such; not
# offered by NESTOR_SURV).
SELECTION_CRITERIA = ['best', 'top1', 'top5', 'top10', 'one-se', 'prespecified']
CRITERION_FRACTION = {'best': 0.0, 'top1': 0.01, 'top5': 0.05, 'top10': 0.10, 'prespecified': 0.0}

# Complexity classes for the one-SE rule, declared (not fit), with the same numbering
# as NESTOR's CLASSIFIER_COMPLEXITY: 1 = linear models (Cox, linear survival SVM),
# 2 = boosting of linear base learners (componentwise gradient boosting: still a
# linear predictor, but fitted with learning rate / number of iterations / subsampling),
# 4 = ensembles of trees (random survival forest, gradient boosting of trees).
SURV_COMPLEXITY = {'CoxPH': 1, 'SSVM': 1, 'CWGB': 2, 'RSF': 4, 'GBS': 4}
_UNKNOWN_COMPLEXITY = 5

# parameters.SURV.json keys -> model name used here
JSON_KEYS = {'parameters_CoxPH': 'CoxPH', 'parameters_RF': 'RSF', 'parameters_GB': 'GBS',
			 'parameters_CWGB': 'CWGB', 'parameters_SSVM': 'SSVM'}


@dataclass
class Config:

	INPUT: str = ''
	metadata: str = ''
	validation: str = ''
	metadata_validation: str = ''
	additional: str = ''
	additional_validation: str = ''
	clinical: str = ''
	clinical_validation: str = ''
	clinical_columns: list = None
	clinical_ridge: float = 1e-4
	time_col: str = 'OS.time'
	event_col: str = 'OS.status'
	OUT: str = ''
	json: str = ''

	transformations: list = None
	fs_algorithms: list = None
	models: list = None
	fs_n_features_grid: list = None
	fs_alpha_grid: list = None
	vif_threshold: float = 5.0

	inner_n_splits: int = 3
	inner_n_repeats: int = 3
	search: str = 'RandomizedSearchCV'
	n_iter: int = 5

	selection_criteria: list = None
	primary_criterion: str = 'top1'
	one_se_simplicity: str = 'complexity'
	time_points: list = None
	tau: float = None
	n_bootstrap: int = 2000
	archetypes: bool = False
	archetype_grid: list = None        # [min, max, n] thresholds of the training sweep
	archetype_criterion: str = 'logrank'   # 'logrank' (smallest p) or 'hr-ci-low' (largest lower CI bound of the HR)

	robust_parameter: list = None
	n_quantiles: int = 100
	seed: int = None
	threads: int = 1
	verbose: bool = False


# ---------------------------------------------------------------------------
# 1. Survival target, CV splitter, risk direction
# ---------------------------------------------------------------------------

def make_surv_y(status, time_):

	'''Structured array (event, time) as scikit-survival expects.'''

	y = np.empty(len(status), dtype=[(EVENT_FIELD, '?'), (TIME_FIELD, '<f8')])
	y[EVENT_FIELD] = np.asarray(status).astype(bool)
	y[TIME_FIELD] = np.asarray(time_, dtype=float)

	return y


class EventStratifiedCV:

	'''
	Repeated K-fold stratified on the event indicator only. Passing the structured
	(event, time) array to RepeatedStratifiedKFold - what the former SURV module did - stratifies on the
	(event, time) pairs, almost all unique, i.e. gives unstratified folds with a warning.
	'''

	def __init__(self, n_splits=3, n_repeats=1, random_state=None):

		self.n_splits = n_splits
		self.n_repeats = n_repeats
		self.random_state = random_state

	def split(self, X, y=None, groups=None):

		status = np.asarray(y[EVENT_FIELD]).astype(int)
		cv = RepeatedStratifiedKFold(n_splits=self.n_splits, n_repeats=self.n_repeats, random_state=self.random_state)

		yield from cv.split(np.zeros((len(status), 1)), status)

	def get_n_splits(self, X=None, y=None, groups=None):

		return self.n_splits * self.n_repeats


def risk_direction(estimator):

	'''
	+1 if predict() returns a risk score (higher = shorter survival), -1 if it returns
	a time-scale prediction. Read from scikit-survival's own flag, the one its score()
	uses - a property of the model, not estimated from any data.
	'''

	final = estimator.steps[-1][1] if isinstance(estimator, Pipeline) else estimator

	return 1.0 if getattr(final, '_predict_risk_score', True) else -1.0


def predict_risk(estimator, X):

	return risk_direction(estimator) * np.asarray(estimator.predict(X), dtype=float)


# ---------------------------------------------------------------------------
# 2. Selectors (fit on the data they are given: refit on every inner fold)
# ---------------------------------------------------------------------------

_SCORE_CACHE = {}
_SCORE_CACHE_MAX = 512


def _data_key(tag, X, y, *extra):

	h = hashlib.sha1()
	h.update(tag.encode())
	h.update(np.ascontiguousarray(X, dtype=float).tobytes())
	h.update(np.ascontiguousarray(y[EVENT_FIELD]).tobytes())
	h.update(np.ascontiguousarray(y[TIME_FIELD]).tobytes())

	for e in extra:
		h.update(repr(e).encode())

	return h.hexdigest()


def _cache_get(key):

	return _SCORE_CACHE.get(key)


def _cache_put(key, value):

	if len(_SCORE_CACHE) >= _SCORE_CACHE_MAX:
		_SCORE_CACHE.pop(next(iter(_SCORE_CACHE)))

	_SCORE_CACHE[key] = value


class _SupportSelector(BaseEstimator, TransformerMixin):

	def transform(self, X):

		X = np.asarray(X, dtype=float)

		return X[:, self.support_]

	def get_support(self):

		return self.support_


class VIFSelector(_SupportSelector):

	'''
	Iteratively removes the feature with the highest variance inflation factor until
	all VIFs are <= threshold (the former SURV module's remove_multicollinearity, threshold 5). VIF with
	an intercept equals the diagonal of the inverse correlation matrix, which is what
	is computed here (much faster than one regression per feature). Unsupervised.
	'''

	def __init__(self, threshold=5.0):

		self.threshold = threshold

	def fit(self, X, y=None):

		X = np.asarray(X, dtype=float)
		keep = list(np.where(np.std(X, axis=0) > 1e-12)[0])

		while len(keep) > 1:

			corr = np.corrcoef(X[:, keep], rowvar=False)
			vif = np.diag(np.linalg.pinv(corr))
			j = int(np.argmax(vif))

			if vif[j] > self.threshold:
				keep.pop(j)
			else:
				break

		if not keep:
			raise ValueError('VIF selector: no feature left')

		self.support_ = np.zeros(X.shape[1], dtype=bool)
		self.support_[keep] = True

		return self


class UnivariateCoxSelector(_SupportSelector):

	'''
	Keeps the k features with the highest univariate Cox c-index on the data it is
	fitted on (the former SURV module's fit_and_score_features + SelectKBest). The per-feature scores
	do not depend on k, so they are cached per fitted data set (k is tuned).
	'''

	def __init__(self, k=10):

		self.k = k

	def fit(self, X, y):

		from sksurv.linear_model import CoxPHSurvivalAnalysis

		X = np.asarray(X, dtype=float)
		key = _data_key('univariate', X, y)
		scores = _cache_get(key)

		if scores is None:

			scores = np.full(X.shape[1], 0.5)
			m = CoxPHSurvivalAnalysis()

			with warnings.catch_warnings():

				warnings.simplefilter('ignore')

				for j in range(X.shape[1]):

					try:
						Xj = X[:, j:j + 1]
						m.fit(Xj, y)
						scores[j] = m.score(Xj, y)
					except Exception:
						scores[j] = 0.5

			_cache_put(key, scores)

		self.scores_ = scores
		k = int(min(self.k, X.shape[1]))
		order = np.argsort(-scores, kind='mergesort')
		self.support_ = np.zeros(X.shape[1], dtype=bool)
		self.support_[order[:k]] = True

		return self


class CoxnetSelector(_SupportSelector):

	'''
	Features with a non-zero coefficient in a penalized Cox model (l1_ratio=1: Lasso,
	0.5: ElasticNet) at alpha = alpha_frac x alpha_max, where the alpha path is computed
	on the data the selector is fitted on (the former SURV module computed it once on the whole training
	set). Features are standardized internally for the penalty; the output columns are
	the input columns. Selecting nothing raises, so that configuration is dropped from
	the search (error_score=nan), as in NESTOR.
	'''

	def __init__(self, l1_ratio=1.0, alpha_frac=0.1, alpha_min_ratio=0.01, n_alphas=100):

		self.l1_ratio = l1_ratio
		self.alpha_frac = alpha_frac
		self.alpha_min_ratio = alpha_min_ratio
		self.n_alphas = n_alphas

	def fit(self, X, y):

		from sksurv.linear_model import CoxnetSurvivalAnalysis

		X = np.asarray(X, dtype=float)
		key = _data_key('coxnet', X, y, self.l1_ratio, self.alpha_min_ratio, self.n_alphas)
		path = _cache_get(key)

		if path is None:

			Xs = StandardScaler().fit_transform(X)
			cox = CoxnetSurvivalAnalysis(l1_ratio=self.l1_ratio, alpha_min_ratio=self.alpha_min_ratio,
										 n_alphas=self.n_alphas)

			with warnings.catch_warnings():
				warnings.simplefilter('ignore')
				cox.fit(Xs, y)

			path = (np.asarray(cox.alphas_), np.asarray(cox.coef_))
			_cache_put(key, path)

		alphas, coefs = path
		self.path_alphas_, self.path_coefs_ = alphas, coefs
		target = self.alpha_frac * alphas[0]
		idx = int(np.argmin(np.abs(alphas - target)))
		self.alpha_ = float(alphas[idx])
		self.support_ = coefs[:, idx] != 0

		if not self.support_.any():
			raise ValueError(f'Coxnet selector (l1_ratio={self.l1_ratio}): no feature selected at alpha_frac={self.alpha_frac}')

		return self


def make_selector(kind, vif_threshold=5.0):

	if kind == 'none':
		return None
	if kind == 'vif':
		return VIFSelector(threshold=vif_threshold)
	if kind == 'univariate':
		return UnivariateCoxSelector()
	if kind == 'lasso':
		return CoxnetSelector(l1_ratio=1.0)
	if kind == 'elasticnet':
		return CoxnetSelector(l1_ratio=0.5)

	raise ValueError(f'Unknown feature selection "{kind}"')


def fs_param_grid(kind, n_features_grid, alpha_grid):

	if kind == 'univariate':
		return {'select__k': list(n_features_grid)}
	if kind in ('lasso', 'elasticnet'):
		return {'select__alpha_frac': list(alpha_grid)}

	return {}


def make_model(name, seed=None):

	from sksurv.linear_model import CoxPHSurvivalAnalysis
	from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis, \
		ComponentwiseGradientBoostingSurvivalAnalysis
	from sksurv.svm import FastSurvivalSVM

	if name == 'CoxPH':
		return CoxPHSurvivalAnalysis()
	if name == 'RSF':
		# n_jobs=1: the search is already parallel over configurations x folds.
		return RandomSurvivalForest(n_jobs=1, random_state=seed)
	if name == 'GBS':
		return GradientBoostingSurvivalAnalysis(random_state=seed)
	if name == 'CWGB':
		return ComponentwiseGradientBoostingSurvivalAnalysis(random_state=seed)
	if name == 'SSVM':
		return FastSurvivalSVM(random_state=seed)

	raise ValueError(f'Unknown survival model "{name}"')


def build_pipeline(transformation, fs, model, seed=None, robust_range=(25.0, 75.0), n_quantiles=100,
				   vif_threshold=5.0, memory=None):

	steps = []
	t = engine.make_transformer(transformation, seed=seed, robust_range=robust_range, n_quantiles=n_quantiles)

	if t is not None:
		steps.append(('transform', t))

	s = make_selector(fs, vif_threshold=vif_threshold)

	if s is not None:
		steps.append(('select', s))

	steps.append(('model', make_model(model, seed=seed)))

	return Pipeline(steps, memory=memory)


def n_selected_features(pipe, n_input):

	if 'select' in pipe.named_steps:
		return int(np.sum(pipe.named_steps['select'].support_))

	return int(n_input)


def selected_feature_names(pipe, feature_names):

	if 'select' in pipe.named_steps:
		return list(np.asarray(feature_names)[pipe.named_steps['select'].support_])

	return list(feature_names)


def model_converged(pipe, refit_warnings):

	'''
	'True'/'False' for iterative models, '' otherwise. FastSurvivalSVM: the optimizer's
	own success flag. CoxPH: no convergence warning raised by the final refit.
	'''

	final = pipe.steps[-1][1]
	name = type(final).__name__

	if name == 'FastSurvivalSVM':
		res = getattr(final, 'optimizer_result_', None)
		return str(bool(getattr(res, 'success', False))) if res is not None else ''

	if name == 'CoxPHSurvivalAnalysis':
		return str(not any('converge' in m.lower() for m in refit_warnings))

	return ''


# ---------------------------------------------------------------------------
# 3. Inner search for one pipeline
# ---------------------------------------------------------------------------

def _short(text, n=300):

	text = ' '.join(str(text).split())

	return text if len(text) <= n else text[:n] + '...'


def _classify(e):

	msg = str(e).lower()

	if 'no feature selected' in msg or 'no feature left' in msg:
		return 'fs_selected_nothing'
	if 'converge' in msg or 'singular' in msg or 'overflow' in msg or 'nan' in msg:
		return 'numerical'
	if 'no hyperparameter configuration' in msg:
		return 'all_configurations_failed'

	return 'other'


def run_inner_search(transformation, fs, model, X, y, params, cfg, cv, cache_dir):

	label = f'{transformation}__{fs}__{model}'
	memory = Memory(location=cache_dir, verbose=0) if cache_dir else None
	pipe = build_pipeline(transformation, fs, model, seed=cfg.seed, robust_range=cfg.robust_range,
						  n_quantiles=cfg.n_quantiles, vif_threshold=cfg.vif_threshold, memory=memory)

	grid = {f'model__{k}': v for k, v in params.get(model, {}).items()}
	grid.update(fs_param_grid(fs, cfg.fs_n_features_grid, cfg.fs_alpha_grid))

	n_combos = int(np.prod([len(v) for v in grid.values()])) if grid else 1

	if not grid:
		# Nothing to tune (e.g. CoxPH without selection or with VIF): a single
		# configuration, scored on the same inner folds.
		srch = GridSearchCV(pipe, {'model': [pipe.steps[-1][1]]}, cv=cv, n_jobs=cfg.threads, error_score=np.nan)
	elif cfg.search == 'RandomizedSearchCV' and n_combos > cfg.n_iter:
		srch = RandomizedSearchCV(pipe, grid, n_iter=cfg.n_iter, cv=cv, n_jobs=cfg.threads,
								  random_state=cfg.seed, error_score=np.nan)
	else:
		srch = GridSearchCV(pipe, grid, cv=cv, n_jobs=cfg.threads, error_score=np.nan)

	t0 = time.time()

	with warnings.catch_warnings(record=True) as caught:

		warnings.simplefilter('always')
		srch.fit(X, y)

	fit_failures = [str(w.message) for w in caught if issubclass(w.category, FitFailedWarning)]
	refit_warnings = [str(w.message) for w in caught if not issubclass(w.category, FitFailedWarning)]
	mean_scores = np.asarray(srch.cv_results_['mean_test_score'], dtype=float)

	if not np.isfinite(srch.best_score_):
		raise RuntimeError('no hyperparameter configuration produced a score on every inner fold: '
						   + _short(' '.join(fit_failures)))

	ix = srch.best_index_
	per_fold = np.array([srch.cv_results_[f'split{i}_test_score'][ix] for i in range(cv.get_n_splits())], dtype=float)
	best = srch.best_estimator_
	best.set_params(memory=None)

	best_params = {k: v for k, v in srch.best_params_.items() if k != 'model'}
	cvr = pd.DataFrame(srch.cv_results_)
	cv_results = cvr[[c for c in cvr.columns if c.startswith('param_') and c != 'param_model']
					 + ['mean_test_score', 'std_test_score']].copy()

	return {
		'label': label,
		'transformation': transformation,
		'FS': fs,
		'ML': model,
		'inner_score': float(srch.best_score_),
		'inner_scores_per_fold': per_fold,
		'n_failed_param_combos': int(np.sum(~np.isfinite(mean_scores))),
		'n_param_combos_tried': int(len(mean_scores)),
		'best_params': json.dumps({k: (v.item() if hasattr(v, 'item') else v) for k, v in best_params.items()}, default=str),
		'fitted_pipeline': best,
		'n_features': n_selected_features(best, X.shape[1]),
		'converged': model_converged(best, refit_warnings),
		'fit_seconds': round(time.time() - t0, 1),
		'cv_results': cv_results,
	}


def select_one_se_surv(pool, band_out=None, simplicity='complexity'):

	'''
	One-standard-error rule, identical to NESTOR's engine.select_one_se (current rule):
	SE = sd/sqrt(J) of the best pipeline's J inner-fold scores; band = pipelines with
	inner score >= best - SE; selected = the simplest in the band: complexity class
	(SURV_COMPLEXITY), then number of features entering the model, then the higher inner
	score, then the label. engine.select_one_se is not called directly only because its
	complexity table lists classifiers, not survival models. simplicity='features' drops the
	complexity class from the ordering, as --one-se-simplicity in NESTOR/PILOT.
	Returns [(label, score)].
	'''

	ranked = sorted(pool, key=lambda r: r['inner_score'], reverse=True)
	best = ranked[0]
	s = np.asarray(best['inner_scores_per_fold'], dtype=float)
	J = len(s)
	se = float(s.std(ddof=1) / np.sqrt(J)) if J > 1 else 0.0
	threshold = best['inner_score'] - se
	band = [r for r in ranked if r['inner_score'] >= threshold]
	cls = (lambda r: SURV_COMPLEXITY.get(r['ML'], _UNKNOWN_COMPLEXITY)) if simplicity == 'complexity' else (lambda r: 0)
	key = lambda r: (cls(r), r['n_features'], -r['inner_score'], r['label'])
	ordered = sorted(band, key=key)
	chosen = ordered[0]

	if band_out is not None:
		for r in ordered:
			band_out.append({'label': r['label'], 'transformation': r['transformation'], 'FS': r['FS'], 'ML': r['ML'],
							 'inner_score': r['inner_score'], 'band_rank_by_score': ranked.index(r) + 1,
							 'complexity_class': SURV_COMPLEXITY.get(r['ML'], _UNKNOWN_COMPLEXITY),
							 'n_features': r['n_features'], 'selected': r is chosen,
							 'best_inner_score': best['inner_score'], 'se': se, 'band_threshold': threshold})

	log(f'one-se ({simplicity}): best inner c-index {best["inner_score"]:.4f} ({best["label"]}), SE {se:.4f} (sd/sqrt(J), J={J} inner '
		f'folds), band >= {threshold:.4f}: {len(band)} pipeline(s); selected {chosen["label"]} (score '
		f'{chosen["inner_score"]:.4f}, complexity class {SURV_COMPLEXITY.get(chosen["ML"], _UNKNOWN_COMPLEXITY)}, '
		f'{chosen["n_features"]} feature(s))')

	return [(chosen['label'], chosen['inner_score'])]


# ---------------------------------------------------------------------------
# 4. Metrics and bootstrap
# ---------------------------------------------------------------------------

def harrell(y, risk):

	from sksurv.metrics import concordance_index_censored

	return float(concordance_index_censored(y[EVENT_FIELD], y[TIME_FIELD], risk)[0])


def uno(y_train, y, risk, tau):

	from sksurv.metrics import concordance_index_ipcw

	return float(concordance_index_ipcw(y_train, y, risk, tau=tau)[0])


def td_auc(y_train, y, risk, times):

	from sksurv.metrics import cumulative_dynamic_auc

	auc, _ = cumulative_dynamic_auc(y_train, y, risk, times)

	return np.asarray(auc, dtype=float)


_METRIC_WARNED = set()


def _metric_failed(name, e, quiet):

	# Logged once per metric (and never inside the bootstrap, where an occasional
	# resample without events past a time point is expected and counted instead).
	if not quiet and name not in _METRIC_WARNED:
		_METRIC_WARNED.add(name)
		warn(f'{name} could not be computed on the test set: {type(e).__name__}: {_short(e, 200)}')


def all_metrics(y_train, y, risk, times, tau, quiet=False):

	out = {}

	for name, f in (('c_harrell', lambda: harrell(y, risk)), ('c_uno', lambda: uno(y_train, y, risk, tau))):

		try:
			out[name] = f()
		except Exception as e:
			_metric_failed(name, e, quiet)
			out[name] = np.nan

	try:
		aucs = td_auc(y_train, y, risk, times)
	except Exception as e:
		_metric_failed('time-dependent AUC', e, quiet)
		aucs = np.full(len(times), np.nan)

	for t, a in zip(times, aucs):
		out[f'auc_t{t:g}'] = float(a)

	return out


def bootstrap_metrics(y_train, y_test, scores, times, tau, n_bootstrap, seed):

	'''
	Patient bootstrap of the test set. scores: {name: (risk array, patient mask)}; a
	mask restricts a model to the patients it can be scored on (clinical models need
	complete covariates). The SAME resampled patients are used for every model, so
	differences are paired. Returns {name: DataFrame n_bootstrap x metrics}.
	'''

	rng = np.random.default_rng(seed)
	n = len(y_test)
	draws = {name: [] for name in scores}

	for _ in range(n_bootstrap):

		idx = rng.integers(0, n, n)

		for name, (risk, mask) in scores.items():

			sel = idx[mask[idx]]

			if sel.size < 2 or not y_test[EVENT_FIELD][sel].any():
				draws[name].append({})
				continue

			draws[name].append(all_metrics(y_train, y_test[sel], risk[sel], times, tau, quiet=True))

	return {name: pd.DataFrame(rows) for name, rows in draws.items()}


def ci(values):

	v = np.asarray(values, dtype=float)
	v = v[np.isfinite(v)]

	if v.size == 0:
		return np.nan, np.nan, 0

	return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), int(v.size)


# ---------------------------------------------------------------------------
# 5. Archetypes (the former SURV module's procedure, on OOF training risk)
# ---------------------------------------------------------------------------

def get_extreme_archetypes(F_train, oof_risk, seed=None):

	'''
	Archetype of the bottom and of the top OOF-risk quartile of the training set.

	The former SURV module fitted archetypes.AA(n_archetypes=1) to each quartile. With ONE archetype,
	archetypal analysis minimizes the squared distance of all points to a single point
	of their convex hull, whose solution is the mean of the points: the archetype is the
	centroid of the quartile (verified against archetypes.AA: max difference ~1e-14).
	It is therefore computed directly, without the archetypes package - whose recent
	versions pin scipy<1.12 on Python 3.10 and downgrade numpy/scipy when installed.
	`seed` is kept for signature compatibility (the mean is deterministic).
	'''

	q_low, q_high = np.percentile(oof_risk, [25, 75])
	a_low = np.asarray(F_train[oof_risk <= q_low], dtype=float).mean(axis=0)
	a_high = np.asarray(F_train[oof_risk >= q_high], dtype=float).mean(axis=0)

	return a_low, a_high


def high_risk_weight(F, a_low, a_high):

	v = a_low - a_high
	den = float(np.sum(v ** 2))

	if den <= 0:
		raise ValueError('the two archetypes coincide')

	w_low = np.clip(np.dot(F - a_high, v) / den, 0, 1)

	return 1.0 - w_low


ARCHETYPE_GRID = (0.3, 0.7, 15)   # default sweep, as in the former SURV module: 15 thresholds in [0.3, 0.7]
ARCHETYPE_CRITERIA = ('logrank', 'hr-ci-low')   # how the threshold is chosen on the training sweep
ARCHETYPE_CRITERION_COLUMN = {'logrank': 'logrank_p', 'hr-ci-low': 'hr_ci_low'}


def archetype_grid(grid=None):

	'''(min, max, n) of the threshold sweep; validated, default ARCHETYPE_GRID.'''

	if not grid:
		return ARCHETYPE_GRID
	lo, hi, n = float(grid[0]), float(grid[1]), int(round(float(grid[2])))
	if not (0.0 < lo < hi < 1.0) or n < 2:
		raise ValueError(f'--archetype-grid needs 0 < MIN < MAX < 1 and N >= 2, got {grid}')
	return lo, hi, n


def find_threshold(w_train, y_train, min_group=10, grid=None, criterion='logrank'):

	'''Threshold sweep on the TRAINING set: n thresholds evenly spaced in [min, max] (default
	15 in [0.3, 0.7], as in the former SURV module), more than min_group patients per group. For every threshold:
	log-rank p and HR (high vs low, univariate Cox) with 95% CI. The threshold is the one with
	the smallest log-rank p (criterion 'logrank', as in the former SURV module) or with the largest lower bound
	of the 95% CI of the HR (criterion 'hr-ci-low': a large HR that is also precise). Returns
	(threshold, sweep table).'''

	from lifelines.statistics import logrank_test

	if criterion not in ARCHETYPE_CRITERIA:
		raise ValueError(f'--archetype-criterion must be one of {", ".join(ARCHETYPE_CRITERIA)}, got {criterion}')

	lo, hi, n = archetype_grid(grid)
	rows = []

	for t in np.linspace(lo, hi, n):

		m = w_train >= t
		row = {'threshold': float(t), 'n_high': int(m.sum()), 'n_low': int((~m).sum()), 'logrank_p': np.nan,
			   'hr': np.nan, 'hr_ci_low': np.nan, 'hr_ci_high': np.nan}

		if m.sum() > min_group and (~m).sum() > min_group:

			r = logrank_test(y_train[TIME_FIELD][m], y_train[TIME_FIELD][~m],
							 y_train[EVENT_FIELD][m], y_train[EVENT_FIELD][~m])
			row['logrank_p'] = float(r.p_value)

			try:
				row['hr'], row['hr_ci_low'], row['hr_ci_high'], _ = cox_hr(m.astype(float), y_train, 'high_vs_low')
			except Exception:
				pass

		rows.append(row)

	sweep = pd.DataFrame(rows)
	col = ARCHETYPE_CRITERION_COLUMN[criterion]
	valid = sweep.dropna(subset=[col])

	if valid.empty:
		best_t = 0.5
	elif criterion == 'logrank':
		best_t = float(valid.loc[valid[col].idxmin(), 'threshold'])
	else:
		best_t = float(valid.loc[valid[col].idxmax(), 'threshold'])

	return best_t, sweep


def plot_km(groups, y, title, path):

	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt
	from lifelines import KaplanMeierFitter
	from lifelines.plotting import add_at_risk_counts
	from lifelines.statistics import logrank_test, multivariate_logrank_test

	groups = pd.Series(groups)
	levels = list(groups.cat.categories) if isinstance(groups.dtype, pd.CategoricalDtype) else sorted(groups.dropna().unique())
	levels = [g for g in levels if (groups == g).any()]

	if len(levels) < 2:
		return np.nan

	fig, ax = plt.subplots(figsize=(10, 10))
	kmfs = []

	for g in levels:

		m = (groups == g).values
		kmf = KaplanMeierFitter().fit(y[TIME_FIELD][m], event_observed=y[EVENT_FIELD][m], label=str(g))
		kmf.plot_survival_function(ax=ax, show_censors=True, linewidth=2.5, alpha=0.8)
		kmfs.append(kmf)

	add_at_risk_counts(*kmfs, ax=ax)

	if len(levels) == 2:
		m1 = (groups == levels[0]).values
		m2 = (groups == levels[1]).values
		p = logrank_test(y[TIME_FIELD][m1], y[TIME_FIELD][m2], y[EVENT_FIELD][m1], y[EVENT_FIELD][m2]).p_value
	else:
		p = multivariate_logrank_test(y[TIME_FIELD], groups.values, y[EVENT_FIELD]).p_value

	ax.set_title(title)
	ax.set_xlabel('Time')
	ax.set_ylabel('Survival probability')
	ax.annotate(f'Log-rank p = {p:.2g}', xy=(0.05, 0.1), xycoords='axes fraction')
	plt.tight_layout()
	plt.savefig(path, bbox_inches='tight')
	plt.close(fig)

	return float(p)


def cox_hr(x, y, name):

	'''HR with 95% CI from a univariate Cox model (lifelines), x a 1-D covariate.'''

	from lifelines import CoxPHFitter

	df = pd.DataFrame({name: np.asarray(x, dtype=float), 'T': y[TIME_FIELD], 'E': y[EVENT_FIELD].astype(int)})
	cph = CoxPHFitter().fit(df, duration_col='T', event_col='E')
	s = cph.summary.loc[name]

	return float(s['exp(coef)']), float(s['exp(coef) lower 95%']), float(s['exp(coef) upper 95%']), float(s['p'])



# ---------------------------------------------------------------------------
# 5b. Figures (training-side figures describe the search; test-set figures are
#     computed once, after selection; nothing here feeds back into any choice)
# ---------------------------------------------------------------------------

def _plt():

	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt

	return plt


def plot_pool_components(pool_df, path):

	'''Inner c-index of every completed pipeline, by transformation / feature selection / model.'''

	plt = _plt()
	fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
	rng = np.random.default_rng(0)

	for ax, axis in zip(axes, ('transformation', 'FS', 'ML')):

		order = pool_df.groupby(axis)['inner_score'].median().sort_values(ascending=False).index.tolist()
		data = [pool_df.loc[pool_df[axis] == v, 'inner_score'].values for v in order]
		ax.boxplot(data, showfliers=False)
		ax.set_xticks(range(1, len(order) + 1))
		ax.set_xticklabels(order, rotation=45, ha='right')

		for i, d in enumerate(data):
			ax.scatter(rng.normal(i + 1, 0.06, len(d)), d, s=10, alpha=0.6)

		ax.set_title(axis)

	axes[0].set_ylabel('inner c-index (Harrell, mean over inner folds)')
	fig.suptitle('Pipeline pool, training set (inner cross-validation)')
	fig.tight_layout()
	fig.savefig(path)
	plt.close(fig)


def plot_forest(labels, est, lo, hi, xlabel, ref, path, title, log=False):

	'''Generic forest plot: one row per estimate, 95% CI, reference line, values printed on the right.'''

	plt = _plt()
	est, lo, hi = (np.asarray(v, dtype=float) for v in (est, lo, hi))
	n = len(labels)
	fig, ax = plt.subplots(figsize=(9, 0.55 * n + 1.6))
	yy = np.arange(n)[::-1]
	ax.errorbar(est, yy, xerr=[est - lo, hi - est], fmt='o', color='black', ecolor='black', capsize=3)
	ax.axvline(ref, ls='--', color='grey', lw=1)
	ax.set_yticks(yy)
	ax.set_yticklabels(labels)

	if log:
		from matplotlib.ticker import ScalarFormatter, NullFormatter
		ax.set_xscale('log')
		ax.xaxis.set_major_formatter(ScalarFormatter())
		ax.xaxis.set_minor_formatter(NullFormatter())
		lo_lim, hi_lim = min(np.nanmin(lo), ref) * 0.9, np.nanmax(hi) * 1.1
		ticks = [t for t in (0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20) if lo_lim <= t <= hi_lim]
		ax.set_xticks(ticks)
		ax.set_xlim(lo_lim, hi_lim)

	for yi, e, l, h in zip(yy, est, lo, hi):
		ax.text(1.02, yi, f'{e:.3f} [{l:.3f}, {h:.3f}]', transform=ax.get_yaxis_transform(), va='center', fontsize=9)

	ax.set_xlabel(xlabel)
	ax.set_title(title)
	fig.tight_layout()
	fig.savefig(path, bbox_inches='tight')
	plt.close(fig)


def plot_td_auc(rows, times, path):

	'''Time-dependent AUC with bootstrap 95% CI at each time point, one line per model.'''

	plt = _plt()
	fig, ax = plt.subplots(figsize=(8, 6))
	offsets = np.linspace(-0.08, 0.08, max(len(rows), 1))

	for off, r in zip(offsets, rows):

		e = np.array([r[f'auc_t{t:g}'] for t in times], dtype=float)
		lo = np.array([r[f'auc_t{t:g}_ci_low'] for t in times], dtype=float)
		hi = np.array([r[f'auc_t{t:g}_ci_high'] for t in times], dtype=float)
		ax.errorbar(np.asarray(times) + off, e, yerr=[e - lo, hi - e], marker='o', capsize=3, label=r['model'])

	ax.axhline(0.5, ls='--', color='grey', lw=1)
	ax.set_xticks(times)
	ax.set_xlabel('time')
	ax.set_ylabel('time-dependent AUC (test set)')
	ax.legend(fontsize=8)
	fig.tight_layout()
	fig.savefig(path)
	plt.close(fig)


def plot_pool_test(fp_df, selected_labels, path):

	'''DESCRIPTIVE ONLY: test c-index of every pipeline against its inner c-index (never used to choose).'''

	plt = _plt()
	d = fp_df.dropna(subset=['test_c_harrell'])
	fig, ax = plt.subplots(figsize=(7, 6))
	ax.scatter(d['inner_score'], d['test_c_harrell'], s=12, alpha=0.5, color='grey', label='all pipelines')

	# The criteria are nested (top1 within top5 within top10; best and one-se are single pipelines):
	# drawn from the largest set to the smallest, each above the previous one, so that the smaller
	# sets are not hidden under the larger ones. Single-pipeline criteria as stars, on top.
	order = sorted(selected_labels.items(), key=lambda kv: -len(set(kv[1])))

	for z, (crit, labs) in enumerate(order, start=3):
		s = d[d['label'].isin(labs)]
		single = len(set(labs)) == 1
		ax.scatter(s['inner_score'], s['test_c_harrell'], s=140 if single else max(18, 60 - 10 * (z - 3)),
				   marker='*' if single else 'o', edgecolor='black', linewidth=0.4, zorder=z,
				   label=f'{crit} ({len(s)} pipeline{"" if len(s) == 1 else "s"})')

	ax.axhline(0.5, ls='--', color='grey', lw=1)
	ax.set_xlabel('inner c-index (training, used for selection)')
	ax.set_ylabel('test c-index (descriptive only)')
	ax.set_title('Pipeline pool: test set, descriptive only')
	ax.legend(fontsize=8)
	fig.tight_layout()
	fig.savefig(path)
	plt.close(fig)


def plot_archetype_scatter(F_tr, F_te, a_low, a_high, labels, path, title):

	'''Test patients in the first two principal components of the archetype space (PCA fit on training).'''

	plt = _plt()
	mu, sd = F_tr.mean(axis=0), F_tr.std(axis=0)
	sd[sd == 0] = 1.0
	Z = (F_tr - mu) / sd
	_, _, vt = np.linalg.svd(Z, full_matrices=False)
	proj = lambda M: ((M - mu) / sd) @ vt[:2].T
	P_te, A = proj(F_te), proj(np.vstack([a_low, a_high]))
	fig, ax = plt.subplots(figsize=(7, 6))

	for lab, col in (('High Risk', 'tab:red'), ('Low Risk', 'tab:blue')):
		m = labels == lab
		ax.scatter(P_te[m, 0], P_te[m, 1], s=12, alpha=0.6, color=col, label=f'{lab} (n={int(m.sum())})')

	ax.scatter(A[0, 0], A[0, 1], marker='X', s=200, color='navy', label='archetype, low-risk quartile')
	ax.scatter(A[1, 0], A[1, 1], marker='X', s=200, color='darkred', label='archetype, high-risk quartile')
	ax.set_xlabel('PC1 (training)')
	ax.set_ylabel('PC2 (training)')
	ax.set_title(title)
	ax.legend(fontsize=8)
	fig.tight_layout()
	fig.savefig(path)
	plt.close(fig)


def plot_threshold_sweep(sweep, thr, path, title):

	plt = _plt()
	fig, ax = plt.subplots(figsize=(7, 5))
	d = sweep.dropna(subset=['logrank_p'])
	ax.plot(d['threshold'], -np.log10(d['logrank_p']), marker='o')
	ax.axvline(thr, ls='--', color='red', label=f'chosen threshold {thr:.3f}')
	ax.set_xlabel('threshold on the high-risk weight')
	ax.set_ylabel('-log10 log-rank p (TRAINING set)')
	ax.set_title(title)
	ax.legend()
	fig.tight_layout()
	fig.savefig(path)
	plt.close(fig)


def plot_tuning(cv_results, path, title):

	'''Inner c-index of every sampled hyperparameter configuration, one panel per hyperparameter.'''

	params = [c for c in cv_results.columns if c.startswith('param_')]

	if not params:
		return False

	plt = _plt()
	fig, axes = plt.subplots(1, len(params), figsize=(4.5 * len(params), 4.5), sharey=True, squeeze=False)
	scores = cv_results['mean_test_score'].astype(float)
	best = scores.idxmax() if scores.notna().any() else None

	for ax, p in zip(axes[0], params):

		vals = cv_results[p].astype(str)
		cats = sorted(vals.unique(), key=lambda v: (len(v), v))
		xpos = vals.map({c: i for i, c in enumerate(cats)})
		ax.errorbar(xpos, scores, yerr=cv_results['std_test_score'].astype(float), fmt='o', alpha=0.7, capsize=2)

		if best is not None:
			ax.scatter([xpos[best]], [scores[best]], s=120, facecolors='none', edgecolors='red', label='selected')

		ax.set_xticks(range(len(cats)))
		ax.set_xticklabels(cats, rotation=45, ha='right', fontsize=8)
		ax.set_title(p.replace('param_', ''), fontsize=9)

	axes[0][0].set_ylabel('inner c-index (mean +- sd over inner folds)')

	if best is not None:
		axes[0][0].legend(fontsize=8)

	fig.suptitle(title, fontsize=10)
	fig.tight_layout()
	fig.savefig(path)
	plt.close(fig)

	return True


def plot_feature_selection(select_step, names, path, title, top=20):

	'''Lasso/ElasticNet: coefficient path on the training set; univariate: per-feature univariate Cox c-index.'''

	plt = _plt()
	names = np.asarray(names)

	if isinstance(select_step, CoxnetSelector) and hasattr(select_step, 'path_coefs_'):

		alphas, coefs = select_step.path_alphas_, select_step.path_coefs_
		idx = int(np.argmin(np.abs(alphas - select_step.alpha_)))
		show = np.argsort(-np.abs(coefs[:, idx]))[:top]
		fig, ax = plt.subplots(figsize=(9, 6))

		for j in show:
			ax.semilogx(alphas, coefs[j], lw=1)
			ax.text(alphas[-1], coefs[j, -1], ' ' + str(names[j]), fontsize=6, va='center')

		ax.axvline(select_step.alpha_, ls='--', color='red',
				   label=f'chosen alpha ({int(select_step.support_.sum())} features)')
		ax.set_xlabel('alpha (penalty)')
		ax.set_ylabel('coefficient (standardized features)')
		ax.set_title(title + f' - {top} largest coefficients at the chosen alpha', fontsize=9)
		ax.legend()

	elif isinstance(select_step, UnivariateCoxSelector):

		order = np.argsort(-select_step.scores_)[:max(top, int(select_step.support_.sum()))]
		fig, ax = plt.subplots(figsize=(8, 0.25 * len(order) + 1.5))
		cols = ['tab:red' if select_step.support_[j] else 'tab:grey' for j in order]
		ax.barh(np.arange(len(order))[::-1], select_step.scores_[order], color=cols)
		ax.set_yticks(np.arange(len(order))[::-1])
		ax.set_yticklabels(names[order], fontsize=7)
		ax.axvline(0.5, ls='--', color='grey', lw=1)
		ax.set_xlabel('univariate Cox c-index (training set); red = selected')
		ax.set_title(title, fontsize=9)

	else:
		return False

	fig.tight_layout()
	fig.savefig(path, bbox_inches='tight')
	plt.close(fig)

	return True


def model_weights(pipe, names):

	'''
	Per-feature weights of the fitted final model, on the risk scale (positive = higher
	risk), or None. CoxPH: coefficient (log-HR per unit of the transformed feature);
	FastSurvivalSVM: -coef_ (its w points towards longer survival for both objectives);
	CWGB: coefficients (intercept dropped); GBS: impurity importances (no sign); RSF: none.
	'''

	m = pipe.steps[-1][1]
	kind = type(m).__name__

	if kind == 'CoxPHSurvivalAnalysis':
		return 'log-HR (risk scale)', np.ravel(m.coef_)
	if kind == 'FastSurvivalSVM':
		return 'weight (risk scale)', -np.ravel(m.coef_)
	if kind == 'ComponentwiseGradientBoostingSurvivalAnalysis':
		c = np.ravel(m.coef_)
		return 'coefficient (risk scale)', (c[1:] if len(c) == len(names) + 1 else c)
	if kind == 'GradientBoostingSurvivalAnalysis':
		return 'feature importance (no sign)', np.ravel(m.feature_importances_)

	return None


def plot_model_weights(label_w, names, path, title, top=30):

	plt = _plt()
	lab, w = label_w
	names = np.asarray(names)
	order = np.argsort(-np.abs(w))[:top]
	fig, ax = plt.subplots(figsize=(8, 0.25 * len(order) + 1.5))
	ax.barh(np.arange(len(order))[::-1], w[order], color=['tab:red' if v > 0 else 'tab:blue' for v in w[order]])
	ax.set_yticks(np.arange(len(order))[::-1])
	ax.set_yticklabels(names[order], fontsize=7)
	ax.axvline(0, color='black', lw=0.8)
	ax.set_xlabel(lab)
	ax.set_title(title, fontsize=9)
	fig.tight_layout()
	fig.savefig(path, bbox_inches='tight')
	plt.close(fig)


def make_figures(out, pool, selected, rows, group_rows, fp_rows, aa_store, X, times):

	'''All figures; each one is independent and a failure only produces a warning.'''

	def _try(name, f, *a, **k):
		try:
			f(*a, **k)
		except Exception as e:
			warn(f'figure {name} not produced: {type(e).__name__}: {_short(e, 150)}')

	pool_df = pd.DataFrame([{k: r[k] for k in ('label', 'transformation', 'FS', 'ML', 'inner_score')} for r in pool])
	_try('pool', plot_pool_components, pool_df, out('pool/inner_cindex_by_component.pdf'))
	_try('pool test', plot_pool_test, pd.DataFrame(fp_rows),
		 {c: [r['label'] for r in sm.members] for c, sm in selected.items()},
		 out('pool/test_vs_inner_cindex_descriptive.pdf'))

	vm = [r for r in rows if r['test_subset'] == 'all' or r['kind'] != 'radiomics']

	for metric, nice in (('c_harrell', "Harrell's c-index"), ('c_uno', "Uno's c-index")):
		_try(f'forest {metric}', plot_forest, [r['model'] for r in vm], [r[metric] for r in vm],
			 [r[f'{metric}_ci_low'] for r in vm], [r[f'{metric}_ci_high'] for r in vm],
			 f'{nice} (test set, bootstrap 95% CI)', 0.5, out(f'validation/forest_{metric}.pdf'),
			 f'{nice} on the test set')

	_try('td-AUC', plot_td_auc, vm, times, out('validation/td_auc.pdf'))

	hr_lab, hr_e, hr_lo, hr_hi = [], [], [], []

	for g in group_rows:

		if 'hr_per_sd' in g:
			hr_lab.append(f'{g["criterion"]}: risk score, per training SD')
			hr_e.append(g['hr_per_sd'])
			hr_lo.append(g['hr_per_sd_ci_low'])
			hr_hi.append(g['hr_per_sd_ci_high'])

		if 'hr_high_vs_low' in g:
			hr_lab.append(f'{g["criterion"]}: archetype High vs Low')
			hr_e.append(g['hr_high_vs_low'])
			hr_lo.append(g['hr_high_vs_low_ci_low'])
			hr_hi.append(g['hr_high_vs_low_ci_high'])

	if hr_lab:
		_try('forest HR', plot_forest, hr_lab, hr_e, hr_lo, hr_hi, 'hazard ratio (test set, 95% CI)', 1.0,
			 out('validation/forest_hr.pdf'), 'Hazard ratios on the test set', log=True)

	for crit, a in aa_store.items():
		_try(f'archetype scatter {crit}', plot_archetype_scatter, a['F_tr'], a['F_te'], a['a_low'], a['a_high'],
			 a['labels'], out(f'archetypes/scatter.{crit}.pdf'), f'Archetype space ({crit}), test patients')
		_try(f'threshold sweep {crit}', plot_threshold_sweep, a['sweep'], a['thr'],
			 out(f'archetypes/threshold_sweep.{crit}.pdf'), f'Archetype threshold ({crit}), training set')

	members = {r['label']: r for sm in selected.values() for r in sm.members}

	for label, r in members.items():

		pipe = r['fitted_pipeline']
		r['cv_results'].to_csv(out(f'selected/{label}/tuning.tsv'), sep='\t', index=False)
		_try(f'tuning {label}', plot_tuning, r['cv_results'], out(f'selected/{label}/tuning.pdf'),
			 f'{label}: inner CV of the sampled configurations')

		if 'select' in pipe.named_steps:
			_try(f'feature selection {label}', plot_feature_selection, pipe.named_steps['select'], list(X.columns),
				 out(f'selected/{label}/feature_selection.pdf'), f'{label}: feature selection (training set)')

		names = selected_feature_names(pipe, X.columns)
		lw = model_weights(pipe, names)

		if lw is not None and len(lw[1]) == len(names):
			pd.DataFrame({'feature': names, lw[0]: lw[1]}).sort_values(lw[0], key=np.abs, ascending=False) \
				.to_csv(out(f'selected/{label}/model_weights.tsv'), sep='\t', index=False)
			_try(f'model weights {label}', plot_model_weights, lw, names, out(f'selected/{label}/model_weights.pdf'),
				 f'{label}: final model (training set)')


# ---------------------------------------------------------------------------
# 6. Loading
# ---------------------------------------------------------------------------

def _read_tsv(path):

	try:
		return pd.read_csv(path, sep='\t', index_col='ptid')
	except ValueError:
		raise ValueError(f'{path}: a "ptid" column is required (patients are matched by ptid)')


def load_set(features_path, metadata_path, time_col, event_col, additional_path=None, set_name='training', dropped=None):

	'''
	Features and outcome matched BY PTID (the former SURV module built y from the metadata row order and
	X from the feature file, so a different order or a dropped row misaligned them).
	Every removed patient is recorded with the reason, as in NESTOR.
	'''

	X = _read_tsv(features_path)
	n_read = X.shape[0]
	X = X.drop(columns=[c for c in X.columns if 'extraction_ID' in c or 'diagnostics' in c])
	X = X.select_dtypes(include=['number'])
	lost = []

	def _drop(mask, reason):
		nonlocal X
		for p in X.index[mask]:
			lost.append({'set': set_name, 'ptid': p, 'reason': reason})
		X = X.loc[~mask]

	_drop(X.isna().any(axis=1).values, 'nan_in_features')

	if additional_path:

		add = _read_tsv(additional_path).select_dtypes(include=['number'])
		_drop(~X.index.isin(add.index), 'missing_in_additional')
		X = X.join(add, how='left', rsuffix='_additional')
		_drop(X.isna().any(axis=1).values, 'nan_in_additional')

	meta = _read_tsv(metadata_path)

	for c in (time_col, event_col):
		if c not in meta.columns:
			raise ValueError(f'{metadata_path}: column "{c}" not found')

	_drop(~X.index.isin(meta.index), 'missing_in_metadata')
	meta = meta.loc[X.index, [time_col, event_col]]
	_drop(meta.isna().any(axis=1).values, 'missing_time_or_status')
	meta = meta.loc[X.index]
	_drop((meta[time_col] < 0).values, 'negative_time')
	meta = meta.loc[X.index]

	status = (meta[event_col].astype(float) != 0).values
	y = make_surv_y(status, meta[time_col].values)

	msg = (f'{set_name} set: {n_read} row(s) read from {os.path.basename(features_path)}, {X.shape[0]} kept, '
		   f'{n_read - X.shape[0]} dropped; {int(status.sum())} event(s), {int((~status).sum())} censored')

	(warn if lost and set_name != 'training' else log)(msg)

	if dropped is not None:
		dropped.extend(lost)

	return X, y


INDEX_LIKE_NAMES = ('X', 'index', 'Index', 'id', 'ID')


def index_like_columns(X):

	'''
	Columns that look like a row index rather than a feature: a typical name ("X" is
	what R's read.csv calls an unnamed first column; "Unnamed: ..." is pandas'), or an
	integer column that is a strictly increasing sequence in ptid order. A row number
	that follows the patient ID order can carry information unrelated to the images
	(e.g. enrolment period) and must not be used as a feature.
	'''

	sus = [c for c in X.columns if str(c) in INDEX_LIKE_NAMES or str(c).startswith('Unnamed')]
	srt = X.sort_index()

	for c in srt.columns:

		v = srt[c].values.astype(float)

		if c not in sus and len(v) > 10 and np.all(v == np.round(v)) and np.all(v[1:] > v[:-1]):
			sus.append(c)

	return sus


def load_clinical(path, columns, index, set_name, dropped):

	C = _read_tsv(path)

	if columns:

		missing = [c for c in columns if c not in C.columns]

		if missing:
			raise ValueError(f'{path}: clinical column(s) not found: {missing}')

		C = C[columns]

	C = C.reindex(index)
	bad = C.isna().any(axis=1)

	for p in C.index[bad]:
		dropped.append({'set': f'{set_name}_clinical', 'ptid': p, 'reason': 'missing_clinical_covariate'})

	return C, ~bad.values


def encode_clinical(C_train, C_test):

	'''
	Numeric columns standardized with training statistics; categorical columns one-hot
	encoded with the TRAINING levels (first level dropped). A test level unseen in
	training gets all-zero indicators (logged).
	'''

	num = [c for c in C_train.columns if pd.api.types.is_numeric_dtype(C_train[c])]
	cat = [c for c in C_train.columns if c not in num]
	parts_tr, parts_te = [], []

	if num:

		mu = C_train[num].mean()
		sd = C_train[num].std(ddof=0).replace(0, 1.0)
		parts_tr.append((C_train[num] - mu) / sd)
		parts_te.append((C_test[num] - mu) / sd)

	for c in cat:

		levels = sorted(C_train[c].dropna().astype(str).unique())
		unseen = sorted(set(C_test[c].dropna().astype(str)) - set(levels))

		if unseen:
			warn(f'Clinical covariate "{c}": test level(s) {unseen} not present in training, encoded as the reference level')

		for lev in levels[1:]:
			parts_tr.append(pd.DataFrame({f'{c}={lev}': (C_train[c].astype(str) == lev).astype(float)}, index=C_train.index))
			parts_te.append(pd.DataFrame({f'{c}={lev}': (C_test[c].astype(str) == lev).astype(float)}, index=C_test.index))

	D_tr = pd.concat(parts_tr, axis=1)
	D_te = pd.concat(parts_te, axis=1)

	return D_tr, D_te


def log_environment(outdir):

	import platform
	import socket
	from importlib import metadata as md

	def _v(name):
		try:
			return md.version(name)
		except Exception:
			return 'not installed'

	key = ['numpy', 'scipy', 'pandas', 'scikit-learn', 'scikit-survival', 'lifelines', 'joblib', 'matplotlib']
	log(f'Python {platform.python_version()} ({sys.executable}) on {socket.gethostname()}, '
		f'CONDA_PREFIX={os.environ.get("CONDA_PREFIX", "unset")}, TMPDIR={tempfile.gettempdir()}')
	log('Library versions: ' + ', '.join(f'{k} {_v(k)}' for k in key))

	try:

		with open(os.path.join(outdir, 'environment.txt'), 'w') as f:
			f.write(f'python\t{platform.python_version()}\t{sys.executable}\n')
			f.write(f'host\t{socket.gethostname()}\n')
			f.write(f'CONDA_PREFIX\t{os.environ.get("CONDA_PREFIX", "unset")}\n')
			f.write(f'TMPDIR\t{tempfile.gettempdir()}\n')
			for name, version in sorted({(d.metadata["Name"] or "?", d.version) for d in md.distributions()},
										key=lambda t: t[0].lower()):
				f.write(f'{name}\t{version}\n')

	except Exception as e:
		warn(f'Could not write environment.txt: {e}')


# ---------------------------------------------------------------------------
# 7. Selected models: OOF scores, ensemble, archetype feature space
# ---------------------------------------------------------------------------

def oof_risk(pipe, X, y, n_splits, seed):

	'''
	Out-of-fold risk on the training set: a clone of the pipeline (same, already chosen
	hyperparameters) is refit on K-1 folds and scores the held-out fold. Training only.
	'''

	cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
	out = np.full(len(y), np.nan)

	for tr, te in cv.split(np.zeros((len(y), 1)), y[EVENT_FIELD].astype(int)):

		m = clone(pipe)

		with warnings.catch_warnings():
			warnings.simplefilter('ignore')
			m.fit(X.iloc[tr], y[tr])

		out[te] = predict_risk(m, X.iloc[te])

	return out


class SelectedModel:

	'''One criterion's model: the members and their per-member standardization.'''

	def __init__(self, criterion, members):

		self.criterion = criterion
		self.members = members      # list of pool rows (dicts) incl. fitted_pipeline
		self.mu = []
		self.sd = []
		self.oof = None

	def fit_oof(self, X, y, n_splits, seed, oof_cache):

		zs = []

		for r in self.members:

			if r['label'] not in oof_cache:
				oof_cache[r['label']] = oof_risk(r['fitted_pipeline'], X, y, n_splits, seed)

			o = oof_cache[r['label']]
			mu, sd = float(np.mean(o)), float(np.std(o))
			sd = sd if sd > 0 else 1.0
			self.mu.append(mu)
			self.sd.append(sd)
			zs.append((o - mu) / sd)

		self.oof = np.mean(zs, axis=0)

		return self

	def risk(self, X):

		zs = [(predict_risk(r['fitted_pipeline'], X) - mu) / sd for r, mu, sd in zip(self.members, self.mu, self.sd)]

		return np.mean(zs, axis=0)

	def feature_space(self, X):

		'''
		Features the members actually see (transform + select of each fitted member,
		concatenated), used for the archetypes. For a single model this is exactly
		the former SURV module's space (its selected, transformed features).
		'''

		parts = []

		for r in self.members:

			pipe = r['fitted_pipeline']
			Xt = pipe[:-1].transform(X) if len(pipe.steps) > 1 else np.asarray(X, dtype=float)
			parts.append(np.asarray(Xt, dtype=float))

		return np.hstack(parts)


# ---------------------------------------------------------------------------
# 8. run
# ---------------------------------------------------------------------------

def config_from_args(args, **overrides):

	'''Config from the parsed CLI arguments; overrides fix fields (PILOT_SURV).'''

	g = lambda name, default=None: getattr(args, name, default)
	cfg = Config(
		INPUT=args.input, metadata=args.metadata,
		validation=args.validation, metadata_validation=args.metadata_validation,
		additional=g('additional'), additional_validation=g('additional_validation'),
		clinical=g('clinical'), clinical_validation=g('clinical_validation'),
		clinical_columns=g('clinical_columns'), clinical_ridge=g('clinical_ridge', 1e-4),
		time_col=g('time_col', 'OS.time'), event_col=g('event_col', 'OS.status'),
		OUT=args.output, json=args.json,
		transformations=g('transformations'), fs_algorithms=g('fs_algorithms'), models=g('models'),
		fs_n_features_grid=g('fs_n_features_grid'), fs_alpha_grid=g('fs_alpha_grid'),
		vif_threshold=g('vif_threshold', 5.0),
		inner_n_splits=g('inner_n_splits', 3), inner_n_repeats=g('inner_n_repeats', 3),
		search=g('search', 'RandomizedSearchCV'), n_iter=g('n_iter', 5),
		selection_criteria=g('selection_criteria'), primary_criterion=g('primary_criterion', 'top1'),
		one_se_simplicity=g('one_se_simplicity', 'complexity'),
		time_points=g('time_points'), tau=g('tau'), n_bootstrap=g('n_bootstrap', 2000),
		archetypes=g('archetypes', False), archetype_grid=g('archetype_grid'),
		archetype_criterion=g('archetype_criterion') or 'logrank',
		robust_parameter=g('robust_parameter'), n_quantiles=g('n_quantiles', 100),
		seed=g('seed'), threads=g('threads', 1), verbose=g('verbose', False),
	)

	for k, v in overrides.items():
		setattr(cfg, k, v)

	return cfg


def run_search(cfg, module='NESTOR_SURV'):

	try:

		import resource
		soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)

		if soft < hard:
			resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

	except Exception:
		pass

	cfg.robust_range = tuple(cfg.robust_parameter) if cfg.robust_parameter else (25.0, 75.0)

	if os.path.exists(cfg.OUT):

		if not os.access(os.path.abspath(cfg.OUT), os.W_OK):
			error('Missing write permissions on the output folder')
			sys.exit(1)

		if os.listdir(cfg.OUT):
			error('The output folder is not empty: specify another output folder or clean the current one')
			sys.exit(1)

	else:

		try:
			os.makedirs(cfg.OUT)
		except Exception as e:
			error('Cannot create the output folder: ' + str(e))
			sys.exit(1)

	def out(name):
		# Layout: environment.txt in the output folder; every table in tables/, every
		# figure in plots/ (sub-folders allowed in `name`).
		sub = 'plots' if name.endswith(('.pdf', '.png')) else 'tables'
		path = os.path.join(cfg.OUT, sub, name)
		os.makedirs(os.path.dirname(path), exist_ok=True)
		return path

	log(f'{module}: leakage-safe survival pipeline search (fixed training/test split)')
	log_environment(cfg.OUT)

	if not cfg.verbose:
		warnings.simplefilter('ignore')
		os.environ['PYTHONWARNINGS'] = 'ignore'

	for name, values, allowed in (('--transformations', cfg.transformations, engine.TRANSFORMATIONS),
								  ('--fs-algorithms', cfg.fs_algorithms, SURV_FS),
								  ('--models', cfg.models, SURV_MODELS),
								  ('--selection-criteria', cfg.selection_criteria, SELECTION_CRITERIA)):
		bad = [v for v in values if v not in allowed]
		if bad:
			error(f'{name}: unknown value(s) {bad}; allowed: {allowed}')
			sys.exit(1)

	if cfg.primary_criterion not in cfg.selection_criteria:
		error(f'--primary-criterion {cfg.primary_criterion} is not among --selection-criteria')
		sys.exit(1)

	# ---- data ----
	dropped = []

	try:
		X, y = load_set(cfg.INPUT, cfg.metadata, cfg.time_col, cfg.event_col, cfg.additional, 'training', dropped)
		X_test, y_test = load_set(cfg.validation, cfg.metadata_validation, cfg.time_col, cfg.event_col,
								  cfg.additional_validation, 'test', dropped)
	except Exception as e:
		error('Unable to load the data: ' + str(e))
		sys.exit(1)

	overlap = sorted(set(X.index) & set(X_test.index))

	if overlap:
		error(f'{len(overlap)} ptid(s) present in both training and test, e.g. {overlap[:5]}')
		sys.exit(1)

	if X.index.duplicated().any() or X_test.index.duplicated().any():
		error('Duplicated ptid in the training or test features')
		sys.exit(1)

	suspicious = index_like_columns(X)

	if suspicious:
		error(f'Column(s) that look like a row index, not a feature: {suspicious}. Remove them from the '
			  f'feature files (e.g. the "X" column R adds when reading a CSV with an unnamed first column) and relaunch.')
		sys.exit(1)

	constant = list(X.columns[X.std(ddof=0) <= 0])
	X = X.drop(columns=constant)

	with open(out('removed.constant.txt'), 'w') as f:
		f.write(''.join(c + '\n' for c in constant))

	log(f'Removed {len(constant)} zero-variance feature(s) (training set)')

	X, removed = engine.spearman_prefilter(X)

	with open(out('removed.spearman.txt'), 'w') as f:
		f.write(''.join(c + '\n' for c in removed))

	missing = [c for c in X.columns if c not in X_test.columns]

	if missing:
		error(f'The test set is missing {len(missing)} feature(s) kept in training: {missing[:10]}')
		sys.exit(1)

	X_test = X_test[X.columns]
	log(f'Features after the unsupervised prefilters (training only): {X.shape[1]}')

	# ---- clinical ----
	C_tr = C_te = None
	clin_mask_tr = clin_mask_te = None

	if cfg.clinical:

		if not cfg.clinical_validation:
			error('--clinical requires --clinical-validation')
			sys.exit(1)

		if not cfg.clinical_columns:
			# The clinical file is often the metadata file itself, which holds the outcome
			# (and derived labels such as dead_2yr): the covariates must be listed explicitly.
			error('--clinical requires --clinical-columns (the covariates of the clinical model, listed explicitly)')
			sys.exit(1)

		leaking = [c for c in cfg.clinical_columns if c in (cfg.time_col, cfg.event_col)]

		if leaking:
			error(f'--clinical-columns contains the outcome column(s) {leaking}')
			sys.exit(1)

		try:
			C_tr, clin_mask_tr = load_clinical(cfg.clinical, cfg.clinical_columns, X.index, 'training', dropped)
			C_te, clin_mask_te = load_clinical(cfg.clinical_validation, cfg.clinical_columns, X_test.index, 'test', dropped)
		except Exception as e:
			error('Unable to load the clinical covariates: ' + str(e))
			sys.exit(1)

		log(f'Clinical covariates: {list(C_tr.columns)}; complete in {int(clin_mask_tr.sum())}/{len(clin_mask_tr)} '
			f'training and {int(clin_mask_te.sum())}/{len(clin_mask_te)} test patient(s) (clinical comparisons use '
			f'only these; the radiomics models use every patient)')

	pd.DataFrame(dropped, columns=['set', 'ptid', 'reason']).to_csv(out('dropped_patients.tsv'), sep='\t', index=False)

	# ---- parameters ----
	try:
		with open(cfg.json) as f:
			raw = json.load(f)
	except Exception as e:
		error(f'Unable to read {cfg.json}: {e}')
		sys.exit(1)

	params = {}

	for k, v in raw.items():
		if k in JSON_KEYS:
			params[JSON_KEYS[k]] = v
		else:
			warn(f'{cfg.json}: key "{k}" not used (known: {list(JSON_KEYS)})')

	# ---- time grid for the time-dependent AUC and Uno's tau (training only) ----
	t_events = y[TIME_FIELD][y[EVENT_FIELD]]

	if cfg.time_points:
		times = np.asarray(sorted(cfg.time_points), dtype=float)
	else:
		times = np.percentile(t_events, [25, 50, 75])
		warn(f'--time-points not given: time-dependent AUC at the 25th/50th/75th percentile of training event times '
			 f'({", ".join(f"{t:.3g}" for t in times)}, in the units of {cfg.time_col})')

	tau = float(cfg.tau) if cfg.tau is not None else float(np.percentile(y[TIME_FIELD], 90))
	log(f'Uno c-index truncated at tau = {tau:.4g} ({"--tau" if cfg.tau is not None else "90th percentile of training follow-up"})')

	# ---- search ----
	cv = EventStratifiedCV(cfg.inner_n_splits, cfg.inner_n_repeats, cfg.seed)
	grid = [(t, fs, m) for t in cfg.transformations for fs in cfg.fs_algorithms for m in cfg.models]

	log(f'Search space: {len(cfg.transformations)} transformation(s) x {len(cfg.fs_algorithms)} FS x '
		f'{len(cfg.models)} model(s) = {len(grid)} pipeline(s)')
	log(f'Inner CV: {cfg.inner_n_splits}-fold x {cfg.inner_n_repeats} repeat(s), stratified on the event indicator; '
		f'score = Harrell c-index; {cfg.search}' + (f', n_iter={cfg.n_iter}' if cfg.search == 'RandomizedSearchCV' else '')
		+ f'; seed={cfg.seed}, threads={cfg.threads}')
	log(f'FS grids: univariate k={cfg.fs_n_features_grid}; Lasso/ElasticNet alpha_frac={cfg.fs_alpha_grid} '
		f'(x alpha_max of the data being fitted); VIF threshold={cfg.vif_threshold}')
	log(f'Selection criteria: {", ".join(cfg.selection_criteria)} (by mean inner c-index); primary: {cfg.primary_criterion}'
		+ (f'; one-se simplicity: {cfg.one_se_simplicity}' if 'one-se' in cfg.selection_criteria else ''))
	if cfg.archetypes:
		try:
			lo_, hi_, n_ = archetype_grid(cfg.archetype_grid)
		except ValueError as e:
			error(str(e))
			sys.exit(1)
		if cfg.archetype_criterion not in ARCHETYPE_CRITERIA:
			error(f'--archetype-criterion must be one of {", ".join(ARCHETYPE_CRITERIA)}, got {cfg.archetype_criterion}')
			sys.exit(1)
		how = ('smallest log-rank p' if cfg.archetype_criterion == 'logrank'
			   else 'largest lower bound of the 95% CI of the HR (high vs low)')
		log(f'Archetype threshold: training sweep over {n_} values in [{lo_:g}, {hi_:g}], chosen by {how}')
	log('Test set: used once, after selection, for the reported metrics only')

	pool, failures = [], []
	cache_dir = tempfile.mkdtemp(prefix='pyramid_surv_cache_')
	t_start = time.time()

	try:

		for i, (t, fs, m) in enumerate(grid):

			label = f'{t}__{fs}__{m}'

			try:

				r = run_inner_search(t, fs, m, X, y, params, cfg, cv, cache_dir)
				pool.append(r)
				log(f'  [{i + 1}/{len(grid)}] {label}: inner c-index {r["inner_score"]:.4f} '
					f'(sd {np.std(r["inner_scores_per_fold"], ddof=1):.4f}), {r["n_features"]} feature(s), {r["fit_seconds"]}s')

			except Exception as e:

				failures.append({'label': label, 'transformation': t, 'FS': fs, 'ML': m,
								 'reason': _classify(e), 'error': _short(e)})
				warn(f'  [{i + 1}/{len(grid)}] {label}: failed ({_classify(e)}): {_short(e, 150)}')

			elapsed = time.time() - t_start
			eta = elapsed / (i + 1) * (len(grid) - i - 1)

			if (i + 1) % 10 == 0:
				log(f'  progress {i + 1}/{len(grid)}, elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min')

	finally:

		shutil.rmtree(cache_dir, ignore_errors=True)

	log(f'Effective search space: {len(pool)}/{len(grid)} pipeline(s) completed')

	if failures:
		pd.DataFrame(failures).to_csv(out('failures.tsv'), sep='\t', index=False)
		warn(f'{len(failures)} pipeline(s) failed, see failures.tsv')

	space = []

	for axis in ('transformation', 'FS', 'ML'):
		for value in sorted({g[('transformation', 'FS', 'ML').index(axis)] for g in grid}):
			n_decl = sum(1 for g in grid if g[('transformation', 'FS', 'ML').index(axis)] == value)
			n_ok = sum(1 for r in pool if r[axis] == value)
			reasons = pd.Series([f['reason'] for f in failures if f[axis] == value]).value_counts().to_dict()
			space.append({'axis': axis, 'value': value, 'n_declared': n_decl, 'n_completed': n_ok,
						  'n_failed': n_decl - n_ok, **{f'failed_{k}': v for k, v in reasons.items()}})

	pd.DataFrame(space).fillna(0).to_csv(out('search_space_effective.tsv'), sep='\t', index=False)

	if not pool:
		error('Every pipeline failed - see failures.tsv')
		sys.exit(1)

	pool_rows = []

	for r in pool:
		pf = r['inner_scores_per_fold']
		pool_rows.append({k: r[k] for k in ('label', 'transformation', 'FS', 'ML', 'inner_score')} | {
			'inner_score_sd': float(np.std(pf, ddof=1)) if len(pf) > 1 else np.nan,
			'inner_scores_per_fold': ','.join(f'{v:.6f}' for v in pf),
			'n_features': r['n_features'], 'best_params': r['best_params'], 'converged': r['converged'],
			'n_param_combos_tried': r['n_param_combos_tried'], 'n_failed_param_combos': r['n_failed_param_combos'],
			'fit_seconds': r['fit_seconds'],
		})

	pd.DataFrame(pool_rows).sort_values('inner_score', ascending=False).to_csv(out('candidate_pool.tsv'), sep='\t', index=False)

	# ---- full pool on the test set: descriptive only ----
	fp_rows = []

	for r in pool:

		row = {k: r[k] for k in ('label', 'transformation', 'FS', 'ML', 'inner_score')}

		try:
			risk = predict_risk(r['fitted_pipeline'], X_test)
			row['test_c_harrell'] = harrell(y_test, risk)
			row['risk'] = ','.join(f'{v:.6g}' for v in risk)
		except Exception as e:
			row['test_c_harrell'] = np.nan
			row['risk'] = ''
			row['error'] = _short(e, 200)

		fp_rows.append(row)

	pd.DataFrame(fp_rows).to_csv(out('full_pool_validation_risk.tsv'), sep='\t', index=False)
	pd.DataFrame({'ptid': X_test.index}).to_csv(out('full_pool_validation_ptid.tsv'), sep='\t', index=False)
	log('Wrote full_pool_validation_risk.tsv (test risk of every pipeline - descriptive only, never used for selection)')

	# ---- selection (inner scores only) ----
	by_label = {r['label']: r for r in pool}
	scored = [(r['label'], r['inner_score']) for r in pool]
	scores_by_fold = {r['label']: r['inner_scores_per_fold'] for r in pool}
	selected, oof_cache = {}, {}

	for crit in cfg.selection_criteria:

		if crit == 'one-se':
			band = []
			chosen = select_one_se_surv(pool, band_out=band, simplicity=cfg.one_se_simplicity)
			pd.DataFrame(band).to_csv(out('one_se_band.tsv'), sep='\t', index=False)
		else:
			chosen = engine.select_top_fraction(scored, CRITERION_FRACTION[crit], scores_by_fold)
		sm = SelectedModel(crit, [by_label[c[0]] for c in chosen])
		sm.fit_oof(X, y, cfg.inner_n_splits, cfg.seed, oof_cache)
		selected[crit] = sm

		pd.DataFrame([{
			'criterion': crit, 'label': r['label'], 'transformation': r['transformation'], 'FS': r['FS'], 'ML': r['ML'],
			'inner_score': r['inner_score'], 'n_features': r['n_features'], 'best_params': r['best_params'],
			'oof_mean': mu, 'oof_sd': sd, 'oof_c_harrell': harrell(y, oof_cache[r['label']]),
			'features': ';'.join(selected_feature_names(r['fitted_pipeline'], X.columns)),
		} for r, mu, sd in zip(sm.members, sm.mu, sm.sd)]).to_csv(out(f'selection.{crit}.tsv'), sep='\t', index=False)

		log(f'{crit}: {len(sm.members)} pipeline(s); OOF c-index on training {harrell(y, sm.oof):.4f} '
			f'(best member: {sm.members[0]["label"]}, inner {sm.members[0]["inner_score"]:.4f})')

	# ---- clinical models (training only) ----
	# scores_test: name -> {'risk', 'mask', 'kind', 'criterion', 'subset'}; mask = test
	# patients the model is scored on (clinical models need complete covariates).
	scores_test, models_rows = {}, []
	all_test = np.ones(len(y_test), dtype=bool)

	def _add(name, risk, mask, kind, crit, subset):
		scores_test[name] = {'risk': risk, 'mask': mask, 'kind': kind, 'criterion': crit, 'subset': subset}

	for crit, sm in selected.items():
		_add(f'radiomics_{crit}', sm.risk(X_test), all_test, 'radiomics', crit, 'all')

	if C_tr is not None:

		from sksurv.linear_model import CoxPHSurvivalAnalysis

		D_tr, D_te = encode_clinical(C_tr[clin_mask_tr], C_te[clin_mask_te])
		y_tr_c = y[clin_mask_tr]

		def _fit_cox(D):
			m = CoxPHSurvivalAnalysis(alpha=cfg.clinical_ridge)
			with warnings.catch_warnings():
				warnings.simplefilter('ignore')
				m.fit(D.values, y_tr_c)
			return m

		def _full(values):
			r = np.full(len(y_test), np.nan)
			r[clin_mask_te] = values
			return r

		clin = _fit_cox(D_tr)
		_add('clinical', _full(clin.predict(D_te.values)), clin_mask_te, 'clinical', '', 'clinical_complete')
		models_rows += [{'model': 'clinical', 'term': c, 'coef': float(b)} for c, b in zip(D_tr.columns, clin.coef_)]

		for crit, sm in selected.items():

			# Radiomics alone on the same patients as the clinical model: the paired comparison.
			_add(f'radiomics_{crit}@clinical_complete', sm.risk(X_test), clin_mask_te, 'radiomics', crit, 'clinical_complete')

			D_tr_r = D_tr.assign(radiomic_score=sm.oof[clin_mask_tr])
			D_te_r = D_te.assign(radiomic_score=sm.risk(X_test)[clin_mask_te])
			comb = _fit_cox(D_tr_r)
			_add(f'clinical+radiomics_{crit}', _full(comb.predict(D_te_r.values)), clin_mask_te,
				 'clinical+radiomics', crit, 'clinical_complete')
			models_rows += [{'model': f'clinical+radiomics_{crit}', 'term': c, 'coef': float(b)}
							for c, b in zip(D_tr_r.columns, comb.coef_)]

		pd.DataFrame(models_rows).to_csv(out('clinical_model.tsv'), sep='\t', index=False)
		log(f'Clinical Cox model: {D_tr.shape[1]} term(s) (ridge alpha={cfg.clinical_ridge}); the combined models add '
			f'the radiomic score as one covariate (OOF score on training, final-model score on test)')

	# ---- test set: evaluated once ----
	log(f'Evaluating {len(scores_test)} model(s) on the test set ({len(y_test)} patients, '
		f'{int(y_test[EVENT_FIELD].sum())} events), patient bootstrap n={cfg.n_bootstrap}, seed={cfg.seed}')

	point = {name: all_metrics(y, y_test[s['mask']], s['risk'][s['mask']], times, tau) for name, s in scores_test.items()}
	boot = bootstrap_metrics(y, y_test, {n: (s['risk'], s['mask']) for n, s in scores_test.items()},
							 times, tau, cfg.n_bootstrap, cfg.seed)
	metric_names = list(next(iter(point.values())).keys())
	rows = []

	for name, s in scores_test.items():

		row = {'model': name, 'kind': s['kind'], 'criterion': s['criterion'],
			   'primary': s['criterion'] == cfg.primary_criterion, 'test_subset': s['subset'],
			   'n_patients': int(s['mask'].sum()), 'n_events': int(y_test[EVENT_FIELD][s['mask']].sum())}

		for k in metric_names:
			lo, hi, _ = ci(boot[name][k]) if k in boot[name] else (np.nan, np.nan, 0)
			row.update({k: point[name][k], f'{k}_ci_low': lo, f'{k}_ci_high': hi})

		row['n_bootstrap_valid'] = int(boot[name]['c_harrell'].notna().sum()) if 'c_harrell' in boot[name] else 0
		rows.append(row)

	pd.DataFrame(rows).to_csv(out('validation_metrics.tsv'), sep='\t', index=False)

	for r in rows:
		log(f'  {r["model"]}: Harrell {r["c_harrell"]:.4f} [{r["c_harrell_ci_low"]:.4f}, {r["c_harrell_ci_high"]:.4f}], '
			f'Uno {r["c_uno"]:.4f} (n={r["n_patients"]}, events={r["n_events"]})')

	if 'clinical' in scores_test:

		comp = []

		for crit in selected:

			for a in (f'radiomics_{crit}@clinical_complete', f'clinical+radiomics_{crit}'):

				for k in ['c_harrell', 'c_uno'] + [m for m in metric_names if m.startswith('auc_t')]:

					d = (boot[a][k] - boot['clinical'][k]) if (k in boot[a] and k in boot['clinical']) else pd.Series(dtype=float)
					lo, hi, nb = ci(d)
					dv = d.dropna()
					p_two = float(min(1.0, 2 * min((dv <= 0).mean(), (dv >= 0).mean()))) if len(dv) else np.nan
					comp.append({'model': a, 'reference': 'clinical', 'criterion': crit,
								 'primary': crit == cfg.primary_criterion, 'metric': k,
								 'n_patients': int(clin_mask_te.sum()), 'model_value': point[a][k],
								 'reference_value': point['clinical'][k], 'difference': point[a][k] - point['clinical'][k],
								 'ci_low': lo, 'ci_high': hi, 'bootstrap_p': p_two, 'n_bootstrap_valid': nb})

		pd.DataFrame(comp).to_csv(out('validation_comparisons.tsv'), sep='\t', index=False)
		log('Wrote validation_comparisons.tsv (paired bootstrap: the same resampled test patients for both models)')

	# ---- risk groups ----
	group_rows = []
	aa_store = {}

	for crit, sm in selected.items():

		# Risk = mean of the members' scores standardized with their OOF training mean/SD.
		risk_te = sm.risk(X_test)
		res = pd.DataFrame({'ptid': X_test.index, 'time': y_test[TIME_FIELD], 'status': y_test[EVENT_FIELD].astype(int),
							'risk': risk_te}).set_index('ptid')
		pd.DataFrame({'ptid': X.index, 'time': y[TIME_FIELD], 'status': y[EVENT_FIELD].astype(int),
					  'oof_risk': sm.oof}).to_csv(out(f'train_oof_risk.{crit}.tsv'), sep='\t', index=False)

		g = {'criterion': crit, 'primary': crit == cfg.primary_criterion}

		try:
			# HR per 1 SD of the training OOF risk (unit fixed on training, applied to test).
			sd_oof = float(np.std(sm.oof))
			hr, lo, hi, p = cox_hr(risk_te / (sd_oof if sd_oof > 0 else 1.0), y_test, 'risk_per_sd')
			g.update({'hr_per_sd': hr, 'hr_per_sd_ci_low': lo, 'hr_per_sd_ci_high': hi, 'hr_per_sd_p': p})
		except Exception as e:
			warn(f'{crit}: continuous HR failed: {_short(e, 150)}')

		if cfg.archetypes:

			try:

				F_tr = sm.feature_space(X)
				F_te = sm.feature_space(X_test)
				a_low, a_high = get_extreme_archetypes(F_tr, sm.oof, cfg.seed)
				w_tr = high_risk_weight(F_tr, a_low, a_high)
				thr, sweep = find_threshold(w_tr, y, grid=cfg.archetype_grid, criterion=cfg.archetype_criterion)
				valid_t = sweep.dropna(subset=[ARCHETYPE_CRITERION_COLUMN[cfg.archetype_criterion]])['threshold']
				if len(valid_t) and thr in (float(valid_t.min()), float(valid_t.max())):
					warn(f'{crit}: archetype threshold {thr:.3f} is at the edge of the sweep '
						 f'[{valid_t.min():.3f}, {valid_t.max():.3f}] - the optimum may lie outside it (--archetype-grid)')
				sweep.to_csv(out(f'archetypes/archetype_threshold.{crit}.tsv'), sep='\t', index=False)

				w_te = high_risk_weight(F_te, a_low, a_high)
				aa_store[crit] = {'F_tr': F_tr, 'F_te': F_te, 'a_low': a_low, 'a_high': a_high, 'thr': thr,
								  'sweep': sweep, 'labels': np.where(w_te >= thr, 'High Risk', 'Low Risk')}
				res['low_risk_weight'] = 1 - w_te
				res['high_risk_weight'] = w_te
				res['aa_label'] = np.where(w_te >= thr, 'High Risk', 'Low Risk')
				res['risk_intensity'] = pd.cut(w_te, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
											   labels=['Pure Low', 'Lean Low', 'Borderline', 'Lean High', 'Pure High'],
											   include_lowest=True)

				g.update({'aa_threshold_train': thr, 'aa_criterion': cfg.archetype_criterion, 'aa_n_feature_space': F_tr.shape[1],
						  'n_high_train': int((w_tr >= thr).sum()), 'n_low_train': int((w_tr < thr).sum()),
						  'n_high_test': int((w_te >= thr).sum()), 'n_low_test': int((w_te < thr).sum())})

				if res['aa_label'].nunique() == 2:

					g['logrank_p_test'] = plot_km(res['aa_label'].values, y_test,
												  f'Archetype risk groups ({crit}), test set', out(f'archetypes/km_binary_aa.{crit}.pdf'))
					hr, lo, hi, p = cox_hr((res['aa_label'] == 'High Risk').astype(float).values, y_test, 'high_vs_low')
					g.update({'hr_high_vs_low': hr, 'hr_high_vs_low_ci_low': lo, 'hr_high_vs_low_ci_high': hi,
							  'hr_high_vs_low_p': p})

				else:
					warn(f'{crit}: all test patients fall in one archetype group, no KM/HR')

				if res['risk_intensity'].dropna().nunique() >= 2:
					g['logrank_p_intensity_test'] = plot_km(res['risk_intensity'], y_test,
															f'Archetype intensity ({crit}), test set',
															out(f'archetypes/km_intensity_aa.{crit}.pdf'))

			except Exception as e:
				warn(f'{crit}: archetype analysis failed: {_short(e, 200)}')

		res.to_csv(out(f'risk_scores.{crit}.tsv'), sep='\t')
		group_rows.append(g)

	pd.DataFrame(group_rows).to_csv(out('risk_groups.tsv'), sep='\t', index=False)

	for g in group_rows:
		if 'hr_high_vs_low' in g:
			log(f'  {g["criterion"]}{" (primary)" if g["primary"] else ""}: archetype High vs Low HR '
				f'{g["hr_high_vs_low"]:.2f} [{g["hr_high_vs_low_ci_low"]:.2f}, {g["hr_high_vs_low_ci_high"]:.2f}], '
				f'log-rank p {g["logrank_p_test"]:.2g} (threshold {g["aa_threshold_train"]:.3f} from training)')

	make_figures(out, pool, selected, rows, group_rows, fp_rows, aa_store, X, times)
	log(f'Figures in {os.path.join(cfg.OUT, "plots")}, tables in {os.path.join(cfg.OUT, "tables")}')
	log(f'{module} done in {(time.time() - t_start) / 60:.1f} min')
	sys.exit(0)

# Command-line options: defined in PYRAMID.py (NESTOR_SURV and PILOT_SURV), as for the other modules.
