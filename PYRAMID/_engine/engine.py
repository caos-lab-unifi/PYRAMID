"""
Shared nested-CV engine for NESTOR and PILOT.

Not exposed as a CLI command. NESTOR and PILOT are thin CLI wrappers around the
functions in this module, so the two share one implementation of:
  - the leakage-safe Pipeline (transform -> sample -> select -> classify)
  - the outer/inner nested cross-validation loop
  - per-fold failure handling (a candidate failing never aborts the run)
  - the selection criteria (top1 / top5 / top10 / one-SE)

Design notes (please read before extending):
  - The Spearman correlation prefilter is applied ONCE, upfront, on the raw dataset,
    before any outer fold is built - not inside the Pipeline. It only looks at
    feature-feature correlation, never the label, so it is treated as deterministic
    cleaning rather than a supervised, leakage-prone step. See FS.Spearmanfeatures.
  - Transformation and sampling ARE inside the Pipeline and are refit on every single
    inner fold, so that no information from the evaluation folds reaches them.
  - Feature selection defaults to one algorithm per candidate (explored as separate
    pipelines), not consensus. Consensus is available as an additional opt-in
    candidate (see ConsensusSelector) that recomputes agreement on every inner fold
    it is evaluated on - never once upfront.
  - The selectors here are clean fit/transform scikit-learn objects that compute the
    same statistics as FS.py's algorithms (ANOVA F-test, mutual information, RFECV,
    Lasso/ElasticNet-based selection), but are NOT the same code: FS.py's functions
    are procedural (they plot and write files per call) and are not fit/transform
    objects, so they cannot be reused unmodified inside a Pipeline refit thousands
    of times. If the exact numerical behaviour of FS.py's selectors matters for a
    specific analysis, this should be validated against FS.py's output on a held-out
    example before relying on NESTOR/PILOT for that axis.
"""

import sys
import os
import time
import re
import errno
import warnings
import pickle
import numpy as np
import pandas as pd
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import (
	StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer, QuantileTransformer,
)
from sklearn.feature_selection import (
	SelectKBest, f_classif, mutual_info_classif, RFECV, SelectFromModel,
)
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.exceptions import FitFailedWarning
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.under_sampling import AllKNN, CondensedNearestNeighbour, RepeatedEditedNearestNeighbours, TomekLinks, EditedNearestNeighbours

from ..utils import log, warn, error
from ..FS.FS import Spearmanfeatures


# ---------------------------------------------------------------------------
# 1. Spearman prefilter (once, upfront, on raw data)
# ---------------------------------------------------------------------------

def spearman_prefilter(X: pd.DataFrame):

	'''
	Remove redundant features above the standard PYRAMID threshold (|Spearman r| >= 0.9),
	computed ONCE on the full raw dataset before any split. Reuses FS.Spearmanfeatures
	unmodified. Returns (X_filtered, removed_feature_names).
	'''

	mask = Spearmanfeatures(X)
	removed = list(X.columns[~np.array(mask)])
	kept = X.columns[np.array(mask)]

	log(f'Spearman prefilter: removed {len(removed)} of {X.shape[1]} features (|r| >= 0.9), computed once on the raw dataset')

	return X[kept], removed


def plot_correlation_matrix(X: pd.DataFrame, outdir: str):

	'''
	Save the Spearman correlation heatmap of the raw (pre-filter) feature set - the
	same Correlation_matrix.pdf FS.py produces, computed once upfront (matches
	spearman_prefilter's scope: before any split, before any fold).
	'''

	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt
	import seaborn as sns

	os.makedirs(outdir, exist_ok=True)

	try:

		plt.figure(figsize=(12, 12))
		sns.heatmap(X.corr(method='spearman'))
		plt.title('Heatmap of data features')
		plt.tight_layout()
		plt.savefig(os.path.join(outdir, 'Correlation_matrix.pdf'))
		plt.clf()
		plt.close('all')

	except Exception as e:

		warn(f'plot_correlation_matrix: failed to produce the correlation heatmap: {e}')


# ---------------------------------------------------------------------------
# 2. Transformers (Pipeline-compatible, refit per fold)
# ---------------------------------------------------------------------------

class MixtureScaler(BaseEstimator, TransformerMixin):

	'''StandardScaler followed by MinMaxScaler, chained as a single fit/transform unit.'''

	def fit(self, X, y=None):

		self.scaler_ = StandardScaler().fit(X)
		self.normalizer_ = MinMaxScaler().fit(self.scaler_.transform(X))

		return self

	def transform(self, X):

		return self.normalizer_.transform(self.scaler_.transform(X))


class SafeYeoJohnson(BaseEstimator, TransformerMixin):

	'''
	Yeo-Johnson power transform. Falls back to a manually standardized + noise-jittered
	version if PowerTransformer fails to converge (mirrors DaTrax's fallback for the
	same failure mode, e.g. too many outliers or near-constant columns).
	'''

	def __init__(self, seed=None, log_label=None):
		self.seed = seed
		self.log_label = log_label

	def fit(self, X, y=None):

		X = np.asarray(X, dtype=float)
		# Training range per feature, used in transform() to clip out-of-range values
		# before the power transform (same reasoning as SafeBoxCox.transform).
		self.data_min_ = np.min(X, axis=0)
		self.data_max_ = np.max(X, axis=0)

		try:

			self.power_ = PowerTransformer(method='yeo-johnson', standardize=True)
			self.power_.fit(X)
			self.fallback_ = False

		except Exception as e:

			warn(f'{_ctx(self.log_label)}Yeo-Johnson failed to converge ({e}), falling back to standardized + jittered input')

			rng = np.random.default_rng(self.seed)
			self.train_mean_ = np.mean(X, axis=0)
			self.train_std_ = np.std(X, axis=0)
			self.fallback_ = True
			self.rng_ = rng

			X_scaled = (X - self.train_mean_) / (self.train_std_ + 1e-10)
			X_scaled = np.nan_to_num(X_scaled, posinf=1e10, neginf=-1e10)
			constant_mask = np.std(X_scaled, axis=0) < 1e-10
			X_scaled[:, constant_mask] = 0
			X_scaled = X_scaled + rng.normal(0, 1e-10, X_scaled.shape)
			self.constant_mask_ = constant_mask

			self.power_ = PowerTransformer(method='yeo-johnson', standardize=True)
			self.power_.fit(X_scaled)

		return self

	def transform(self, X):

		X = np.asarray(X, dtype=float)
		X = np.clip(X, self.data_min_, self.data_max_)

		if not self.fallback_:

			Xt = self.power_.transform(X)
			# Entries replaced by _finite_clip in the LAST transform call (after the final
			# refit: the training set itself) - exported to candidate_pool.tsv.
			self.n_clipped_ = _count_clipped(Xt)
			return _finite_clip(Xt)

		X_scaled = (X - self.train_mean_) / (self.train_std_ + 1e-10)
		X_scaled = np.nan_to_num(X_scaled, posinf=1e10, neginf=-1e10)
		X_scaled[:, self.constant_mask_] = 0
		X_scaled = X_scaled + self.rng_.normal(0, 1e-10, X_scaled.shape)

		Xt = self.power_.transform(X_scaled)
		self.n_clipped_ = _count_clipped(Xt)
		return _finite_clip(Xt)


class SafeBoxCox(BaseEstimator, TransformerMixin):

	'''
	Min-max shift into (1, 2) followed by Box-Cox, as in DaTrax. Falls back to a
	manually standardized + noise-jittered version (mirrors SafeYeoJohnson's fallback,
	same underlying failure mode: PowerTransformer(standardize=True) divides by a
	near-zero std on a near-constant transformed column, e.g. an assay feature with
	many samples at a detection floor/ceiling - common in non-imaging modalities like
	plasma biomarkers, less so in CT/MRI radiomics).
	'''

	def __init__(self, seed=None, log_label=None):
		self.seed = seed
		self.log_label = log_label

	def fit(self, X, y=None):

		X = np.asarray(X, dtype=float)
		self.minmax_ = MinMaxScaler(feature_range=(1, 2)).fit(X)
		# On the training data this is exactly [1, 2]; the clip only matters in transform().
		X_mm = np.clip(self.minmax_.transform(X), 1.0, 2.0)

		try:

			self.power_ = PowerTransformer(method='box-cox', standardize=True)
			Xt = self.power_.fit_transform(X_mm)

			if not np.all(np.isfinite(Xt)):
				raise ValueError('non-finite output after fit (likely a near-constant column)')

			self.fallback_ = False

		except Exception as e:

			# No PowerTransformer retry here, unlike SafeYeoJohnson's fallback: box-cox
			# requires strictly positive, non-constant input, so a column that defeated it
			# once (the exact failure just caught) reliably defeats it again even after
			# zeroing + an infinitesimal jitter - yeo-johnson tolerates zero/near-constant
			# values in a way box-cox fundamentally does not. The fallback output is the
			# standardized + jittered array itself, not a second power-transform of it.
			warn(f'{_ctx(self.log_label)}Box-Cox failed/produced non-finite values ({e}), falling back to standardized + jittered input')

			rng = np.random.default_rng(self.seed)
			self.train_mean_ = np.mean(X_mm, axis=0)
			self.train_std_ = np.std(X_mm, axis=0)
			self.fallback_ = True
			self.rng_ = rng
			self.constant_mask_ = self.train_std_ < 1e-10

		return self

	def transform(self, X):

		X = np.asarray(X, dtype=float)
		# Clip to the TRAINING range [1, 2] before the power transform. Box-Cox raises the
		# input to the fitted lambda: on skewed training columns lambda can be large (or
		# strongly negative), and a test value outside the training range then explodes -
		# e.g. 50 ** 15 ~ 3e25 above the range, or 1e-6 ** -5 = 1e30 below it (a lower clip
		# at 1e-6 would allow exactly that). Values beyond the training extremes are
		# mapped to the extremes, the standard winsorization for a transform that was only
		# fitted on that range. Uses training statistics only - no leakage.
		X_mm = np.clip(self.minmax_.transform(X), 1.0, 2.0)

		if not self.fallback_:

			Xt = self.power_.transform(X_mm)
			# Final safety net: sanitizes any residual non-finite value regardless of
			# cause (a near-constant column that slipped past the fit-time check above,
			# or an extreme out-of-training-range value at transform time) instead of
			# letting it propagate into the sampler/classifier and crash the candidate.
			self.n_clipped_ = _count_clipped(Xt)
			return _finite_clip(Xt)

		X_scaled = (X_mm - self.train_mean_) / (self.train_std_ + 1e-10)
		X_scaled = np.nan_to_num(X_scaled, posinf=1e10, neginf=-1e10)
		X_scaled[:, self.constant_mask_] = 0
		X_scaled = X_scaled + self.rng_.normal(0, 1e-10, X_scaled.shape)

		self.n_clipped_ = _count_clipped(X_scaled)
		return _finite_clip(X_scaled)


def _count_clipped(X, bound=1e10):

	'''Number of entries _finite_clip would change (NaN, +-inf, or |x| > bound).'''

	X = np.asarray(X, dtype=float)
	return int(np.sum(~np.isfinite(X)) + np.sum(np.abs(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)) > bound))


def _finite_clip(X, bound=1e10):

	'''
	Replace NaN/+-inf AND clip finite-but-huge values to +-bound. np.nan_to_num alone
	is not enough: Box-Cox with a large fitted lambda can return FINITE float64 values
	above float32's max (~3.4e38) for points outside the training range, which then
	crash any downstream step that casts to float32 ("Input X contains infinity or a
	value too large for dtype('float32')"). Clipping keeps the
	candidate alive; such extreme values simply make it score poorly, which is the
	honest outcome, rather than silently excluding it from the search.
	'''

	return np.clip(np.nan_to_num(X, nan=0.0, posinf=bound, neginf=-bound), -bound, bound)


TRANSFORMATIONS = [
	'none', 'scaler', 'normalize', 'mixture', 'robust',
	'yeo-johnson', 'box-cox', 'quantile-uniform', 'quantile-normal',
]


def make_transformer(kind, seed=None, robust_range=(25.0, 75.0), n_quantiles=100, log_label=None):

	'''
	Factory returning a fresh, unfitted Pipeline-compatible transformer for `kind`,
	or None if kind == 'none' (the step is then omitted from the Pipeline entirely).
	'''

	if kind == 'none':
		return None
	elif kind == 'scaler':
		return StandardScaler()
	elif kind == 'normalize':
		return MinMaxScaler()
	elif kind == 'mixture':
		return MixtureScaler()
	elif kind == 'robust':
		return RobustScaler(quantile_range=robust_range)
	elif kind == 'yeo-johnson':
		return SafeYeoJohnson(seed=seed, log_label=log_label)
	elif kind == 'box-cox':
		return SafeBoxCox(seed=seed, log_label=log_label)
	elif kind == 'quantile-uniform':
		return QuantileTransformer(output_distribution='uniform', n_quantiles=n_quantiles)
	elif kind == 'quantile-normal':
		return QuantileTransformer(output_distribution='normal', n_quantiles=n_quantiles)
	else:
		raise ValueError(f'Unknown transformation "{kind}"')


# ---------------------------------------------------------------------------
# 3. Samplers (Pipeline-compatible; k_neighbors resolved dynamically per fold)
# ---------------------------------------------------------------------------

def _ctx(log_label):

	'''Prefix identifying the candidate a warning comes from (empty when unknown).'''

	return f'[{log_label}] ' if log_label else ''


class FeatureSelectionFailedError(ValueError):

	'''
	The feature selector could not select any feature on this fold (e.g. Lasso or
	ElasticNet shrinking every coefficient to zero at a given C, AgglomerativeSelector
	with no scorable cluster, ConsensusSelector with no feature reaching the required
	support). Raised instead of silently keeping ALL features: that fallback turned the
	pipeline into an unlabelled "no feature selection" pipeline still carrying the
	selector's name, so a result could be credited to a selector that did not select.
	With error_score=np.nan in run_inner_search, a failure tied to one hyperparameter
	configuration (e.g. one C value) drops only that configuration; a failure on a fold
	for every configuration excludes the candidate (reason fs_not_applicable).
	'''


class AllConfigurationsFailedError(RuntimeError):

	'''No hyperparameter configuration of a (candidate, classifier) pair produced a
	score on every inner fold; the message carries the underlying failure(s).'''


class CacheDiskFullError(RuntimeError):

	'''
	The temporary directory used for the pipeline cache ran out of space. Fatal on
	purpose: it is an infrastructure problem, not a property of the candidate, and
	carrying on would silently shrink the search space (every later candidate would
	fail the same way and be excluded as if it had failed on the data).
	'''


def _is_disk_full(e):

	return (isinstance(e, OSError) and getattr(e, 'errno', None) == errno.ENOSPC) or 'No space left on device' in str(e)


def _is_cache_error(e, cache_dir):

	'''
	True for errors that come from the joblib pipeline cache rather than from the data
	or the model: a cache file missing or half-written because parallel workers of the
	same candidate write to the same cache dir at the same time (joblib Memory is not
	safe under concurrent first writes - more frequent on network filesystems), or a
	full disk. Retrying without the cache gives the same result, only slower.
	'''

	if _is_disk_full(e):
		return True

	msg = str(e)

	if isinstance(e, OSError) and (cache_dir in msg or 'pyramid_pipeline_cache_' in msg
									or cache_dir in str(getattr(e, 'filename', '') or '')):
		return True

	if isinstance(e, (EOFError, pickle.UnpicklingError)):
		return True

	return False


class SamplerNotApplicableError(RuntimeError):

	'''
	The sampler cannot be applied to this fold at all - e.g. ADASYN on (near-)balanced
	classes, where it has no synthetic sample to generate. Deterministic given the fold
	(no searched hyperparameter affects it), so it fails identically for every
	classifier of the same candidate - run_inner_search uses that to skip them all at once.
	'''


class SingleClassAfterResamplingError(ValueError):

	'''
	Resampling removed every sample of one class (seen with RENN/SMOTEEN/CNN on small,
	noisy folds). Raised explicitly so the candidate is excluded REGARDLESS of the
	classifier: before this check, classifiers that tolerate a single-class fit
	(DecisionTree, RandomForest, GaussianNB, KNN) silently became constant predictors,
	got an inner score, could enter the top-k, and were only dropped at evaluation time.
	'''


class SafeNeighborSampler(BaseEstimator):

	'''
	Wraps a neighbor-based imblearn sampler and resolves k_neighbors/n_neighbors
	against the ACTUAL minority-class size of whatever fold it is fit on - mirroring
	SLIC.sampling()'s safe_k logic, but computed at fit_resample() time so it adapts
	correctly to every inner fold automatically (a fixed k chosen once at Pipeline
	construction time would not know the future fold sizes).
	'''

	def __init__(self, algorithm, seed=None, sampling_strategy='auto', neighbors=5, threads=1, log_label=None):
		self.algorithm = algorithm
		self.seed = seed
		self.sampling_strategy = sampling_strategy
		self.neighbors = neighbors
		self.threads = threads
		self.log_label = log_label

	def _build(self, y):

		min_class_count = min(Counter(y).values())
		safe_k = max(1, min(self.neighbors, min_class_count - 1))

		if safe_k < self.neighbors:
			warn(f'{_ctx(self.log_label)}{self.algorithm}: requested neighbors={self.neighbors} exceeds minority class size '
				 f'({min_class_count} samples) in this fold, reducing to {safe_k}')

		if self.algorithm == 'SMOTE':
			return SMOTE(k_neighbors=safe_k, sampling_strategy=self.sampling_strategy, random_state=self.seed)
		elif self.algorithm == 'ADASYN':
			return ADASYN(n_neighbors=safe_k, sampling_strategy=self.sampling_strategy, random_state=self.seed)
		elif self.algorithm == 'SMOTETomek':
			tomek_strategy = self.sampling_strategy if self.sampling_strategy in ['auto', 'all'] else 'auto'
			smote = SMOTE(k_neighbors=safe_k, sampling_strategy=self.sampling_strategy, random_state=self.seed)
			tomek = TomekLinks(sampling_strategy=tomek_strategy, n_jobs=self.threads)
			return SMOTETomek(sampling_strategy=self.sampling_strategy, smote=smote, tomek=tomek, random_state=self.seed)
		elif self.algorithm == 'SMOTEEN':
			enn_strategy = self.sampling_strategy if self.sampling_strategy in ['auto', 'all'] else 'auto'
			smote = SMOTE(k_neighbors=safe_k, sampling_strategy=self.sampling_strategy, random_state=self.seed)
			enn = EditedNearestNeighbours(sampling_strategy=enn_strategy, n_jobs=self.threads, n_neighbors=safe_k)
			return SMOTEENN(sampling_strategy=self.sampling_strategy, smote=smote, enn=enn, random_state=self.seed)
		elif self.algorithm == 'AllKNN':
			return AllKNN(sampling_strategy=self.sampling_strategy, n_jobs=self.threads, n_neighbors=safe_k)
		elif self.algorithm == 'CNN':
			return CondensedNearestNeighbour(sampling_strategy=self.sampling_strategy, n_jobs=self.threads, random_state=self.seed)
		elif self.algorithm == 'RENN':
			return RepeatedEditedNearestNeighbours(sampling_strategy=self.sampling_strategy, n_jobs=self.threads, n_neighbors=safe_k)
		else:
			raise ValueError(f'Unknown sampling algorithm "{self.algorithm}"')

	def fit_resample(self, X, y):

		sampler = self._build(y)
		counts_in = {k: int(v) for k, v in Counter(np.asarray(y).tolist()).items()}

		try:

			X_res, y_res = sampler.fit_resample(X, y)

		except (RuntimeError, ValueError) as e:

			msg = str(e)

			if self.algorithm == 'ADASYN' and ('No samples will be generated' in msg or 'neigbours' in msg or 'neighbours' in msg):
				raise SamplerNotApplicableError(
					f'ADASYN not applicable on this fold (class counts {counts_in}): {msg}') from e

			raise

		counts_out = {k: int(v) for k, v in Counter(np.asarray(y_res).tolist()).items()}

		# Recorded on the fitted step: after the final refit on the whole training set,
		# this is the class balance the classifier actually learned from (exported to
		# candidate_pool.tsv as resampled_n_neg / resampled_n_pos).
		self.resampled_counts_ = counts_out

		if len(counts_out) < 2:
			raise SingleClassAfterResamplingError(
				f'{self.algorithm} left a single class after resampling (in: {counts_in}, out: {counts_out})')

		return X_res, y_res

	# imblearn.Pipeline checks for this attribute to treat the step as a sampler
	_estimator_type = 'sampler'


SAMPLERS = ['none', 'SMOTE', 'ADASYN', 'SMOTETomek', 'SMOTEEN', 'AllKNN', 'CNN', 'RENN']


def make_sampler(kind, seed=None, sampling_strategy='auto', neighbors=5, threads=1, log_label=None):

	'''Factory returning a fresh sampler for `kind`, or None if kind == 'none'.'''

	if kind == 'none':
		return None

	if kind not in SAMPLERS:
		raise ValueError(f'Unknown sampling algorithm "{kind}"')

	return SafeNeighborSampler(algorithm=kind, seed=seed, sampling_strategy=sampling_strategy,
								neighbors=neighbors, threads=threads, log_label=log_label)


# ---------------------------------------------------------------------------
# 4. Feature selectors (Pipeline-compatible, refit per fold)
# ---------------------------------------------------------------------------

FS_ALGORITHMS = [
	'ANOVA', 'MI', 'RFECV_LR', 'RFECV_LR_L1', 'RFECV_LR_L2', 'RFECV_LR_EN',
	'RFECV_Perceptron', 'RFECV_RF', 'RFECV_GB', 'RFECV_SVM', 'Lasso', 'ElasticNet', 'Agglomerative',
]

# Iteration caps of the iterative solvers, stated explicitly (scikit-learn's defaults for
# LogisticRegression/Perceptron; 1000 for SVC). Fits that stop at the cap are typical on
# untransformed radiomic features (transformation 'none') and the ConvergenceWarning is
# hidden by the global warning filter, so whether each final refit converged is recorded
# in candidate_pool.tsv (clf_converged / select_converged, see convergence_status) and
# summarised in the log, instead of raising the caps (which would lengthen the runs).
LR_MAX_ITER = 100
SVC_MAX_ITER = 1000
PERCEPTRON_MAX_ITER = 1000

_RFECV_ESTIMATORS = {
	'RFECV_LR':         lambda seed, threads: LogisticRegression(penalty=None, max_iter=LR_MAX_ITER, random_state=seed, n_jobs=threads),
	'RFECV_LR_L1':      lambda seed, threads: LogisticRegression(penalty='l1', solver='liblinear', max_iter=LR_MAX_ITER, random_state=seed, n_jobs=threads),
	'RFECV_LR_L2':      lambda seed, threads: LogisticRegression(penalty='l2', max_iter=LR_MAX_ITER, random_state=seed, n_jobs=threads),
	'RFECV_LR_EN':      lambda seed, threads: LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, max_iter=LR_MAX_ITER, random_state=seed, n_jobs=threads),
	'RFECV_RF':         lambda seed, threads: RandomForestClassifier(random_state=seed, n_jobs=threads),
	'RFECV_Perceptron': lambda seed, threads: Perceptron(max_iter=PERCEPTRON_MAX_ITER, random_state=seed, n_jobs=threads),
	'RFECV_GB':         lambda seed, threads: GradientBoostingClassifier(random_state=seed),
	'RFECV_SVM':        lambda seed, threads: SVC(kernel='linear', probability=False, max_iter=SVC_MAX_ITER, random_state=seed),
}


class RankSelector(BaseEstimator, TransformerMixin):

	'''
	Keep the top `n_features` by score, where score_func computes a per-feature score
	(ANOVA F-score or mutual information). Replaces an implicit statistical threshold
	(e.g. a percentile of a theoretical distribution, or of the observed scores) with
	an explicit, pre-specified number of features - the same "top N by rank" principle
	the standalone FS module already uses for consensus selection (--rank), applied per individual
	algorithm. n_features is a plain attribute so it can be exposed as a searchable
	hyperparameter (select__n_features) in GridSearchCV/RandomizedSearchCV, letting the
	inner CV choose it rather than fixing it upfront.

	n_features=None (the default) means NO truncation: every feature is kept, and the
	step only computes/stores scores for diagnostic plotting. This is the safer default
	- an explicit number (e.g. 15) must be requested for any filtering to happen, rather
	than an arbitrary count being applied silently.
	'''

	def __init__(self, score_func='anova', n_features=None, seed=None):
		self.score_func = score_func
		self.n_features = n_features
		self.seed = seed

	def _scores(self, X, y):

		if self.score_func == 'anova':
			scores, _ = f_classif(X, y)
		elif self.score_func == 'mi':
			scores = mutual_info_classif(X, y, random_state=self.seed)
		else:
			raise ValueError(f'Unknown score_func "{self.score_func}"')

		return np.nan_to_num(scores, nan=0.0)

	def fit(self, X, y=None):

		X = np.asarray(X)
		self.scores_ = self._scores(X, y)

		if self.n_features is None:

			self.support_ = np.ones(X.shape[1], dtype=bool)
			return self

		n = min(int(self.n_features), X.shape[1])
		top_idx = np.argsort(self.scores_)[::-1][:n]

		self.support_ = np.zeros(X.shape[1], dtype=bool)
		self.support_[top_idx] = True

		return self

	def get_support(self):
		return self.support_

	def transform(self, X):
		X = np.asarray(X)
		return X[:, self.support_]


class AgglomerativeSelector(BaseEstimator, TransformerMixin):

	'''
	Replica of FS.ClusteringSelector's two-stage logic, refit per fold:
	1. Choose the number of clusters via silhouette score among configurations where
	   EVERY cluster has at least 2 x features_per_cluster members (see fit()) - not
	   silhouette score alone, which does not penalise a lone outlier isolated in its
	   own tiny cluster and would otherwise pick a configuration that then has nothing
	   scorable in step 2.
	2. Within each cluster, keep the top `features_per_cluster` features by absolute
	   Cohen's d effect size (in-cluster mean vs out-of-cluster mean), skipping features
	   already taken by an earlier cluster (as FS.get_cluster_features) - an explicit,
	   pre-specified count per cluster (default 5, same default as FS.get_cluster_features),
	   exposed as a parameter rather than hard-coded.
	'''

	def __init__(self, features_per_cluster=5, max_clusters=6, seed=None, log_label=None):
		self.features_per_cluster = features_per_cluster
		self.max_clusters = max_clusters
		self.seed = seed
		self.log_label = log_label

	def fit(self, X, y=None):

		X = np.asarray(X, dtype=float)
		n_samples = X.shape[0]

		# Ward clustering uses Euclidean distances, which are only meaningful when the
		# features are on comparable scales: without this, the few features with the
		# largest values (e.g. untransformed volumes, or RobustScaler outputs of features
		# with a near-zero IQR) dominate the distance and a single extreme sample ends up
		# alone in its own cluster at every cluster count (typically with transformation
		# 'none' or 'robust'). Standardized with this fold's own mean/std,
		# for the CLUSTERING only: Cohen's d below is scale-invariant per feature, so the
		# feature ranking is unchanged by it.
		mu = X.mean(axis=0)
		sd = X.std(axis=0)
		sd[sd < 1e-12] = 1.0
		X_clust = (X - mu) / sd

		# A cluster needs >= 2 members for Cohen's d to be computable at all (see below),
		# but a cluster right at that minimum still can't usefully rank features_per_cluster
		# of them - 2x is a simple, conservative margin so the configuration silhouette
		# picks is actually usable downstream, not just statistically valid.
		min_cluster_size = 2 * int(self.features_per_cluster)

		potential_clusters = [c for c in range(2, self.max_clusters + 1) if c < n_samples]

		best_score, best_labels, best_n = -np.inf, None, None
		# Best-by-silhouette configuration regardless of cluster size: not used as a
		# fallback (see the strict branch below), only reported in the error message when
		# no cluster count keeps every cluster above min_cluster_size.
		fallback_best_score, fallback_best_labels, fallback_best_n = -np.inf, None, None

		for n_clusters in potential_clusters:

			try:

				clusterer = AgglomerativeClustering(n_clusters=n_clusters, metric='euclidean', linkage='ward')
				labels = clusterer.fit_predict(X_clust)
				score = silhouette_score(X_clust, labels)

			except Exception:

				continue

			if score > fallback_best_score:
				fallback_best_score, fallback_best_labels, fallback_best_n = score, labels, n_clusters

			# Filtered OUT here, not discovered later at the Cohen's d step: a configuration
			# with any cluster smaller than min_cluster_size is skipped before it can even be
			# considered "best", instead of being picked by silhouette and only then found to
			# be unusable once every cluster's feature-scoring is attempted and fails.
			if np.bincount(labels).min() < min_cluster_size:
				continue

			if score > best_score:
				best_score, best_labels, best_n = score, labels, n_clusters

		if best_labels is None:

			# Strict: no fallback to a configuration with clusters below the minimum. Such a
			# configuration either cannot be scored at all ([n - 1, 1]) or ranks features on
			# a handful of samples, which is exactly what min_cluster_size exists to prevent.
			if fallback_best_labels is not None:
				sizes = sorted(np.bincount(fallback_best_labels).tolist(), reverse=True)
				raise FeatureSelectionFailedError(
					f'{_ctx(self.log_label)}AgglomerativeSelector: no cluster count in [2, {self.max_clusters}] keeps every '
					f'cluster >= {min_cluster_size} samples (2 x features_per_cluster) on this fold '
					f'(best-silhouette cluster sizes: {sizes})')

			raise FeatureSelectionFailedError(
				f'{_ctx(self.log_label)}AgglomerativeSelector: could not compute a silhouette score for any '
				f'cluster count in [2, {self.max_clusters}] on this fold')

		support = np.zeros(X.shape[1], dtype=bool)
		self.cohens_d_by_cluster_ = {}
		self.features_by_cluster_ = {}

		# First Cohen's d for every cluster, then the per-cluster pick - same two-pass
		# structure as FS.get_cluster_features.
		for cluster_id in np.unique(best_labels):

			in_cluster = X[best_labels == cluster_id]
			out_cluster = X[best_labels != cluster_id]

			if in_cluster.shape[0] < 2 or out_cluster.shape[0] < 2:
				continue

			mean_diff = in_cluster.mean(axis=0) - out_cluster.mean(axis=0)
			pooled_std = np.sqrt((in_cluster.var(axis=0, ddof=1) + out_cluster.var(axis=0, ddof=1)) / 2)
			self.cohens_d_by_cluster_[int(cluster_id)] = np.abs(mean_diff / (pooled_std + 1e-10))

		# Each cluster takes its top `features_per_cluster` features by |Cohen's d| that
		# no earlier cluster has already taken, in cluster order - as in
		# FS.get_cluster_features. Without this, with 2 clusters the two |d| vectors are
		# identical (cluster A vs rest == cluster B vs rest, sign flipped), both clusters
		# picked the same features, and the selector returned 5 features instead of 10.
		n = int(self.features_per_cluster)

		for cluster_id, cohens_d in self.cohens_d_by_cluster_.items():

			picked = []

			for idx in np.argsort(cohens_d)[::-1]:

				if not support[idx]:
					support[idx] = True
					picked.append(int(idx))

					if len(picked) == n:
						break

			self.features_by_cluster_[cluster_id] = picked

		if not support.any():

			# Should not happen any more with the strict minimum cluster size above; kept as
			# a guard so a selector that selects nothing can never pass silently.
			raise FeatureSelectionFailedError(
				f'{_ctx(self.log_label)}AgglomerativeSelector: no cluster could be scored on this fold '
				f'(cluster sizes: {sorted(np.bincount(best_labels).tolist(), reverse=True)})')

		self.support_ = support
		self.n_clusters_ = best_n
		self.labels_ = best_labels

		return self

	def get_support(self):
		return self.support_

	def transform(self, X):
		X = np.asarray(X)
		return X[:, self.support_]


class SafeSelectFromModel(SelectFromModel):

	'''
	SelectFromModel that FAILS EXPLICITLY when the regularized model keeps no feature:
	an L1/ElasticNet-regularized LogisticRegression that zeroes out every coefficient on
	a fold (plausible with a strong regularization on a small, high-dimensional training
	set - see fs_param_grid_keys for making C searchable) raises
	FeatureSelectionFailedError instead of silently keeping every feature, so that
	configuration scores NaN in the inner search rather than being reported as a
	"Lasso/ElasticNet" result that did no selection. get_support()/transform() keep a
	pass-through only as a defensive guard for an estimator that was never fitted
	through fit() above.
	'''

	def fit(self, X, y=None, **kwargs):

		super().fit(X, y, **kwargs)

		if super().get_support().sum() == 0:

			C = getattr(self.estimator, 'C', None)
			raise FeatureSelectionFailedError(
				f'SelectFromModel: the regularized model selected zero features on this fold '
				f'(all coefficients shrank to zero{f" at C={C}" if C is not None else ""})')

		return self

	def get_support(self, indices=False):

		support = super().get_support(indices=False)

		if not support.any():
			support = np.ones_like(support)

		return np.where(support)[0] if indices else support

	def transform(self, X):

		if not super().get_support().any():

			return np.asarray(X)

		return super().transform(X)


def make_selector(kind, seed=None, threads=1, inner_cv=3, n_features=None, features_per_cluster=5, log_label=None, scoring=None):

	'''
	Factory returning a fresh, unfitted Pipeline-compatible feature selector for `kind`.

	- ANOVA/MI: RankSelector, top `n_features` by score - an explicit count rather than an
	  implicit statistical threshold (None = keep every feature; in a search the count is
	  the hyperparameter select__n_features, see fs_param_grid_keys()).
	- RFECV_*: standard RFECV, which already searches the number of features itself
	  (no arbitrary count needed), scored with `scoring` (a scikit-learn scorer name, e.g. the
	  run's --metric; None = the estimator's own default, i.e. accuracy).
	- Lasso/ElasticNet: SelectFromModel wrapping a regularized LogisticRegression whose
	  C is intended to be exposed as a searchable hyperparameter (select__estimator__C)
	  by the caller's param_grid - the number of retained features then emerges from
	  the regularization strength chosen by the inner CV, not from a fixed count.
	- Agglomerative: AgglomerativeSelector, silhouette-chosen cluster count, top
	  `features_per_cluster` per cluster by Cohen's d (default 5, explicit parameter -
	  see AgglomerativeSelector docstring).
	'''

	if kind == 'ANOVA':
		return RankSelector(score_func='anova', n_features=n_features)
	elif kind == 'MI':
		return RankSelector(score_func='mi', n_features=n_features, seed=seed)
	elif kind == 'Agglomerative':
		return AgglomerativeSelector(features_per_cluster=features_per_cluster, seed=seed, log_label=log_label)
	elif kind in _RFECV_ESTIMATORS:
		estimator = _RFECV_ESTIMATORS[kind](seed, threads)
		cv = StratifiedKFold(n_splits=inner_cv)
		return RFECV(estimator=estimator, step=1, cv=cv, scoring=scoring, n_jobs=threads, min_features_to_select=1)
	elif kind == 'Lasso':
		return SafeSelectFromModel(LogisticRegression(penalty='l1', solver='liblinear', max_iter=LR_MAX_ITER, random_state=seed, C=1.0))
	elif kind == 'ElasticNet':
		return SafeSelectFromModel(LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, max_iter=LR_MAX_ITER, random_state=seed, C=1.0))
	else:
		raise ValueError(f'Unknown feature selection algorithm "{kind}"')


# Votes of the algorithms whose selection does not depend on n_features (everything but
# ANOVA/MI) are identical for every n_features value tried on the same fold: cached on
# disk (joblib Memory, shared by the worker processes) so they are computed once per fold
# instead of once per n_features value and per classifier. A failure is returned, not
# raised, so it is cached too.
_N_FEATURES_VOTERS = ('ANOVA', 'MI')


def _consensus_vote(alg, X, y, seed, threads, inner_cv, n_features, features_per_cluster, scoring):

	'''
	Support mask of one consensus voter on (X, y), or (None, error message) if it fails.
	Each voter is its standalone selector with default settings: in particular Lasso and
	ElasticNet vote with C=1.0 (make_selector), not over --fs-C-grid - there is no search
	over the voters' own parameters inside the consensus. Declared in the run log.
	'''

	try:

		selector = make_selector(alg, seed=seed, threads=threads, inner_cv=inner_cv, n_features=n_features,
								 features_per_cluster=features_per_cluster, log_label=None, scoring=scoring)
		selector.fit(X, y)

		return np.asarray(selector.get_support(), dtype=bool), None

	except Exception as e:

		return None, f'{type(e).__name__}: {e}'


class ConsensusSelector(BaseEstimator, TransformerMixin):

	'''
	Opt-in consensus feature selector: fits several base selectors on the SAME fold's
	training data, and keeps features chosen by at least `min_support` of them.
	Recomputed on every fold it is evaluated on (never fit once upfront), so agreement
	between algorithms is always assessed only using that fold's training data.

	min_support=None (default): strict majority of the algorithms that did NOT fail on
	this fold (n_effective // 2 + 1, e.g. 4 of 6, 6 of 10); an algorithm that fails (e.g.
	Agglomerative with no admissible clustering) does not vote and does not count. Fewer
	than 2 effective voters is a failure. An explicit min_support is used as given.

	The votes are never printed from here (this runs inside the search's worker
	processes, whose output is not reliably captured): failed voters, the selection of
	every voter and the vote counts are kept as attributes (see diagnostics(); also
	attached to the error as .consensus_diag), and reported by the main process.
	'''

	def __init__(self, algorithms, seed=None, threads=1, inner_cv=3, min_support=None, n_features=None, features_per_cluster=5,
				 log_label=None, scoring=None, memory=None):
		self.algorithms = algorithms
		self.seed = seed
		self.threads = threads
		self.inner_cv = inner_cv
		self.min_support = min_support
		self.n_features = n_features
		self.features_per_cluster = features_per_cluster
		self.log_label = log_label
		self.scoring = scoring
		self.memory = memory

	def fit(self, X, y=None):

		from sklearn.utils.validation import check_memory

		X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
		X_values = np.asarray(X_df.values)
		y_values = np.asarray(y)
		votes = np.zeros(X_df.shape[1], dtype=int)
		vote_fn = check_memory(self.memory).cache(_consensus_vote)

		self.selected_by_alg_ = {}
		self.failed_algs_ = {}

		for alg in self.algorithms:

			n_features = self.n_features if alg in _N_FEATURES_VOTERS else None
			support, err = vote_fn(alg, X_values, y_values, self.seed, self.threads, self.inner_cv, n_features,
								   self.features_per_cluster, self.scoring)

			if support is None:
				self.failed_algs_[alg] = err
				continue

			votes += support.astype(int)
			self.selected_by_alg_[alg] = [int(i) for i in np.where(support)[0]]

		n_effective = len(self.selected_by_alg_)
		min_support = self.min_support if self.min_support is not None else n_effective // 2 + 1

		self.votes_ = votes
		self.n_samples_ = int(X_values.shape[0])
		self.min_support_used_ = min_support
		self.n_voters_effective_ = n_effective
		self.max_votes_ = int(votes.max()) if votes.size else 0
		self.support_ = votes >= min_support

		failed = f'; failed: {",".join(self.failed_algs_)}' if self.failed_algs_ else ''

		if self.min_support is None and n_effective < 2:

			err = FeatureSelectionFailedError(
				f'{_ctx(self.log_label)}ConsensusSelector: only {n_effective} of {len(self.algorithms)} algorithms '
				f'selected features on this fold, at least 2 needed{failed}')
			err.consensus_diag = self.diagnostics()
			raise err

		if not self.support_.any():

			err = FeatureSelectionFailedError(
				f'{_ctx(self.log_label)}ConsensusSelector: no feature reached the required support '
				f'({min_support} of {n_effective} effective voters; max votes {self.max_votes_}{failed})')
			err.consensus_diag = self.diagnostics()
			raise err

		return self

	def diagnostics(self):

		'''Vote summary of the last fit (feature indices refer to the columns of X).'''

		return {'n_features': self.n_features, 'n_samples': int(self.n_samples_),
				'min_support': int(self.min_support_used_), 'n_voters': len(self.algorithms),
				'n_effective': int(self.n_voters_effective_), 'max_votes': int(self.max_votes_),
				'n_at_max': int(np.sum(self.votes_ == self.max_votes_)) if self.max_votes_ else 0,
				'selected': [int(i) for i in np.where(self.support_)[0]],
				'failed': dict(self.failed_algs_), 'selected_by_alg': dict(self.selected_by_alg_)}

	def transform(self, X):

		X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

		return X_df.values[:, self.support_]


# ---------------------------------------------------------------------------
# 5. Classifiers (from parameters.json; the standalone HyPerTune uses these too)
# ---------------------------------------------------------------------------

def make_classifier(name, seed=None):

	'''
	Base estimator for `name`: the single definition of the classifier families, shared by
	NESTOR/PILOT and the standalone HyPerTune (which does not keep a copy of its own). The
	classifier family names in parameters.json must resolve here, so any name present there
	needs an entry.
	Kernel/penalty/solver differences between variants (e.g. LogisticRegression_l1 vs
	_l2 vs _elasticnet) come entirely from the searched param_grid built from
	parameters.json, not from the constructor here.
	'''

	mapping = {
		'DecisionTreeClassifier':          DecisionTreeClassifier(random_state=seed),
		'GaussianNB':                       GaussianNB(),
		'GradientBoost':                    GradientBoostingClassifier(random_state=seed),
		'KNeighborsClassifier':             KNeighborsClassifier(),
		'LogisticRegression_elasticnet':    LogisticRegression(max_iter=LR_MAX_ITER, random_state=seed),
		'LogisticRegression_l1':            LogisticRegression(max_iter=LR_MAX_ITER, random_state=seed),
		'LogisticRegression_l2':            LogisticRegression(max_iter=LR_MAX_ITER, random_state=seed),
		'Perceptron_elasticnet':            Perceptron(max_iter=PERCEPTRON_MAX_ITER, random_state=seed),
		'Perceptron_l1':                     Perceptron(max_iter=PERCEPTRON_MAX_ITER, random_state=seed),
		'Perceptron_l2':                     Perceptron(max_iter=PERCEPTRON_MAX_ITER, random_state=seed),
		'RandomForestClassifier':           RandomForestClassifier(random_state=seed),
		'SupportVectorMachine':              SVC(max_iter=SVC_MAX_ITER, random_state=seed, probability=True),
		'SupportVectorMachine_linear':      SVC(max_iter=SVC_MAX_ITER, random_state=seed, probability=True),
		'SupportVectorMachine_mixed':        SVC(max_iter=SVC_MAX_ITER, random_state=seed, probability=True),
		'SupportVectorMachine_rbf':         SVC(max_iter=SVC_MAX_ITER, random_state=seed, probability=True),
		'SupportVectorMachine_sigmoid':     SVC(max_iter=SVC_MAX_ITER, random_state=seed, probability=True),
	}

	if name not in mapping:
		raise ValueError(f'Unknown classifier family "{name}"')

	return mapping[name]


# ---------------------------------------------------------------------------
# 6. Candidate definition and Pipeline builder
# ---------------------------------------------------------------------------

@dataclass
class Candidate:

	'''One point in the search space: a transformation x sampler x FS-algorithm choice.
	The classifier and its hyperparameters are searched by GridSearchCV/RandomizedSearchCV
	within this candidate, via param_grid built from parameters.json.'''

	transformation: str
	sampler: str
	fs_algorithm: str          # one of FS_ALGORITHMS, or 'consensus'
	fs_consensus_algorithms: Optional[list] = None   # only used when fs_algorithm == 'consensus'
	fs_consensus_min_support: Optional[int] = None   # idem; None = majority, max(2, n_algorithms // 2)

	def label(self):
		return f'{self.transformation}__{self.sampler}__{self.fs_algorithm}'


def build_pipeline(candidate: Candidate, classifier_name, seed=None, threads=1, inner_cv=3,
					robust_range=(25.0, 75.0), n_quantiles=100, sampling_strategy='auto', neighbors=5,
					fs_n_features=None, fs_features_per_cluster=5, memory=None, fs_scoring=None):

	'''
	Build one imblearn.Pipeline for a (candidate, classifier) pair. Steps whose kind is
	'none' are omitted entirely rather than included as a passthrough, keeping the
	Pipeline identical in behaviour to not having that axis at all.

	fs_scoring is the scorer RFECV uses to choose its number of features (the run's --metric;
	None = the estimator's default, accuracy).

	fs_n_features is the RankSelector/ConsensusSelector default count (ANOVA/MI); it is
	only a starting value - callers building a param_grid can override it per fold via
	the searchable 'select__n_features' key (see fs_param_grid_keys()). fs_features_per_cluster
	is the equivalent fixed (non-searchable) parameter for Agglomerative.

	Pipeline-internal steps (sampler, selector - including RFECV's own estimator) are
	always built single-threaded (n_jobs=1), regardless of `threads`. Parallelism lives
	at exactly one level: the outer RandomizedSearchCV/GridSearchCV in run_inner_search,
	which already receives n_jobs=threads. Letting inner steps ALSO claim `threads` workers
	each (as RFECV_RF's RandomForestClassifier, for instance, used to) nests parallelism
	instead of adding it, and typically slows things down (process-spawn overhead/CPU
	contention with joblib's default loky backend) rather than speeding them up.

	memory is an optional joblib.Memory (or path) forwarded to ImbPipeline for caching -
	see run_inner_search, which scopes and cleans up one cache per (outer fold, candidate)
	call so that steps preceding 'clf' (in particular RFECV, which has no searchable
	hyperparameter of its own - see fs_param_grid_keys) are not refit from scratch for
	every classifier x n_iter param combo that leaves them unchanged.
	'''

	steps = []

	# Candidate label (not the classifier) so warnings name their pipeline while every
	# classifier of the candidate keeps identical preprocessing-step parameters - the
	# per-candidate joblib cache is keyed on them and would otherwise stop being shared.
	log_label = candidate.label()

	transformer = make_transformer(candidate.transformation, seed=seed, robust_range=robust_range, n_quantiles=n_quantiles,
								   log_label=log_label)
	if transformer is not None:
		steps.append(('transform', transformer))

	sampler = make_sampler(candidate.sampler, seed=seed, sampling_strategy=sampling_strategy,
							neighbors=neighbors, threads=1, log_label=log_label)
	if sampler is not None:
		steps.append(('sample', sampler))

	if candidate.fs_algorithm == 'consensus':
		selector = ConsensusSelector(candidate.fs_consensus_algorithms, seed=seed, threads=1,
									  inner_cv=inner_cv, n_features=fs_n_features, min_support=candidate.fs_consensus_min_support,
									  features_per_cluster=fs_features_per_cluster, log_label=log_label, scoring=fs_scoring,
									  memory=memory)
	else:
		selector = make_selector(candidate.fs_algorithm, seed=seed, threads=1, inner_cv=inner_cv,
								  n_features=fs_n_features, features_per_cluster=fs_features_per_cluster,
								  log_label=log_label, scoring=fs_scoring)
	steps.append(('select', selector))

	steps.append(('clf', make_classifier(classifier_name, seed=seed)))

	return ImbPipeline(steps, memory=memory)


def fs_param_grid_keys(fs_algorithm, n_features_grid=None, C_grid=None, search='RandomizedSearchCV',
					   consensus_algorithms=None):

	'''
	Build the portion of param_grid controlled by the FS step, so its "how many
	features" decision is validated by the same inner CV as everything else rather
	than fixed upfront.

	- ANOVA/MI/consensus: 'select__n_features' is only added (and searched) if
	  n_features_grid is explicitly given. If not, nothing is added, and RankSelector/
	  ConsensusSelector's own default (n_features=None, i.e. keep every feature) applies
	  uniformly - no implicit restriction is ever introduced by this function.
	- Lasso/ElasticNet: 'select__estimator__C' searched over C_grid.
	  If the user passes --fs-C-grid explicitly, that exact list is used, for either
	  --search mode - an explicit override is honoured as given.
	  Otherwise the default depends on --search:
	    - RandomizedSearchCV (the default): a CONTINUOUS log-uniform distribution over
	      [1e-5, 1e5] (scipy.stats.loguniform), so n_iter draws are spread across the
	      whole range instead of being confined to whichever of a fixed 50-point list
	      happen to get sampled. The old behaviour sampled discretely and uniformly from
	      10.0 ** linspace(-5, 5, 50): with a low --n-iter (as low as 5 in some of our
	      test runs), roughly half of that 50-point list is <=1, which for small-n L1/EN
	      problems collapses coefficients to zero far more often than not (each such
	      configuration fails in SafeSelectFromModel, see below). A continuous
	      distribution doesn't fix the small-n problem by itself, but it means n_iter
	      draws are not wasted repeatedly landing in the same over-regularized region.
	    - GridSearchCV: still the fixed 50-point log-spaced sweep (10.0 ** linspace(-5, 5, 50),
	      same as FS.GridReg's default) - GridSearchCV needs a finite grid, it can't take a
	      continuous distribution.
	  A C value that still zeroes out every coefficient makes SafeSelectFromModel raise
	  FeatureSelectionFailedError: that configuration scores NaN in the inner search (no
	  silent "keep all features" fallback).
	- RFECV_*: nothing to add, RFECV already searches feature count itself.
	- consensus: 'select__n_features' only reaches the ANOVA/MI voters; when
	  consensus_algorithms is given and contains neither, nothing is added (the values
	  would only produce duplicate configurations, wasting --n-iter draws).
	'''

	if fs_algorithm == 'consensus' and consensus_algorithms is not None and \
			not any(a in _N_FEATURES_VOTERS for a in consensus_algorithms):
		return {}

	if fs_algorithm in ('ANOVA', 'MI', 'consensus') and n_features_grid is not None:
		return {'select__n_features': n_features_grid}
	elif fs_algorithm in ('Lasso', 'ElasticNet'):
		if C_grid is not None:
			return {'select__estimator__C': C_grid}
		elif search == 'RandomizedSearchCV':
			from scipy.stats import loguniform
			return {'select__estimator__C': loguniform(1e-5, 1e5)}
		else:
			return {'select__estimator__C': list(10.0 ** np.linspace(-5, 5, 50))}
	else:
		return {}


# ---------------------------------------------------------------------------
# 8. Diagnostic plots for the winning pipeline's feature-selection step
# ---------------------------------------------------------------------------

def plot_selected_features(select_step, feature_names, outdir, metric='f1', fs_algorithm=None):

	'''
	Save a diagnostic plot for the fitted 'select' step of a winning pipeline,
	appropriate to its type - the equivalent of FS.py's per-algorithm plots
	(ANOVASelector/MISelector's bar charts, PlotRFECV, plot_coefficients,
	plot_cluster_features), but for the single selected pipeline rather than
	every candidate explored. Never raises - a plotting failure is logged and
	skipped, it must never abort the run.

	fs_algorithm ('Lasso' or 'ElasticNet', from the caller's candidate.fs_algorithm)
	disambiguates the output filename for the SelectFromModel branch below: Lasso and
	ElasticNet both go through the SAME wrapper class (SafeSelectFromModel - only the
	LogisticRegression's penalty differs, l1 vs elasticnet), so isinstance() alone
	cannot tell which one produced a given select_step. Without fs_algorithm, the
	filename falls back to the old generic name covering both.
	'''

	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt

	os.makedirs(outdir, exist_ok=True)
	feature_names = np.asarray(feature_names)

	try:

		if isinstance(select_step, RankSelector) and hasattr(select_step, 'scores_'):

			order = np.argsort(select_step.scores_)[::-1]
			colors = ['#2a6f97' if select_step.support_[i] else '#c9c9c9' for i in order]

			plt.figure(figsize=(max(8, len(order) * 0.15), 6))
			plt.bar(range(len(order)), select_step.scores_[order], color=colors)
			plt.xticks(range(len(order)), feature_names[order], rotation=90, fontsize=6)
			plt.ylabel(f'{select_step.score_func.upper()} score')
			plt.title(f'{select_step.score_func.upper()} feature ranking (blue = selected, n={select_step.support_.sum()}/{len(order)})')
			plt.tight_layout()
			plt.savefig(os.path.join(outdir, f'{select_step.score_func}_ranking.pdf'))
			plt.clf()
			plt.close('all')

		elif isinstance(select_step, RFECV):

			# NOTE: FS.PlotRFECV does pd.DataFrame(RFECV_fit.cv_results_) directly, which
			# breaks on current scikit-learn versions because cv_results_ now also
			# contains 2D per-split ranking/support arrays alongside the 1D score arrays
			# (mixed dimensionality is not valid for a single DataFrame constructor call).
			# This is a pre-existing issue in FS.py itself, not something introduced here -
			# FS.RFECV_ standalone likely hits the same error on the same scikit-learn
			# version. Rather than touch FS.py, this plots directly from the 1D fields only.
			cv_results = select_step.cv_results_
			n_features_arr = np.asarray(cv_results['n_features'])
			mean_scores = np.asarray(cv_results['mean_test_score'])
			std_scores = np.asarray(cv_results['std_test_score'])

			plt.figure(figsize=(8, 5))
			plt.errorbar(n_features_arr, mean_scores, yerr=std_scores, marker='o')
			plt.axvline(select_step.n_features_, color='red', linestyle='--',
						label=f'selected: {select_step.n_features_} feature(s)')
			plt.xlabel('Number of features')
			plt.ylabel(f'Mean inner CV {metric} score')
			plt.title('RFECV: score vs number of features')
			plt.legend()
			plt.tight_layout()
			plt.savefig(os.path.join(outdir, 'rfecv_scores.pdf'))
			plt.clf()
			plt.close('all')

		elif isinstance(select_step, SelectFromModel):

			support = select_step.get_support()
			base_est = select_step.estimator_
			coefs = np.asarray(base_est.coef_).ravel()

			nonzero_idx = np.where(support)[0]

			if len(nonzero_idx) > 0:

				filename = {'Lasso': 'lasso_coefficients.pdf',
							'ElasticNet': 'elasticnet_coefficients.pdf'}.get(fs_algorithm,
																			  'lasso_elasticnet_coefficients.pdf')
				title_label = fs_algorithm if fs_algorithm in ('Lasso', 'ElasticNet') else 'Lasso/ElasticNet'

				order = nonzero_idx[np.argsort(np.abs(coefs[nonzero_idx]))[::-1]]
				plt.figure(figsize=(9, max(4, len(order) * 0.25)))
				plt.barh(range(len(order)), coefs[order])
				plt.yticks(range(len(order)), feature_names[order], fontsize=7)
				plt.xlabel('Coefficient')
				plt.title(f'{title_label}: non-zero coefficients (n={len(order)}/{len(feature_names)})')
				plt.tight_layout()
				plt.savefig(os.path.join(outdir, filename))
				plt.clf()
				plt.close('all')

			else:

				warn(f'plot_selected_features: no non-zero coefficients to plot for this '
					 f'{fs_algorithm or "Lasso/ElasticNet"} selector')

		elif isinstance(select_step, AgglomerativeSelector):

			support = select_step.support_
			n_clusters = getattr(select_step, 'n_clusters_', None)
			cohens_d_by_cluster = getattr(select_step, 'cohens_d_by_cluster_', {})

			if cohens_d_by_cluster:

				top_by_cluster = {cid: np.argsort(d)[::-1][:15] for cid, d in cohens_d_by_cluster.items()}
				# Panel height = bars + room for the vertical tick labels: radiomics feature
				# names are long (40-60 characters), and with a fixed 3 inches per panel the
				# rotated labels ran into the panel below. ~0.6 em per character at fontsize 6.
				longest = max((len(str(feature_names[i])) for idx in top_by_cluster.values() for i in idx), default=10)
				panel_height = 2.5 + longest * 6 * 0.6 / 72
				fig_height = panel_height * len(cohens_d_by_cluster) + 0.6
				fig, axes = plt.subplots(len(cohens_d_by_cluster), 1, figsize=(9, fig_height), squeeze=False)

				for ax_i, (cluster_id, cohens_d) in enumerate(cohens_d_by_cluster.items()):

					top_idx = top_by_cluster[cluster_id]
					ax = axes[ax_i][0]
					colors = ['#2a6f97' if support[i] else '#c9c9c9' for i in top_idx]
					ax.bar(range(len(top_idx)), cohens_d[top_idx], color=colors)
					ax.set_xticks(range(len(top_idx)))
					ax.set_xticklabels(feature_names[top_idx], rotation=90, fontsize=6)
					ax.set_ylabel("Cohen's d")
					ax.set_title(f'Cluster {cluster_id}')

				# suptitle and the space reserved for it fixed in inches (figure fractions shrink as the figure grows)
				plt.suptitle(f'Agglomerative clustering: {n_clusters} cluster(s), {support.sum()}/{len(support)} features selected',
							 y=1 - 0.15 / fig_height, va='top')
				plt.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig_height))
				plt.savefig(os.path.join(outdir, 'agglomerative_clusters.pdf'))
				plt.clf()
				plt.close('all')

		elif isinstance(select_step, ConsensusSelector):

			votes = getattr(select_step, 'votes_', None)
			support = select_step.support_

			if votes is not None:

				order = np.argsort(votes)[::-1]
				colors = ['#2a6f97' if support[i] else '#c9c9c9' for i in order]

				plt.figure(figsize=(max(8, len(order) * 0.15), 6))
				plt.bar(range(len(order)), votes[order], color=colors)
				plt.xticks(range(len(order)), feature_names[order], rotation=90, fontsize=6)
				plt.axhline(select_step.min_support_used_, color='red', linestyle='--',
							label=f'min_support = {select_step.min_support_used_}')
				plt.ylabel(f'Algorithms agreeing (of {len(select_step.algorithms)})')
				plt.title(f'Consensus votes (n={support.sum()}/{len(order)} features selected)')
				plt.legend()
				plt.tight_layout()
				plt.savefig(os.path.join(outdir, 'consensus_votes.pdf'))
				plt.clf()
				plt.close('all')

		else:

			warn(f'plot_selected_features: no diagnostic plot implemented for selector type {type(select_step).__name__}')

	except Exception as e:

		warn(f'plot_selected_features: failed to produce a plot ({type(select_step).__name__}): {e}')


def export_selected_features_tsv(select_step, feature_names, path):

	'''
	Write the winning pipeline's selected-feature list to a TSV, the fold-safe
	equivalent of FS.py's FS.results.tsv (here for a single selector, not a
	multi-algorithm rank matrix, since only one algorithm - possibly consensus -
	is behind the winning pipeline). Columns: feature, selected, plus whatever
	per-feature score the selector type exposes (rank score, vote count,
	coefficient, or Cohen's d, when available).
	'''

	feature_names = np.asarray(feature_names)
	support = select_step.get_support() if hasattr(select_step, 'get_support') else select_step.support_

	df = pd.DataFrame({'feature': feature_names, 'selected': support})

	try:

		if isinstance(select_step, RankSelector) and hasattr(select_step, 'scores_'):
			df[f'{select_step.score_func}_score'] = select_step.scores_

		elif isinstance(select_step, RFECV):
			df['rfecv_ranking'] = select_step.ranking_

		elif isinstance(select_step, SelectFromModel):
			df['coefficient'] = np.asarray(select_step.estimator_.coef_).ravel()

		elif isinstance(select_step, ConsensusSelector) and hasattr(select_step, 'votes_'):
			df['votes'] = select_step.votes_

	except Exception as e:

		warn(f'export_selected_features_tsv: could not attach a per-feature score column: {e}')

	df = df.sort_values('selected', ascending=False)
	df.to_csv(path, sep='\t', index=False)


def plot_final_result(y_true, y_pred_binary, ensemble_pred, outdir, label='result'):

	'''
	Confusion matrix + prediction-probability-by-class histogram for the final,
	already-selected result. ROC/PR/score-distribution/model-composition are covered
	by TSVEnsemble.plot_ensemble_analysis (called separately, see run_nested_cv) -
	this covers what that function does not.
	'''

	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt
	import seaborn as sns
	from sklearn.metrics import confusion_matrix

	os.makedirs(outdir, exist_ok=True)

	try:

		plt.figure(figsize=(5, 4))
		sns.heatmap(confusion_matrix(y_true, y_pred_binary), annot=True, fmt='d', cmap='Blues')
		plt.xlabel('Predicted')
		plt.ylabel('True')
		plt.title(f'Confusion matrix ({label})')
		plt.tight_layout()
		plt.savefig(os.path.join(outdir, 'confusion_matrix.pdf'))
		plt.clf()
		plt.close('all')

	except Exception as e:

		warn(f'plot_final_result: failed to produce the confusion matrix: {e}')

	try:

		y_true_arr = np.asarray(y_true)
		ensemble_pred = np.asarray(ensemble_pred)

		plt.figure(figsize=(6, 4))
		plt.hist(ensemble_pred[y_true_arr == 0], bins=20, alpha=0.6, label='True negative class', color='#c9c9c9')
		plt.hist(ensemble_pred[y_true_arr == 1], bins=20, alpha=0.6, label='True positive class', color='#2a6f97')
		plt.axvline(0.5, color='red', linestyle='--', label='Decision threshold')
		plt.xlabel('Predicted probability')
		plt.ylabel('Count')
		plt.title(f'Predicted probability by true class ({label})')
		plt.legend()
		plt.tight_layout()
		plt.savefig(os.path.join(outdir, 'probability_by_class.pdf'))
		plt.clf()
		plt.close('all')

	except Exception as e:

		warn(f'plot_final_result: failed to produce the probability-by-class plot: {e}')


def _clinical_metrics_from_predictions(y_true, y_pred_proba, threshold=0.5):

	'''
	One evaluation of the full clinical metric battery on a single (y_true, y_pred_proba)
	pair - either the pooled point estimate, or one bootstrap resample (see
	bootstrap_clinical_metrics). Metrics that need both classes present (roc_auc, pr_auc,
	calibration slope/intercept) come back as NaN if this particular sample happens to be
	single-class - expected occasionally on small-n bootstrap resamples, not an error.
	'''

	from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
								  confusion_matrix, brier_score_loss, log_loss, precision_recall_curve, auc)

	y_true = np.asarray(y_true)
	y_pred_proba = np.asarray(y_pred_proba)
	y_pred_binary = (y_pred_proba >= threshold).astype(int)

	out = {}

	out['accuracy'] = accuracy_score(y_true, y_pred_binary)
	out['sensitivity'] = recall_score(y_true, y_pred_binary, zero_division=0)
	out['PPV'] = precision_score(y_true, y_pred_binary, zero_division=0)
	out['F1'] = f1_score(y_true, y_pred_binary, zero_division=0)

	tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
	out['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else np.nan
	out['NPV'] = tn / (tn + fn) if (tn + fn) > 0 else np.nan

	# Balanced accuracy = mean of sensitivity and specificity at the same threshold.
	# Reported because it can be the inner ranking metric (--metric balanced_accuracy):
	# the selection criterion should be visible in the output it produced. NaN when this
	# sample (e.g. one bootstrap resample) contains a single class.
	if (tp + fn) > 0 and (tn + fp) > 0:
		out['balanced_accuracy'] = 0.5 * (tp / (tp + fn) + tn / (tn + fp))
	else:
		out['balanced_accuracy'] = np.nan

	out['brier_score'] = brier_score_loss(y_true, y_pred_proba)
	out['log_loss'] = log_loss(y_true, y_pred_proba, labels=[0, 1])

	if len(np.unique(y_true)) < 2:

		out['roc_auc'] = np.nan
		out['pr_auc'] = np.nan
		out['calibration_slope'] = np.nan
		out['calibration_intercept'] = np.nan

		return out

	out['roc_auc'] = roc_auc_score(y_true, y_pred_proba)

	precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
	out['pr_auc'] = auc(recall, precision)

	# Calibration slope/intercept: single-step logistic regression of y_true on
	# logit(y_pred_proba), read off as (intercept, slope). This is the pragmatic
	# one-fit version, not the two-step "intercept-in-the-large at slope=1" method
	# (which needs an offset term - statsmodels, not a PYRAMID dependency). Ideal
	# values are slope=1, intercept=0. C=1e6 is a large-but-finite regularization
	# strength standing in for "effectively unregularized" without relying on a
	# penalty=None/'none' spelling that differs across scikit-learn versions.
	try:

		eps = 1e-6
		p_clipped = np.clip(y_pred_proba, eps, 1 - eps)
		logit_p = np.log(p_clipped / (1 - p_clipped)).reshape(-1, 1)
		cal_model = LogisticRegression(C=1e6, solver='lbfgs')
		cal_model.fit(logit_p, y_true)
		out['calibration_slope'] = cal_model.coef_[0][0]
		out['calibration_intercept'] = cal_model.intercept_[0]

	except Exception:

		out['calibration_slope'] = np.nan
		out['calibration_intercept'] = np.nan

	return out


def bootstrap_clinical_metrics(y_true, y_pred_proba, n_bootstrap=2000, seed=None, threshold=0.5):

	'''
	Patient-level bootstrap. y_true/y_pred_proba MUST already be one row per patient
	(see pool_and_summarize_predictions) - repeated outer CV gives each patient one
	prediction per repeat, and resampling those directly would resample repeat-
	occurrences rather than patients, understating the true patient-sampling
	uncertainty.

	point_estimate = the metric battery computed once on the full pooled data.
	ci_lower_95/ci_upper_95 = 2.5th/97.5th percentile of the same battery recomputed
	on n_bootstrap patient-level resamples (with replacement, same size as input).
	Each metric's NaNs (from occasional single-class resamples) are dropped before
	taking that metric's own percentiles, so one metric's occasional failure doesn't
	narrow/widen another metric's CI.
	'''

	y_true = np.asarray(y_true)
	y_pred_proba = np.asarray(y_pred_proba)
	n = len(y_true)

	point_estimate = _clinical_metrics_from_predictions(y_true, y_pred_proba, threshold=threshold)

	rng = np.random.RandomState(seed)
	boot_values = {k: [] for k in point_estimate}

	for _ in range(n_bootstrap):

		idx = rng.randint(0, n, size=n)
		vals = _clinical_metrics_from_predictions(y_true[idx], y_pred_proba[idx], threshold=threshold)

		for k, v in vals.items():
			boot_values[k].append(v)

	rows = []

	for k, point in point_estimate.items():

		arr = np.array(boot_values[k], dtype=float)
		arr = arr[~np.isnan(arr)]

		if len(arr) >= max(10, int(n_bootstrap * 0.1)):
			ci_lo, ci_hi = np.percentile(arr, [2.5, 97.5])
		else:
			ci_lo, ci_hi = np.nan, np.nan

		rows.append({'metric': k, 'point_estimate': point, 'ci_lower_95': ci_lo, 'ci_upper_95': ci_hi,
					 'n_bootstrap_valid': len(arr)})

	return pd.DataFrame(rows)


def pool_and_summarize_predictions(prediction_rows, n_bootstrap=2000, seed=None, threshold=0.5):

	'''
	prediction_rows: list of {'ptid', 'outer_fold', 'y_true', 'y_pred_proba'} accumulated
	across every outer fold for one selection criterion (see run_nested_cv). In repeated
	outer CV a patient appears once per repeat, each time with a different y_pred_proba
	(different training fold); those are averaged to ONE row per patient here, before
	bootstrapping, so each patient resamples as a single independent unit. In fixed
	--validation mode there is already exactly one prediction per patient, so this
	averaging step is a no-op.

	Returns (summary_df, pooled_per_patient_df) - the latter is what plot_calibration_curve
	should be called on.
	'''

	df = pd.DataFrame(prediction_rows)

	pooled = df.groupby('ptid').agg(y_true=('y_true', 'first'), y_pred_proba=('y_pred_proba', 'mean'),
									 n_predictions=('y_pred_proba', 'size')).reset_index()

	summary_df = bootstrap_clinical_metrics(pooled['y_true'].values, pooled['y_pred_proba'].values,
											 n_bootstrap=n_bootstrap, seed=seed, threshold=threshold)

	return summary_df, pooled


def plot_calibration_curve(y_true, y_pred_proba, outdir, label='result', n_bins=10):

	'''Reliability diagram on pooled, one-row-per-patient predictions (see pool_and_summarize_predictions).'''

	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt
	from sklearn.calibration import calibration_curve

	os.makedirs(outdir, exist_ok=True)

	try:

		n_bins_eff = max(2, min(n_bins, len(np.unique(y_pred_proba)) // 2))
		frac_pos, mean_pred = calibration_curve(y_true, y_pred_proba, n_bins=n_bins_eff, strategy='quantile')

		plt.figure(figsize=(5, 5))
		plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
		plt.plot(mean_pred, frac_pos, marker='o', color='#2a6f97', label='Observed')
		plt.xlabel('Mean predicted probability')
		plt.ylabel('Observed frequency')
		plt.title(f'Calibration curve ({label})')
		plt.legend()
		plt.tight_layout()
		plt.savefig(os.path.join(outdir, 'calibration_curve.pdf'))
		plt.clf()
		plt.close('all')

	except Exception as e:

		warn(f'plot_calibration_curve failed for {label}: {e}')


def _compute_threshold(y_train, train_pred_proba, method='fixed', cost_ratio=1.0):

	'''
	All four methods use ONLY the outer-training set (y_train/train_pred_proba - the
	ensemble's own in-sample predictions on X_outer_train, see run_nested_cv) - never
	y_outer_test/X_validation. No leakage from the evaluation set, by construction: none
	of these methods so much as look at the labels or predictions of the set being
	evaluated.

	- 'fixed': always 0.5, ignores y_train/train_pred_proba entirely.
	- 'prevalence': the training set's positive-class proportion. Adapts only to class
	  balance, not to how well the model discriminates - if the model's own probabilities
	  don't separate the classes (e.g. near-constant predictions), this alone won't fix
	  that.
	- 'youden': the point on the ROC curve (built from IN-SAMPLE predictions on
	  X_outer_train - see note below) maximising sensitivity + specificity - 1.
	- 'clinical-cost': 1 / (1 + cost_ratio), the standard Bayes-optimal cutoff for
	  well-calibrated probabilities when a false negative costs `cost_ratio` times as
	  much as a false positive (Elkan's formula). Ignores train_pred_proba entirely -
	  it's a closed-form function of cost_ratio alone, so this is by far the cheapest of
	  the three data-dependent-looking methods, and the easiest to justify: it is
	  declared, not fit to any data, so there's nothing to overfit.

	NOTE on 'youden': train_pred_proba is the ensemble's prediction on X_outer_train from
	its ALREADY-FITTED constituent pipelines (in-sample, not a fresh cross_val_predict).
	This is a deliberate cost/rigour trade-off: a fully out-of-fold estimate would need a
	dedicated cross_val_predict per selected model, refitting every one of them again -
	for a criterion like top10 (often hundreds of models) that would add a large runtime
	cost.
	In-sample predictions are optimistic (some overfitting risk in the threshold itself),
	but remain entirely leakage-free with respect to y_outer_test/X_validation, and cost
	only cheap inference (predict_proba on already-fitted models), not refitting.
	'''

	y_train = np.asarray(y_train)

	if method == 'fixed':
		return 0.5

	elif method == 'prevalence':
		return float(np.mean(y_train))

	elif method == 'youden':

		if len(np.unique(y_train)) < 2:
			warn("threshold_selection='youden' needs both classes in the training set - "
				 "falling back to 0.5 for this fold")
			return 0.5

		from sklearn.metrics import roc_curve
		fpr, tpr, thresholds = roc_curve(y_train, np.asarray(train_pred_proba))
		j = tpr - fpr

		return float(thresholds[np.argmax(j)])

	elif method == 'clinical-cost':
		return 1.0 / (1.0 + cost_ratio)

	else:
		warn(f"Unknown threshold_selection '{method}' - falling back to 0.5")
		return 0.5


def _calibrate_probabilities(y_train, train_pred_proba, pred_proba_to_calibrate):

	'''
	Platt-style recalibration: fits a 1D logistic regression of y_train on
	logit(train_pred_proba) (the SAME pragmatic single-fit approach as
	calibration_slope/calibration_intercept in _clinical_metrics_from_predictions - see
	there for why not statsmodels), then applies that fitted mapping to
	pred_proba_to_calibrate. Both train_pred_proba and pred_proba_to_calibrate are
	in-sample ensemble predictions on X_outer_train (see run_nested_cv/_compute_threshold's
	docstring for why in-sample rather than a fresh cross_val_predict) - fit is entirely
	training-side, leakage-free regardless of what pred_proba_to_calibrate is evaluated on.

	Falls back to returning pred_proba_to_calibrate UNCHANGED (with a warning) if the fit
	fails for any reason (e.g. single-class y_train) - calibration is a refinement, its
	failure should never abort a fold.
	'''

	y_train = np.asarray(y_train)

	if len(np.unique(y_train)) < 2:
		warn("calibrate_probabilities requested but the training set has a single class - "
			 "returning the uncalibrated probabilities for this fold")
		return np.asarray(pred_proba_to_calibrate)

	try:

		eps = 1e-6

		p_train_clipped = np.clip(train_pred_proba, eps, 1 - eps)
		logit_train = np.log(p_train_clipped / (1 - p_train_clipped)).reshape(-1, 1)

		cal_model = LogisticRegression(C=1e6, solver='lbfgs')
		cal_model.fit(logit_train, y_train)

		p_target_clipped = np.clip(pred_proba_to_calibrate, eps, 1 - eps)
		logit_target = np.log(p_target_clipped / (1 - p_target_clipped)).reshape(-1, 1)

		return cal_model.predict_proba(logit_target)[:, 1]

	except Exception as e:

		warn(f'calibrate_probabilities: recalibration fit failed ({e}) - returning the '
			 f'uncalibrated probabilities for this fold')
		return np.asarray(pred_proba_to_calibrate)


def _run_full_fs_sweep(X_train, y_train, algorithms, outdir, seed, threads, metric, inner_cv):

	'''
	Opt-in (--full-fs-sweep, expensive, off by default): reruns the ORIGINAL standalone FS
	rank-threshold sweep (FS.AlgorithmMapper + FS.FindNfeatures, unmodified - not a
	reimplementation) on this fold's training data, for the winning consensus
	pipeline's underlying algorithms. As a side effect this also reproduces FS.py's
	full per-algorithm plot set (ANOVA/MI top plots, RFECV curves, Lasso/ElasticNet
	coefficient paths, etc.) exactly as documented for standalone FS, since it
	calls the same functions. A full multi-algorithm ranking + parameter sweep per
	fold is expensive - this is why it is not run by default.
	'''

	from sklearn.model_selection import RepeatedStratifiedKFold
	from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
	from sklearn.linear_model import LogisticRegression, Perceptron
	from sklearn.svm import SVC
	from sklearn.tree import DecisionTreeClassifier
	from sklearn.neighbors import KNeighborsClassifier
	from sklearn.naive_bayes import GaussianNB
	from ..FS.FS import AlgorithmMapper, FindNfeatures

	os.makedirs(outdir, exist_ok=True)
	cv = RepeatedStratifiedKFold(n_splits=inner_cv, random_state=seed)

	ML_algorithm = [
		RandomForestClassifier(random_state=seed),
		LogisticRegression(penalty='l2', random_state=seed),
		LogisticRegression(solver='saga', l1_ratio=0.5, penalty='elasticnet', random_state=seed),
		LogisticRegression(penalty='l1', solver='liblinear', random_state=seed),
		SVC(kernel='linear', max_iter=100, random_state=seed),
		SVC(kernel='rbf', max_iter=100, random_state=seed),
		SVC(kernel='sigmoid', max_iter=100, random_state=seed),
		GaussianNB(),
		KNeighborsClassifier(n_neighbors=3),
		DecisionTreeClassifier(random_state=seed),
		Perceptron(random_state=seed),
		GradientBoostingClassifier(random_state=seed),
	]
	indexes = ['RandomForestClassifier', 'LogisticRegression_l2', 'LogisticRegression_elasticnet',
			   'LogisticRegression_l1', 'SVC_linear', 'SVC_rbf', 'SVC_sigmoid', 'GaussianNB',
			   'KNeighborsClassifier', 'DecisionTreeClassifier', 'Perceptron', 'GradientBoost']
	estimators = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

	# Some algorithms (e.g. RFECV_*) may fail here on current scikit-learn versions due
	# to the same FS.PlotRFECV mixed-dimensionality issue noted in plot_selected_features -
	# a pre-existing FS.py issue, not introduced by this function. AlgorithmMapper has no
	# per-algorithm error handling of its own, so such a failure aborts the sweep entirely;
	# the caller (run_nested_cv) catches and logs this rather than aborting the whole run.
	algorithm_mapper = AlgorithmMapper(algorithms, X_train, y_train, outdir, seed, threads, metric, cv)
	FS_rank = pd.concat(algorithm_mapper.algorithm_dict.values(), axis=1).filter(like='rank_')

	FindNfeatures(X_train, y_train, FS_rank, max_n_features=X_train.shape[1],
				  max_suppAlg=len(algorithms), max_rank=20, threshold=0.0,
				  outdir=outdir, threads=threads, metric=metric, cv=cv,
				  indexes=indexes, estimators=estimators, ML_algorithm=ML_algorithm)

	log(f'full_fs_sweep: wrote sweep outputs to {outdir}')


# ---------------------------------------------------------------------------
# 9. Selection criteria (computed on INNER scores only)
# ---------------------------------------------------------------------------

# How to resolve a tie that straddles the top-k cutoff (several candidates with exactly
# the same inner score, only some of which fit in the top-k). Without an explicit rule,
# Python's stable sort would keep the candidate-enumeration order (transformation, then
# sampler, then FS, then classifier), so earlier transformations in the grid would win ties.
#   'stability'   - keep the size fixed at ceil(fraction * n); among tied candidates,
#                   prefer the lower standard deviation of the inner-fold scores, then
#                   the label (alphabetical) for full determinism.
#   'include-all' - include every candidate tied at the cutoff score (ensemble may be
#                   larger than ceil(fraction * n)).
TOP_K_TIE_POLICY = 'stability'


def select_top_fraction(scored_candidates, fraction, candidate_scores_by_fold=None, tie_policy=None):

	'''scored_candidates: list of (label, inner_score, ...). Returns the top `fraction`
	(e.g. 0.01 for top1%), always at least 1 candidate. Ties at the cutoff are resolved
	according to tie_policy (default TOP_K_TIE_POLICY, see above) and always logged.'''

	tie_policy = tie_policy or TOP_K_TIE_POLICY
	n = max(1, int(np.ceil(len(scored_candidates) * fraction)))

	def _sd(label):
		if candidate_scores_by_fold is None or label not in candidate_scores_by_fold:
			return np.inf
		s = np.asarray(candidate_scores_by_fold[label], dtype=float)
		return float(np.std(s, ddof=1)) if len(s) > 1 else np.inf

	ranked = sorted(scored_candidates, key=lambda c: (-c[1], _sd(c[0]), str(c[0])))

	if n >= len(ranked):
		return ranked

	cutoff = ranked[n - 1][1]
	tied_total = sum(1 for c in ranked if np.isclose(c[1], cutoff, rtol=0, atol=1e-12))
	tied_in = sum(1 for c in ranked[:n] if np.isclose(c[1], cutoff, rtol=0, atol=1e-12))

	if tied_total > tied_in:

		if tie_policy == 'include-all':
			n = n + (tied_total - tied_in)
			warn(f'top {fraction:.0%}: {tied_total} candidates tied at the cutoff score {cutoff:.6f}; '
				 f'all included (tie policy "include-all") - {n} model(s) selected')
		else:
			warn(f'top {fraction:.0%}: {tied_total} candidates tied at the cutoff score {cutoff:.6f}; '
				 f'{tied_in} included by tie-break (lower inner-fold SD, then label), '
				 f'{tied_total - tied_in} left out')

	return ranked[:n]


# Classifier complexity classes for the one-SE rule's notion of "simplest". With the
# number of selected features alone, a RandomForest or GradientBoost on 1-2 features
# would count as the simplest model in the band. Lower = simpler; the order is declared,
# not fit.
CLASSIFIER_COMPLEXITY = {
	'LogisticRegression_l1': 1, 'LogisticRegression_l2': 1, 'LogisticRegression_elasticnet': 1,
	'Perceptron_l1': 1, 'Perceptron_l2': 1, 'Perceptron_elasticnet': 1,
	'SupportVectorMachine_linear': 1, 'GaussianNB': 1,
	'KNeighborsClassifier': 2, 'DecisionTreeClassifier': 2,
	'SupportVectorMachine': 3, 'SupportVectorMachine_rbf': 3, 'SupportVectorMachine_sigmoid': 3,
	'SupportVectorMachine_mixed': 3,
	'RandomForestClassifier': 4, 'GradientBoost': 4,
}
_UNKNOWN_COMPLEXITY = 5


ONE_SE_SIMPLICITY = ('complexity', 'features')


def select_one_se(scored_candidates, candidate_scores_by_fold=None, n_features_by_label=None, is_usable=None,
				  classifier_by_label=None, band_out=None, simplicity='complexity'):

	'''
	One-standard-error rule (Breiman/CART): among all candidates within one standard
	error of the best inner score, return the SINGLE simplest one - not an ensemble of
	the whole band.

	Standard error: the standard one-SE rule's sd/sqrt(J) of the best candidate's J
	per-inner-fold scores (Hastie, Tibshirani & Friedman). A Nadeau-Bengio-corrected SE
	is not used: it widens the band to a large share of the pool (hundreds of candidates),
	turning the rule into "pick a 1-2 feature model from the top ~10%".

	Simplicity, chosen by `simplicity`:
	  - 'complexity' (default): classifier complexity class first (CLASSIFIER_COMPLEXITY),
	    then number of selected features, then the higher inner score, then the label
	    (deterministic);
	  - 'features': number of selected features, then the higher inner score, then the
	    label - the complexity class is not used.
	The band itself (best score - SE) is the same for both.

	band_out: optional list; the (label, score) tuples of the whole band are appended to
	it, so the caller can export the band's validation predictions (descriptive only).

	Returns a list containing exactly one (label, score) tuple, to keep the same return
	shape as select_top_fraction. The choice is logged (band, SE, selected pipeline).
	'''

	ranked = sorted(scored_candidates, key=lambda c: c[1], reverse=True)
	best_label, best_score = ranked[0][0], ranked[0][1]

	if candidate_scores_by_fold is not None and best_label in candidate_scores_by_fold:

		best_scores = np.asarray(candidate_scores_by_fold[best_label], dtype=float)
		J = len(best_scores)

		if J > 1:
			se = best_scores.std(ddof=1) / np.sqrt(J)
			se_kind = f'sd/sqrt(J), J={J} inner folds'
		else:
			se, se_kind = 0.0, 'single fold'

	else:

		all_scores = np.array([c[1] for c in scored_candidates])
		se = all_scores.std(ddof=1) / np.sqrt(len(all_scores)) if len(all_scores) > 1 else 0.0
		se_kind = 'across the candidate pool (per-fold scores unavailable)'

	threshold = best_score - se
	within_band = [c for c in ranked if c[1] >= threshold]

	if band_out is not None:
		band_out.extend(within_band)

	if simplicity not in ONE_SE_SIMPLICITY:
		raise ValueError(f'select_one_se: unknown simplicity "{simplicity}" (allowed: {ONE_SE_SIMPLICITY})')

	def _complexity(lbl):
		if classifier_by_label is None or simplicity == 'features':
			return 0
		return CLASSIFIER_COMPLEXITY.get(classifier_by_label.get(lbl), _UNKNOWN_COMPLEXITY)

	if n_features_by_label is None:

		warn('select_one_se: n_features_by_label not provided, cannot assess simplicity - '
			 'returning the best-scoring candidate within the one-SE band instead of the simplest one')
		ordered = list(within_band)

	else:

		ordered = sorted(within_band, key=lambda c: (_complexity(c[0]), n_features_by_label.get(c[0], np.inf),
													 -c[1], str(c[0])))

	def _report(c):
		log(f'one-se ({simplicity}): best inner score {best_score:.4f} ({best_label}), SE {se:.4f} ({se_kind}), '
			f'band >= {threshold:.4f}: {len(within_band)} candidate(s); selected {c[0]} '
			f'(score {c[1]:.4f}, complexity class {_complexity(c[0])}, '
			f'{n_features_by_label.get(c[0], "?") if n_features_by_label else "?"} feature(s))')

	if is_usable is None:
		_report(ordered[0])
		return [ordered[0]]

	# Walk the band from the simplest candidate on and return the first one that can
	# actually produce probabilities. is_usable must check this on the TRAINING data
	# only (see run_nested_cv): skipping a candidate because it failed on the test or
	# validation set would let that set influence which model is selected.
	skipped = []

	for c in ordered:

		ok, reason = is_usable(c[0])

		if ok:

			if skipped:
				warn(f'select_one_se: {len(skipped)} simpler candidate(s) in the one-SE band skipped because they '
					 f'cannot produce probabilities on the training set ({"; ".join(skipped[:3])}'
					 f'{" ..." if len(skipped) > 3 else ""}) - selected {c[0]}')
			_report(c)
			return [c]

		skipped.append(f'{c[0]}: {reason}')

	warn(f'select_one_se: none of the {len(ordered)} candidate(s) in the one-SE band can produce probabilities '
		 f'on the training set - no model selected for this fold')

	return []


SELECTION_CRITERIA = {
	'top1':  lambda cands, **kw: select_top_fraction(cands, 0.01, kw.get('candidate_scores_by_fold')),
	'top5':  lambda cands, **kw: select_top_fraction(cands, 0.05, kw.get('candidate_scores_by_fold')),
	'top10': lambda cands, **kw: select_top_fraction(cands, 0.10, kw.get('candidate_scores_by_fold')),
	'one-se': lambda cands, **kw: select_one_se(cands, kw.get('candidate_scores_by_fold'), kw.get('n_features_by_label'),
											  kw.get('is_usable'), kw.get('classifier_by_label'),
											  kw.get('band_out'), kw.get('one_se_simplicity', 'complexity')),
	# PILOT only: the pool holds a single pre-specified pipeline, which is therefore the one
	# evaluated (no selection among models). Not offered by NESTOR.
	'prespecified': lambda cands, **kw: select_top_fraction(cands, 0.0, kw.get('candidate_scores_by_fold')),
}


def _estimator_converged(est):

	'''
	True/False if `est` is a fitted iterative estimator whose convergence can be read
	from its attributes, None otherwise (trees, ensembles, NB, KNN: nothing to converge).
	Read from the fitted estimator rather than from ConvergenceWarning: the searches run
	in worker processes, whose warnings never reach the main process (and every warning
	is silenced anyway unless --verbose).
	'''

	if isinstance(est, (LogisticRegression, Perceptron)):
		n_iter = np.max(np.atleast_1d(getattr(est, 'n_iter_', 0)))
		return bool(n_iter < est.max_iter)

	if isinstance(est, SVC):
		if getattr(est, 'fit_status_', 0) != 0:
			return False
		if est.max_iter is not None and est.max_iter > 0:
			return bool(np.max(np.atleast_1d(getattr(est, 'n_iter_', 0))) < est.max_iter)
		return True

	return None


def convergence_status(fitted_pipeline):

	'''
	Convergence of the final refit of a pipeline: {'clf_converged', 'select_converged'},
	each True / False / None (None = not an iterative estimator, or not inspectable).
	select_converged looks at the estimator inside RFECV / SelectFromModel; consensus
	voters are refit inside the selector and are not inspectable here.
	'''

	steps = getattr(fitted_pipeline, 'named_steps', {})
	out = {'clf_converged': None, 'select_converged': None}

	try:
		out['clf_converged'] = _estimator_converged(steps.get('clf'))
	except Exception:
		pass

	try:
		select = steps.get('select')
		inner = getattr(select, 'estimator_', None)
		if inner is not None:
			out['select_converged'] = _estimator_converged(inner)
	except Exception:
		pass

	return out


def count_selected_features(fitted_pipeline):

	'''
	Extract the number of features kept by a fitted pipeline's 'select' step, used to
	assess simplicity for the one-SE rule. Falls back to np.inf (worst case, i.e. never
	preferred) if the step's selection size cannot be determined.
	'''

	try:

		select_step = fitted_pipeline.named_steps['select']

		if hasattr(select_step, 'n_features_'):          # RFECV
			return int(select_step.n_features_)
		elif hasattr(select_step, 'support_'):            # ANOVASelectorTransformer, MISelectorTransformer, ConsensusSelector, SelectFromModel
			return int(np.sum(select_step.support_)) if hasattr(select_step.support_, 'sum') else int(np.sum(select_step.get_support()))
		elif hasattr(select_step, 'get_support'):
			return int(np.sum(select_step.get_support()))

	except Exception:

		pass

	return np.inf


# ---------------------------------------------------------------------------
# 8. Outer/inner nested-CV loop
# ---------------------------------------------------------------------------

def build_candidate_grid(transformations, samplers, fs_algorithms, fs_consensus=False,
						  fs_consensus_min_support=None, fs_consensus_algorithms=None):

	'''
	Enumerate the (transformation, sampler, fs_algorithm) grid. If fs_consensus is True,
	one additional candidate per (transformation, sampler) pair is appended, using the
	consensus of fs_consensus_algorithms (defaults to fs_algorithms itself if not given
	separately - NESTOR's default behaviour: explore each algorithm individually AND
	their consensus). Passing fs_algorithms=[] with fs_consensus_algorithms set produces
	ONLY the consensus candidate, no individual ones - this is how PILOT builds a single
	pre-specified consensus pipeline without also exploring its components separately.
	'''

	candidates = []
	consensus_pool = fs_consensus_algorithms if fs_consensus_algorithms is not None else list(fs_algorithms)

	for t in transformations:
		for s in samplers:
			for fs in fs_algorithms:
				candidates.append(Candidate(transformation=t, sampler=s, fs_algorithm=fs))

			if fs_consensus:
				candidates.append(Candidate(transformation=t, sampler=s, fs_algorithm='consensus',
											 fs_consensus_algorithms=list(consensus_pool),
											 fs_consensus_min_support=fs_consensus_min_support))

	return candidates


def _warm_up_fit(pipe, fs_params, X, y, train_idx):

	'''
	One warm-up fit of the steps before 'clf' (see run_inner_search), on the inner-CV
	training split train_idx (None = the whole X, i.e. the refit). The classifier is
	replaced by a constant predictor: the cache key of every earlier step does not
	involve the classifier, so this stores exactly the entries the searches will look
	up. Returns (error or None, consensus vote summary or None); never raises.
	'''

	from sklearn.dummy import DummyClassifier
	from sklearn.utils.metaestimators import _safe_split

	pipe = clone(pipe).set_params(**fs_params)
	pipe.set_params(clf=DummyClassifier(strategy='most_frequent'))

	try:

		if train_idx is None:
			X_fit, y_fit = X, y
		else:
			X_fit, y_fit = _safe_split(pipe, X, y, train_idx)

		pipe.fit(X_fit, y_fit)
		select = pipe.named_steps.get('select')

		return None, (select.diagnostics() if isinstance(select, ConsensusSelector) else None)

	except Exception as e:

		return e, getattr(e, 'consensus_diag', None)


def _consensus_diag_row(diag, feature_names, outer_fold, label, stage, split):

	'''One consensus_diagnostics.tsv row from ConsensusSelector.diagnostics().'''

	def names(idx):
		return ','.join(str(feature_names[i]) for i in idx)

	by_alg = diag.get('selected_by_alg', {})

	return {
		'outer_fold': outer_fold, 'candidate': label, 'stage': stage, 'inner_split': split,
		'n_features': diag.get('n_features'), 'n_samples': diag.get('n_samples'),
		'status': 'ok' if diag.get('selected') else 'failed',
		'min_support': diag.get('min_support'), 'n_voters': diag.get('n_voters'),
		'n_effective_voters': diag.get('n_effective'), 'max_votes': diag.get('max_votes'),
		'n_features_at_max_votes': diag.get('n_at_max'), 'n_selected': len(diag.get('selected', [])),
		'failed_voters': ';'.join(diag.get('failed', {})),
		'n_selected_by_voter': ';'.join(f'{a}={len(v)}' for a, v in by_alg.items()),
		'selected_features': names(diag.get('selected', [])),
		'features_by_voter': ' | '.join(f'{a}: {names(v)}' for a, v in by_alg.items()),
		'failed_voter_errors': ' | '.join(f'{a}: {m[:200]}' for a, m in diag.get('failed', {}).items()),
	}


# Failures that are expected on some data (a sampler or a selector that does not apply
# to this fold): reported as [Warning] the first time per (step, algorithm, reason) in the
# run, then only counted (end-of-run summary in run_nested_cv). Any other reason is an
# anomaly and always reported as [Warning].
_EXPECTED_FAILURES = ('fs_not_applicable', 'sampler_not_applicable', 'single_class_after_resampling')


def _first_time(log_state, key):

	if log_state is None:
		return True

	seen = log_state.setdefault('seen', set())

	if key in seen:
		return False

	seen.add(key)
	return True


def _short_line(text, limit=150):

	text = ' '.join(str(text).split())
	return text if len(text) <= limit else text[:limit - 3] + '...'


def _report_candidate_failures(candidate, n_classifiers, failures, log_state):

	'''One log line per candidate for its failed (candidate, classifier) pairs.'''

	if not failures:
		return

	counts = Counter(reason for _, reason, _ in failures)
	reasons = ', '.join(f'{r}={c}' for r, c in counts.items())
	first_msg = re.sub(r'^\[[^\]]*\]\s*', '', failures[0][2])
	line = _short_line(f'[{candidate.label()}] {len(failures)}/{n_classifiers} classifier(s) excluded ({reasons}): {first_msg}')
	anomaly = any(r not in _EXPECTED_FAILURES for r in counts)
	keys = {(('sample', candidate.sampler) if r != 'fs_not_applicable' else ('select', candidate.fs_algorithm)) + (r,)
			for r in counts if r in _EXPECTED_FAILURES}
	new = [k for k in keys if _first_time(log_state, k)]

	if anomaly or new:
		warn(line)
	else:
		log(line)


def run_inner_search(candidate, classifier_names, X_train, y_train, params, search='RandomizedSearchCV',
					  metric='f1', inner_cv=3, inner_repeats=1, seed=None, threads=1, n_iter=20,
					  robust_range=(25.0, 75.0), n_quantiles=100, sampling_strategy='auto', neighbors=5,
					  fs_n_features_grid=None, fs_C_grid=None, fs_features_per_cluster=5,
					  failure_log=None, outer_fold=None, consensus_log=None, log_state=None):

	'''
	For one candidate (transformation x sampler x FS algorithm), run the inner
	hyperparameter search for every classifier family, and return the results for
	each (candidate, classifier) pair that fit successfully. A failure for one
	classifier family (e.g. a sampler that cannot resolve on this fold's class
	balance) is caught, logged, and skipped - it never aborts the other classifiers
	or the outer fold.

	The FS step's own "how many features" decision (select__n_features for ANOVA/MI/
	consensus, select__estimator__C for Lasso/ElasticNet) is included in the same
	param_grid as the classifier's hyperparameters, so it is chosen by the same inner
	CV rather than fixed upfront - see fs_param_grid_keys().

	Returns a list of dicts: {'label', 'candidate', 'classifier', 'inner_score',
	'inner_scores_per_fold', 'fitted_pipeline'}.

	If failure_log (a list) is given, one record per failed (candidate, classifier) pair
	is appended to it, with a classified reason (see _classify_failure) - this is what
	feeds failures.tsv and the effective-search-space summary. Failures raised by the
	sampler itself (SamplerNotApplicableError, SingleClassAfterResamplingError) do not
	depend on the classifier, so the remaining classifiers of the candidate are recorded
	as failed with the same reason and skipped, instead of re-running the same failing
	resampling once per classifier.
	'''

	from sklearn.model_selection import RepeatedStratifiedKFold
	import tempfile
	import shutil
	from joblib import Memory

	cv = RepeatedStratifiedKFold(n_splits=inner_cv, n_repeats=inner_repeats, random_state=seed)

	results = []

	# One cache dir for this whole call (one candidate, all classifier_names, this outer
	# fold's outer_train). Steps before 'clf' (transform/sample/select) are identical
	# across every classifier tried here and, for candidates with no searchable FS
	# hyperparameter (RFECV_*: fs_param_grid_keys adds nothing), across every n_iter
	# param combo too - so they get fit once and reused instead of refit from scratch
	# each time. Torn down unconditionally below so it never accumulates across candidates
	# or outer folds on a shared filesystem.
	cache_dir = tempfile.mkdtemp(prefix='pyramid_pipeline_cache_')
	memory = Memory(location=cache_dir, verbose=0)

	try:

		def _record(clf_name, reason, message):
			if failure_log is not None:
				failure_log.append({
					'outer_fold': outer_fold, 'stage': 'inner_search',
					'label': f'{candidate.label()}__{clf_name}',
					'transformation': candidate.transformation, 'sampling': candidate.sampler,
					'FS': candidate.fs_algorithm, 'ML': clf_name,
					'reason': reason, 'message': str(message)[:300],
				})

		cand_failures = []

		# Warm-up of the steps before 'clf' (transform / sample / select), for the selectors
		# whose fit is expensive (consensus, RFECV_*): every (inner split, FS value) pair, and
		# the refit on the whole outer_train for every FS value, fitted ONCE, in parallel,
		# into this candidate's cache. Without it the same fits were computed inside the
		# first classifier's search (several workers fitting the same split at the same
		# time, the refit alone in the main process) and again for every FS value first
		# sampled by a later classifier. The searches below then only read the cache:
		# same folds, same seeds, same fitted steps, so the results do not change.
		# The FS values come from the same grid the searches sample from; a continuous
		# distribution (Lasso/ElasticNet without --fs-C-grid) is never warmed up.
		fs_grid = fs_param_grid_keys(candidate.fs_algorithm, fs_n_features_grid, fs_C_grid, search=search,
								 consensus_algorithms=candidate.fs_consensus_algorithms)
		fs_values = [dict()] if not fs_grid else \
			[{k: v} for k, vals in fs_grid.items() if isinstance(vals, (list, tuple)) for v in vals]
		skip_error = None
		# FS values left in the search after the warm-up: None = the original grid, unchanged.
		fs_grid_override = None
		fs_values_pruned = ''

		# Lasso/ElasticNet are warmed up too when their C grid is an explicit list: their
		# failures (every coefficient shrunk to zero at a small C) depend only on C, never
		# on the classifier, so they can be found once here instead of wasting n_iter draws.
		if (candidate.fs_algorithm == 'consensus' or candidate.fs_algorithm in _RFECV_ESTIMATORS
				or candidate.fs_algorithm in ('Lasso', 'ElasticNet')) and fs_values \
				and len(fs_grid) <= 1 and classifier_names:

			from joblib import Parallel, delayed

			warm_start = time.time()
			template = build_pipeline(candidate, classifier_names[0], seed=seed, threads=threads, inner_cv=inner_cv,
									  robust_range=robust_range, n_quantiles=n_quantiles,
									  sampling_strategy=sampling_strategy, neighbors=neighbors,
									  fs_features_per_cluster=fs_features_per_cluster, memory=memory, fs_scoring=metric)
			splits = [train for train, _ in cv.split(X_train, y_train)] + [None]
			# All splits of the first FS value first: for consensus this computes the votes
			# that do not depend on n_features (RFECV_*, Lasso, ...) once per split, so the
			# other FS values only add ANOVA/MI.
			tasks = [[(v_i, s_i) for s_i in range(len(splits))] for v_i in range(len(fs_values))]
			tasks = [tasks[0]] + ([sum(tasks[1:], [])] if len(tasks) > 1 else [])
			warm = {}

			try:

				for batch in tasks:
					out = Parallel(n_jobs=threads)(
						delayed(_warm_up_fit)(template, fs_values[v_i], X_train, y_train, splits[s_i]) for v_i, s_i in batch)
					warm.update(zip(batch, out))

			except Exception as e_warm:

				# Never fatal: without the warm-up the searches compute the same fits themselves.
				warn(_short_line(f'[{candidate.label()}] feature-selection warm-up skipped ({type(e_warm).__name__}: {e_warm})'))
				warm = {}

			n_warm_failed = sum(1 for err, _ in warm.values() if err is not None)
			warm_elapsed = time.time() - warm_start

			if warm_elapsed > 30:
				log(f'     ...feature-selection warm-up took {int(warm_elapsed)}s ({len(warm)} fit(s), {n_warm_failed} failed)')

			if consensus_log is not None and candidate.fs_algorithm == 'consensus':

				feature_names = list(X_train.columns) if hasattr(X_train, 'columns') else list(range(X_train.shape[1]))

				for (v_i, s_i), (err, diag) in sorted(warm.items(), key=lambda kv: (kv[0][0], kv[0][1])):
					if diag is not None:
						refit = splits[s_i] is None
						consensus_log.append(_consensus_diag_row(
							diag, feature_names, outer_fold, candidate.label(),
							'refit' if refit else 'inner_split', None if refit else s_i + 1))

			# A preprocessing step does not see the classifier: if every FS value fails on at
			# least one inner split, every hyperparameter configuration of every classifier
			# fails too, so the searches are not run (same exclusion, same reason).
			if warm and all(any(warm[(v_i, s_i)][0] is not None for s_i in range(len(splits) - 1))
							for v_i in range(len(fs_values))):

				failed = [warm[(v_i, s_i)][0] for v_i in range(len(fs_values)) for s_i in range(len(splits) - 1)
						  if warm[(v_i, s_i)][0] is not None]

				# Only for failures known to come from these steps; anything else (e.g. a cache
				# error) goes through the searches exactly as before.
				if all(_classify_failure(e) in _EXPECTED_FAILURES and not _is_cache_error(e, cache_dir) for e in failed):
					skip_error = failed[0]

			# Otherwise, remove from the search the FS values that fail on any inner split or on
			# the refit with an expected, data-driven failure: such a value can only produce a
			# NaN configuration (or a failed refit), so keeping it makes the survival of each
			# classifier depend on whether its n_iter random draws happened to land on it
			# (partial, draw-dependent exclusions). Deterministic, the same for every
			# classifier of the candidate, decided on outer_train only.
			if warm and skip_error is None and fs_grid and len(fs_values) > 1:

				def _value_ok(v_i):
					errs = [warm[(v_i, s_i)][0] for s_i in range(len(splits)) if warm[(v_i, s_i)][0] is not None]
					return not errs or not all(_classify_failure(e) in _EXPECTED_FAILURES and not _is_cache_error(e, cache_dir)
												for e in errs)

				keep = [v_i for v_i in range(len(fs_values)) if _value_ok(v_i)]

				if not keep:

					errs = [warm[(v_i, s_i)][0] for v_i in range(len(fs_values)) for s_i in range(len(splits))
							if warm[(v_i, s_i)][0] is not None]
					skip_error = errs[0]

				elif len(keep) < len(fs_values):

					key = next(iter(fs_grid))
					removed = [fs_values[v_i][key] for v_i in range(len(fs_values)) if v_i not in keep]
					fs_grid_override = {key: [fs_values[v_i][key] for v_i in keep]}
					fs_values_pruned = f'{key}=' + ','.join(f'{v:g}' if isinstance(v, (int, float)) else str(v) for v in removed)
					log(_short_line(f'     [{candidate.label()}] FS value(s) failing on an inner split or the refit removed '
									f'from the search: {fs_values_pruned} (kept: {fs_grid_override[key]})', limit=220))

		if skip_error is not None:

			reason = _classify_failure(skip_error)

			for name in classifier_names:
				_record(name, reason, _short_error(skip_error))
				cand_failures.append((name, reason, _short_error(skip_error)))

		for clf_i, clf_name in enumerate(classifier_names if skip_error is None else []):

			label = f'{candidate.label()}__{clf_name}'
			clf_start_time = time.time()

			def _fit_search(mem):

				pipe = build_pipeline(candidate, clf_name, seed=seed, threads=threads, inner_cv=inner_cv,
									   robust_range=robust_range, n_quantiles=n_quantiles,
									   sampling_strategy=sampling_strategy, neighbors=neighbors,
									   fs_features_per_cluster=fs_features_per_cluster, memory=mem, fs_scoring=metric)

				clf_params = params.get(f'parameters_{clf_name}', {})
				param_grid = {f'clf__{k}': v for k, v in clf_params.items()}
				param_grid.update(fs_grid_override if fs_grid_override is not None else
								  fs_param_grid_keys(candidate.fs_algorithm, fs_n_features_grid, fs_C_grid, search=search,
													 consensus_algorithms=candidate.fs_consensus_algorithms))

				# error_score=np.nan: a fit that fails for ONE hyperparameter configuration
				# (typically a selector that selects nothing at one C value) only drops that
				# configuration instead of the whole candidate. A configuration failing on any
				# inner fold gets a NaN mean score and can never be best. Failures that do
				# not depend on hyperparameters (sampler, a selector with no searched
				# parameter) fail every configuration and are turned back into an exclusion
				# below, with the underlying reason recovered from sklearn's FitFailedWarning.
				if search == 'RandomizedSearchCV':
					srch = RandomizedSearchCV(pipe, param_grid, cv=cv, scoring=metric, n_iter=n_iter,
											  random_state=seed, n_jobs=threads, error_score=np.nan)
				else:
					srch = GridSearchCV(pipe, param_grid, cv=cv, scoring=metric, n_jobs=threads,
										error_score=np.nan)

				with warnings.catch_warnings(record=True) as caught:

					warnings.simplefilter('always', FitFailedWarning)
					srch.fit(X_train, y_train)

				fit_failure_messages = [str(w.message) for w in caught if issubclass(w.category, FitFailedWarning)]
				mean_scores = np.asarray(srch.cv_results_['mean_test_score'], dtype=float)
				srch.n_failed_param_combos_ = int(np.sum(~np.isfinite(mean_scores)))

				if not np.isfinite(srch.best_score_):
					raise AllConfigurationsFailedError(
						'no hyperparameter configuration produced a score on every inner fold: '
						+ _error_lines(' '.join(fit_failure_messages)))

				return srch

			try:

				# joblib's default loky (process-based) backend, not the threading backend:
				# with threading, long searches can accumulate many more threads than requested
				# and stall waiting rather than computing. loky is slower to reclaim file
				# descriptors under heavy sustained use ("Too many open files"), which is
				# handled by the automatic RLIMIT_NOFILE raise in NESTOR.run()/PILOT.run().
				try:

					searcher = _fit_search(memory)

				except Exception as e_cache:

					if not _is_cache_error(e_cache, cache_dir):
						raise

					if _is_disk_full(e_cache):
						error(f'No space left on the device holding the pipeline cache ({cache_dir}). '
							  f'Stopping the run: free space or point TMPDIR to a larger disk, then relaunch.')
						raise CacheDiskFullError(str(e_cache)) from e_cache

					# Same seed, same folds, same data: the uncached search gives the same
					# result, only without reusing the cached preprocessing steps.
					warn(f'Candidate {label}: pipeline cache error ({type(e_cache).__name__}: {str(e_cache)[:150]}), '
						 f'retrying this classifier without the cache')
					searcher = _fit_search(None)

				clf_elapsed = time.time() - clf_start_time

				if clf_elapsed > 30:
					log(f'     ...{clf_name} took {int(clf_elapsed)}s for this candidate '
						f'({search}, {n_iter if search == "RandomizedSearchCV" else "grid"} param combo(s) x '
						f'{cv.get_n_splits()} inner fold(s))')

				ix = searcher.best_index_
				per_fold_scores = np.array([
					searcher.cv_results_[f'split{i}_test_score'][ix]
					for i in range(cv.get_n_splits())
				])

				# Detach the fitted pipeline from this candidate's cache before it leaves the
				# function: the cache dir is deleted in the finally below, but any later refit of a
				# clone of this pipeline (CalibratedClassifierCV in evaluate_models, the one-SE
				# usability check) would otherwise silently RE-CREATE it and never delete it,
				# filling the temp disk over a long run. Fitted steps are unaffected.
				searcher.best_estimator_.set_params(memory=None)

				if candidate.fs_algorithm == 'consensus':
					searcher.best_estimator_.set_params(select__memory=None)

				results.append({
					'label': label,
					'candidate': candidate,
					'classifier': clf_name,
					'inner_score': searcher.best_score_,
					'inner_scores_per_fold': per_fold_scores,
					'fitted_pipeline': searcher.best_estimator_,
					'n_failed_param_combos': getattr(searcher, 'n_failed_param_combos_', 0),
					'fs_values_pruned': fs_values_pruned,
				})

			except CacheDiskFullError:

				raise

			except Exception as e:

				reason = _classify_failure(e)

				# A selector with no searched hyperparameter (Agglomerative; consensus without a
				# --fs-n-features-grid) sees exactly the same data for every classifier, so its
				# failure does not depend on the classifier either - same short-circuit as for
				# sampler failures. Lasso/ElasticNet are NOT short-circuited: their failure
				# depends on the C values each classifier's search happened to sample.
				fs_has_no_search = not fs_param_grid_keys(candidate.fs_algorithm, fs_n_features_grid, fs_C_grid, search=search,
								 consensus_algorithms=candidate.fs_consensus_algorithms)

				if reason in ('sampler_not_applicable', 'single_class_after_resampling') or \
						(reason == 'fs_not_applicable' and fs_has_no_search):

					remaining = classifier_names[clf_i:]

					for name in remaining:
						_record(name, reason, _short_error(e))
						cand_failures.append((name, reason, _short_error(e)))

					break

				_record(clf_name, reason, _short_error(e))
				cand_failures.append((clf_name, reason, _short_error(e)))
				continue

		_report_candidate_failures(candidate, len(classifier_names), cand_failures, log_state)

		if consensus_log is not None and candidate.fs_algorithm == 'consensus':

			for alg in sorted({a for row in consensus_log if row['candidate'] == candidate.label()
							   and row['outer_fold'] == outer_fold for a in row['failed_voters'].split(';') if a}):

				if _first_time(log_state, ('voter', alg)):
					warn(_short_line(f'[{candidate.label()}] consensus: {alg} failed on this fold and does not vote '
									 f'(further cases: consensus_diagnostics.tsv)'))

	finally:

		memory.clear(warn=False)
		shutil.rmtree(cache_dir, ignore_errors=True)

	return results


def _error_lines(text, max_len=400):

	'''
	Compact summary of sklearn's fit-failure reports (FitFailedWarning, or the
	"All the N fits failed" ValueError): they embed full tracebacks; keep only the
	distinct final "SomethingError: message" lines.
	'''

	lines = re.findall(r'(?m)^\s*(?:[\w.]+\.)?(\w+(?:Error|Exception|Warning)\b[^\n]*)$', text)
	seen, out = set(), []

	for ln in lines:
		if ln not in seen:
			seen.add(ln)
			out.append(ln.strip())

	summary = ' | '.join(out) if out else text.strip().replace('\n', ' ')

	return summary[:max_len]


def _short_error(e):

	'''Message of a candidate failure as it goes into the log and failures.tsv.'''

	msg = str(e)

	if 'fits failed' in msg or 'Traceback' in msg:
		return f'{type(e).__name__}: {_error_lines(msg)}'

	return msg[:400]


def _classify_failure(e):

	'''Coarse, stable category for a candidate failure, for failures.tsv and summaries.'''

	msg = str(e)

	if isinstance(e, SamplerNotApplicableError) or 'SamplerNotApplicableError' in msg or 'ADASYN not applicable' in msg:
		return 'sampler_not_applicable'
	if isinstance(e, SingleClassAfterResamplingError) or 'left a single class after resampling' in msg:
		return 'single_class_after_resampling'
	if isinstance(e, FeatureSelectionFailedError) or 'FeatureSelectionFailedError' in msg or 'selected zero features' in msg \
			or 'no cluster could be scored' in msg or 'no feature reached the required support' in msg:
		return 'fs_not_applicable'
	if 'infinity' in msg or 'too large for dtype' in msg:
		return 'non_finite_input'
	if 'only one class' in msg or 'got 1 class' in msg or 'pos_label' in msg:
		return 'single_class_other'

	return 'other'


def _search_space_summary(candidates, classifier_names, fold_results, fold_failures, outer_fold):

	'''
	Per-sampler and per-transformation count of pipelines declared vs. actually
	completed on this outer fold, with failures broken down by reason. Makes the
	EFFECTIVE search space explicit (e.g. ADASYN entirely absent on balanced data).
	'''

	n_clf = len(classifier_names)
	fail_df = pd.DataFrame(fold_failures) if fold_failures else pd.DataFrame(columns=['sampling', 'transformation', 'reason'])
	rows = []

	for axis, attr, cand_attr in (('sampling', 'sampling', 'sampler'), ('transformation', 'transformation', 'transformation')):

		declared = Counter(getattr(c, cand_attr) for c in candidates)
		completed = Counter(getattr(r['candidate'], cand_attr) for r in fold_results)

		for value, n_cand in declared.items():

			row = {'outer_fold': outer_fold, 'axis': axis, 'value': value,
				   'n_declared': n_cand * n_clf, 'n_completed': completed.get(value, 0)}
			row['n_failed'] = row['n_declared'] - row['n_completed']
			sub = fail_df[fail_df[attr] == value] if not fail_df.empty else fail_df

			for reason, cnt in (sub['reason'].value_counts().items() if not sub.empty else []):
				row[f'failed_{reason}'] = int(cnt)

			rows.append(row)

	return rows


def _log_convergence_summary(fold_results, convergence_by_label, fold_i):

	'''One log block per outer fold: final refits whose classifier or selector estimator
	stopped at its iteration cap, by classifier / FS algorithm / transformation.'''

	clf_checked = [r for r in fold_results if convergence_by_label[r['label']]['clf_converged'] is not None]
	clf_bad = [r for r in clf_checked if convergence_by_label[r['label']]['clf_converged'] is False]
	sel_checked = [r for r in fold_results if convergence_by_label[r['label']]['select_converged'] is not None]
	sel_bad = [r for r in sel_checked if convergence_by_label[r['label']]['select_converged'] is False]

	log(f'Outer fold {fold_i + 1}: final refits not converged - classifier: {len(clf_bad)}/{len(clf_checked)}, '
		f'selector estimator: {len(sel_bad)}/{len(sel_checked)} (details: candidate_pool.tsv, clf_converged/select_converged)')

	for what, bad in (('classifier', clf_bad), ('selector estimator', sel_bad)):

		if not bad:
			continue

		by_ml = Counter(r['classifier'] for r in bad)
		by_fs = Counter(r['candidate'].fs_algorithm for r in bad)
		by_tr = Counter(r['candidate'].transformation for r in bad)
		log(f'    {what} not converged, by classifier: ' + ', '.join(f'{k}={v}' for k, v in by_ml.most_common()))
		log(f'    {what} not converged, by FS: ' + ', '.join(f'{k}={v}' for k, v in by_fs.most_common()))
		log(f'    {what} not converged, by transformation: ' + ', '.join(f'{k}={v}' for k, v in by_tr.most_common()))


def _log_failure_summary(failures, consensus_rows):

	'''End-of-run summary of the excluded pipelines (by FS algorithm and reason) and of the
	consensus voters that could not vote; the details are in failures.tsv and
	consensus_diagnostics.tsv.'''

	inner = [f for f in failures if f.get('stage') == 'inner_search']

	if inner:

		counts = Counter((f.get('FS'), f.get('reason')) for f in inner)
		log(f'Excluded (candidate, classifier) pipelines: {len(inner)} (details: failures.tsv)')

		for (fs, reason), n in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
			log(f'    FS={fs}, reason={reason}: {n}')

	if consensus_rows:

		df = pd.DataFrame(consensus_rows)
		n_failed = int((df['status'] == 'failed').sum())
		log(f'Consensus fits: {len(df)}, {n_failed} with no feature reaching the support (details: consensus_diagnostics.tsv)')
		voter_counts = Counter(a for v in df['failed_voters'] for a in str(v).split(';') if a)

		for alg, n in sorted(voter_counts.items(), key=lambda kv: -kv[1]):
			log(f'    voter {alg} failed (did not vote) in {n} of {len(df)} consensus fits')


def _evaluate_one_model(X_train, X_test, y_test, y_train, name, model, FSS, cv):

	'''
	evaluate_models (unchanged) on a single model, its log output captured instead of
	printed (this runs in a worker process): returns (resdict entry or None if the model
	was dropped, predictions entry or None, captured log text).
	'''

	import io
	import contextlib
	from ..PREDICT.PREDICT import evaluate_models

	buf = io.StringIO()

	with contextlib.redirect_stdout(buf):
		resdict, predictions, _ = evaluate_models(X_train, X_test, y_test, y_train, {name: model},
												  FSS=FSS, cv=cv, strict=False)

	return resdict.get(name), predictions.get(name), buf.getvalue()


def _evaluate_models_cached(X_train, X_test, y_test, y_train, models, FSS, cv, threads, cache):

	'''
	evaluate_models over `models`, with two changes that leave every number identical:
	  - each model is evaluated ONCE per outer fold: the same fitted pipeline selected by
	    several criteria (top1 is inside top5, top5 inside top10, ...) or already
	    evaluated for the full pool is read from `cache` (label -> result) instead of being
	    predicted - and, for models without predict_proba, re-calibrated - again;
	  - the models not yet in the cache are evaluated in parallel on `threads` processes
	    (each one is independent: fitted pipeline + seeded calibration CV), and their log
	    lines are printed here, in the original model order.
	Returns (resdict, predictions) in the order of `models`, without the dropped models,
	exactly as evaluate_models(..., strict=False) would.
	'''

	from joblib import Parallel, delayed

	todo = [name for name in models if name not in cache]

	if todo:

		out = Parallel(n_jobs=threads)(
			delayed(_evaluate_one_model)(X_train, X_test, y_test, y_train, name, models[name], FSS, cv)
			for name in todo)

		for name, (res, pred, text) in zip(todo, out):

			if text:
				sys.stdout.write(text)

			cache[name] = (res, pred)

		sys.stdout.flush()

	resdict = {name: cache[name][0] for name in models if cache[name][0] is not None}
	predictions = {name: cache[name][1] for name in models if cache[name][0] is not None}

	return resdict, predictions


def run_nested_cv(X, y, classifier_names, params, transformations, samplers, fs_algorithms,
				   fs_consensus=False, fs_consensus_min_support=None, fs_consensus_algorithms=None,
				   outer_n_splits=5, outer_n_repeats=5, inner_n_splits=3, inner_n_repeats=1,
				   search='RandomizedSearchCV', metric='f1', selection_criteria=('one-se',),
				   seed=None, threads=1, n_iter=20,
				   robust_range=(25.0, 75.0), n_quantiles=100, sampling_strategy='auto', neighbors=5,
				   fs_n_features_grid=None, fs_C_grid=None, fs_features_per_cluster=5,
				   evaluate_full_pool=False, X_validation=None, y_validation=None, plot_dir=None, table_dir=None,
				   save_models=False, full_fs_sweep=False, export_candidate_pool=False, n_bootstrap=2000,
				   ensemble_weighting='uniform', ensemble_temperature=1.0,
				   threshold_selection='fixed', fn_fp_cost_ratio=1.0, calibrate_probabilities=False,
				   one_se_simplicity='complexity'):

	'''
	The full leakage-safe nested-CV loop shared by NESTOR and PILOT.

	one_se_simplicity: how the one-SE rule picks the simplest candidate of the band,
	'complexity' (default, unchanged behaviour) or 'features' (see select_one_se).

	Two modes, selected by whether X_validation/y_validation are provided:

	  - Repeated outer CV (default, X_validation=None): outer folds are generated
	    internally via RepeatedStratifiedKFold over X/y. Gives a distribution of
	    outer-test performance and selection stability across many resamples.

	  - Fixed external validation (X_validation/y_validation given): X/y is treated
	    entirely as the training set - the ENTIRE nested nested search (candidate
	    generation, inner CV ranking, selection) runs within it - and X_validation/
	    y_validation is used exactly once, at the end, for a single held-out
	    evaluation per selection criterion. This is the classic held-out-validation
	    design (e.g. a fixed 70/30 split, or a genuinely external cohort): the
	    validation set never influences any choice, only the final reported number.
	    Internally this reuses the exact same per-fold logic as the repeated mode,
	    just called once instead of outer_n_splits x outer_n_repeats times.

	For every outer fold/split:
	  1. outer_train / outer_test are fixed - outer_test is untouched until step 4.
	  2. Run the inner search (run_inner_search) for every candidate x classifier,
	     entirely within outer_train. Ranking uses inner cross-validated scores only.
	  3. For each requested selection criterion, select the candidate set using ONLY
	     inner scores, then refit each selected pipeline on the FULL outer_train
	     (already done automatically by GridSearchCV/RandomizedSearchCV's refit=True).
	  4. Evaluate the selected pipeline(s) ONCE on outer_test (single models directly;
	     multiple models combined via ENSEMBLE's in-memory averaging).

	If evaluate_full_pool is True, every candidate in the pool (not only the selected
	one(s)) is ALSO evaluated on outer_test and recorded in 'full_pool_export_rows',
	purely for descriptive/audit transparency - it plays no role in selecting or
	reporting the official result for any criterion, so it does not reintroduce the
	test-set-for-selection problem. Intended for PILOT, where the pool is a
	handful of classifier families and the extra evaluation is cheap; off by default
	for NESTOR, where the pool can be in the hundreds/thousands.

	Returns a dict: {criterion: [ {outer_fold, metrics, selected_labels}, ... ] }
	plus a 'failures' log, a 'candidate_grid' record for reporting, and
	'clinical_metrics_summary' - one DataFrame per criterion (accuracy, sensitivity,
	specificity, PPV, NPV, F1, ROC-AUC, PR-AUC, Brier score, log loss, calibration
	slope/intercept), each with a patient-level bootstrap 95% CI. Unlike 'results'
	(one row per outer_fold, useful for fold-to-fold stability), this is computed
	ONCE per criterion on every outer fold's predictions pooled together and
	averaged to one row per patient (see pool_and_summarize_predictions) - the
	patient, not the fold, is the resampling unit, so the CI reflects patient-sampling
	uncertainty.
	'''

	from sklearn.model_selection import RepeatedStratifiedKFold
	from ..PREDICT.PREDICT import evaluate_models
	from ..ENSEMBLE.ENSEMBLE import TSVEnsemble, create_performance_summary_table
	from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

	candidates = build_candidate_grid(transformations, samplers, fs_algorithms,
									   fs_consensus=fs_consensus,
									   fs_consensus_min_support=fs_consensus_min_support,
									   fs_consensus_algorithms=fs_consensus_algorithms)

	log(f'NESTOR/PILOT engine: {len(candidates)} candidate(s) x {len(classifier_names)} classifier(s) '
		f'= {len(candidates) * len(classifier_names)} pipeline(s) per outer fold')

	results = {crit: [] for crit in selection_criteria}
	pooled_predictions = {crit: [] for crit in selection_criteria}
	failures = []
	export_rows = []
	full_pool_export_rows = []
	candidate_pool_rows = []
	search_space_rows = []
	consensus_rows = []
	full_pool_validation_rows = []
	full_pool_validation_ptid = []
	log_state = {}

	# Captured BEFORE reset_index(drop=True) below - the index carries ptid (see
	# NESTOR.load_features_and_label), which is otherwise discarded here. Needed
	# purely to label each outer_test prediction with the patient it belongs to,
	# for the patient-level bootstrap CI (see pool_and_summarize_predictions) - it
	# does not change the split itself, which stays one-ROI-per-patient/unrelated
	# to grouping.
	patient_ids_all = np.asarray(X.index)

	X_arr = X.reset_index(drop=True)
	y_arr = pd.Series(y).reset_index(drop=True)

	if X_validation is not None:

		if list(X_validation.columns) != list(X_arr.columns):

			missing = set(X_arr.columns) - set(X_validation.columns)
			extra = set(X_validation.columns) - set(X_arr.columns)
			error(f'Validation set columns do not match the training set (missing: {missing or "none"}, '
				  f'extra: {extra or "none"}). Aligning to the training set columns.')
			X_validation = X_validation[[c for c in X_arr.columns if c in X_validation.columns]]

		patient_ids_validation = np.asarray(X_validation.index)

		X_val_arr = X_validation.reset_index(drop=True)
		y_val_arr = pd.Series(y_validation).reset_index(drop=True)

		fold_specs = [(X_arr, y_arr, X_val_arr, y_val_arr, patient_ids_validation)]
		n_folds_total = 1

		log('Fixed external validation mode: the nested search runs entirely within the provided '
			'training set; the validation set is used exactly once, at the end, for a single '
			'held-out evaluation per selection criterion.')

	else:

		outer_cv = RepeatedStratifiedKFold(n_splits=outer_n_splits, n_repeats=outer_n_repeats, random_state=seed)
		n_folds_total = outer_cv.get_n_splits()
		fold_specs = (
			(X_arr.iloc[train_idx], y_arr.iloc[train_idx], X_arr.iloc[test_idx], y_arr.iloc[test_idx],
			 patient_ids_all[test_idx])
			for train_idx, test_idx in outer_cv.split(X_arr, y_arr)
		)

	for fold_i, (X_outer_train, y_outer_train, X_outer_test, y_outer_test, ptid_outer_test) in enumerate(fold_specs):

		log(f'=== Outer fold {fold_i + 1}/{n_folds_total} ===')

		fold_results = []
		fold_failures = []
		n_candidates_this_fold = len(candidates)

		log(f'Outer fold {fold_i + 1}: training class counts '
			f'{ {k: int(v) for k, v in pd.Series(y_outer_train).value_counts().sort_index().items()} }, '
			f'test/validation class counts '
			f'{ {k: int(v) for k, v in pd.Series(y_outer_test).value_counts().sort_index().items()} }')
		fold_start_time = time.time()

		for cand_i, candidate in enumerate(candidates):

			log(f'  -> [{cand_i + 1}/{n_candidates_this_fold}] starting candidate: '
				f'{candidate.transformation} / {candidate.sampler} / {candidate.fs_algorithm}'
				+ (f' (consensus of {"+".join(candidate.fs_consensus_algorithms)})' if candidate.fs_algorithm == 'consensus' else '')
				+ f' - {len(classifier_names)} classifier(s) to try')

			candidate_start_time = time.time()

			fold_results.extend(run_inner_search(
				candidate, classifier_names, X_outer_train, y_outer_train, params,
				search=search, metric=metric, inner_cv=inner_n_splits, inner_repeats=inner_n_repeats,
				seed=seed, threads=threads, n_iter=n_iter,
				robust_range=robust_range, n_quantiles=n_quantiles,
				sampling_strategy=sampling_strategy, neighbors=neighbors,
				fs_n_features_grid=fs_n_features_grid, fs_C_grid=fs_C_grid,
				fs_features_per_cluster=fs_features_per_cluster,
				failure_log=fold_failures, outer_fold=fold_i,
				consensus_log=consensus_rows, log_state=log_state,
			))

			candidate_elapsed = time.time() - candidate_start_time
			fold_elapsed = time.time() - fold_start_time
			avg_per_candidate = fold_elapsed / (cand_i + 1)
			remaining = n_candidates_this_fold - (cand_i + 1)
			eta_seconds = avg_per_candidate * remaining

			def _fmt(seconds):
				h, rem = divmod(int(seconds), 3600)
				m, s = divmod(rem, 60)
				return f'{h}h{m:02d}m' if h else f'{m}m{s:02d}s'

			log(f'  <- [{cand_i + 1}/{n_candidates_this_fold}] done in {_fmt(candidate_elapsed)} '
				f'(fold elapsed: {_fmt(fold_elapsed)}, avg/candidate: {_fmt(avg_per_candidate)}, '
				f'ETA for this fold: {_fmt(eta_seconds)})')

		failures.extend(fold_failures)
		fold_space = _search_space_summary(candidates, classifier_names, fold_results, fold_failures, fold_i)
		search_space_rows.extend(fold_space)

		n_declared = len(candidates) * len(classifier_names)
		log(f'Outer fold {fold_i + 1}: effective search space {len(fold_results)}/{n_declared} pipeline(s) '
			f'completed ({100 * len(fold_results) / n_declared:.1f}%)')

		for row in fold_space:
			if row['n_failed'] > 0:
				reasons = ', '.join(f'{k[len("failed_"):]}={v}' for k, v in row.items() if k.startswith('failed_'))
				log(f'    {row["axis"]}={row["value"]}: {row["n_completed"]}/{row["n_declared"]} completed ({reasons})')

		if not fold_results:

			warn(f'Outer fold {fold_i + 1}: every candidate failed, skipping this fold entirely')
			failures.append({'outer_fold': fold_i, 'reason': 'all_candidates_failed'})
			continue

		scored = [(r['label'], r['inner_score']) for r in fold_results]
		scores_by_fold = {r['label']: r['inner_scores_per_fold'] for r in fold_results}
		n_features_by_label = {r['label']: count_selected_features(r['fitted_pipeline']) for r in fold_results}
		by_label = {r['label']: r for r in fold_results}
		classifier_by_label = {r['label']: r['classifier'] for r in fold_results}
		convergence_by_label = {r['label']: convergence_status(r['fitted_pipeline']) for r in fold_results}
		_log_convergence_summary(fold_results, convergence_by_label, fold_i)

		if export_candidate_pool:

			for r in fold_results:

				per_fold = np.asarray(r['inner_scores_per_fold'], dtype=float)
				steps = r['fitted_pipeline'].named_steps
				transform_step = steps['transform'] if 'transform' in steps else None
				sample_step = steps['sample'] if 'sample' in steps else None
				resampled = getattr(sample_step, 'resampled_counts_', None) if sample_step is not None else None

				candidate_pool_rows.append({
					'outer_fold': fold_i,
					'label': r['label'],
					'transformation': r['candidate'].transformation,
					'sampling': r['candidate'].sampler,
					'FS': r['candidate'].fs_algorithm,
					'ML': r['classifier'],
					'inner_score': r['inner_score'],
					'inner_score_sd': float(np.std(per_fold, ddof=1)) if len(per_fold) > 1 else np.nan,
					'inner_score_min': float(np.min(per_fold)) if len(per_fold) else np.nan,
					'inner_score_max': float(np.max(per_fold)) if len(per_fold) else np.nan,
					'n_inner_folds': len(per_fold),
					# The per-inner-fold scores themselves, so any alternative SE / one-SE
					# definition can be recomputed later from this file alone.
					'inner_scores_per_fold': ','.join(f'{v:.6f}' for v in per_fold),
					# Hyperparameter configurations dropped because a fit failed on at least one
					# inner fold (e.g. a selector selecting nothing at that C value).
					'n_failed_param_combos': r.get('n_failed_param_combos', 0),
					'n_features': n_features_by_label.get(r['label'], np.nan),
					# Class balance the final refit (whole training set) actually learned from;
					# equal to the training counts when sampling == 'none'. Assumes 0/1 labels.
					'resampled_n_neg': resampled.get(0, 0) if resampled else int((y_outer_train == 0).sum()),
					'resampled_n_pos': resampled.get(1, 0) if resampled else int((y_outer_train == 1).sum()),
					# True when the final refit's Yeo-Johnson/Box-Cox fell back to the
					# standardized + jittered input (the label alone would not show it).
					'transform_fallback': bool(getattr(transform_step, 'fallback_', False)) if transform_step is not None else False,
					# Entries clipped by _finite_clip (NaN/inf/|x|>1e10) in the final refit's
					# transform of the training set (Yeo-Johnson/Box-Cox only; 0 otherwise).
					'transform_n_clipped': int(getattr(transform_step, 'n_clipped_', 0)) if transform_step is not None else 0,
					# Final refit only (see convergence_status); empty = not an iterative estimator.
					'clf_converged': convergence_by_label[r['label']]['clf_converged'],
					'select_converged': convergence_by_label[r['label']]['select_converged'],
					# FS hyperparameter values removed from this candidate's search because they
					# failed on an inner split or on the refit during the warm-up (see run_inner_search).
					'fs_values_pruned': r.get('fs_values_pruned', ''),
				})

		# Fixed-validation mode only: validation probabilities of EVERY completed pipeline,
		# DESCRIPTIVE ONLY (never used for selection - the selection above/below uses inner
		# scores alone), so pool-level analyses (e.g. the distribution of validation AUC
		# across all pipelines, or of any sub-family) never require re-running the search.
		# Cheap: plain predict_proba of already-fitted pipelines. Pipelines without
		# predict_proba (Perceptron) are listed with an empty prob: their probabilities need
		# a CalibratedClassifierCV refit, which is only done for selected/band models.
		if X_validation is not None:

			pool_start = time.time()
			n_pool_ok = 0

			for r in fold_results:

				row = {'outer_fold': fold_i, 'label': r['label'], 'transformation': r['candidate'].transformation,
					   'sampling': r['candidate'].sampler, 'FS': r['candidate'].fs_algorithm, 'ML': r['classifier'],
					   'inner_score': r['inner_score'], 'roc_auc': np.nan, 'brier_score': np.nan, 'prob': ''}

				if hasattr(r['fitted_pipeline'], 'predict_proba'):

					try:

						p = r['fitted_pipeline'].predict_proba(X_outer_test)[:, 1]
						row['roc_auc'] = roc_auc_score(y_outer_test.values, p) if len(np.unique(y_outer_test)) > 1 else np.nan
						row['brier_score'] = float(np.mean((p - y_outer_test.values) ** 2))
						row['prob'] = ','.join(f'{v:.6f}' for v in p)
						n_pool_ok += 1

					except Exception as e:

						row['prob'] = ''
						row['error'] = _short_line(str(e), 200)

				full_pool_validation_rows.append(row)

			if not full_pool_validation_ptid:
				full_pool_validation_ptid.extend(str(p) for p in ptid_outer_test)

			log(f'Outer fold {fold_i + 1}: validation probabilities of the full pool (descriptive only): '
				f'{n_pool_ok}/{len(fold_results)} pipeline(s), {int(time.time() - pool_start)}s '
				f'(the rest have no predict_proba, see full_pool_validation_predictions.tsv)')

		# One evaluation per fitted pipeline per outer fold, shared by the full pool and all
		# selection criteria (see _evaluate_models_cached).
		eval_cache = {}
		# CV of the CalibratedClassifierCV fallback (models without predict_proba, e.g.
		# Perceptron), here and in _is_usable: --inner-n-splits x --inner-n-repeats. It was
		# RepeatedStratifiedKFold's default of 10 repeats (30 refits of the whole pipeline
		# per calibrated model), never set on purpose.
		calibration_cv = RepeatedStratifiedKFold(n_splits=inner_n_splits, n_repeats=inner_n_repeats, random_state=seed)

		if evaluate_full_pool:

			pool_models = {r['label']: r['fitted_pipeline'] for r in fold_results}

			pool_resdict, pool_predictions = _evaluate_models_cached(
				X_outer_train, X_outer_test, y_outer_test, y_outer_train, pool_models,
				FSS=list(X_outer_train.columns), cv=calibration_cv, threads=threads, cache=eval_cache)

			for name in pool_resdict:

				cand = by_label[name]['candidate']
				clf_name = by_label[name]['classifier']
				metric_values = dict(zip(
					['accuracy', 'pr', 're', 'f1', 'AP', 'roc_auc', 'pr_re_auc', 'log_loss', 'MAE', 'MSE',
					 'specificity', 'NPV', 'brier_score', 'calibration_slope', 'calibration_intercept', 'prob'],
					pool_resdict[name]))

				full_pool_export_rows.append({
					'outer_fold': fold_i,
					'transformation': cand.transformation,
					'sampling': cand.sampler,
					'FS': cand.fs_algorithm,
					'ML': clf_name,
					'label': name,
					'inner_score': by_label[name]['inner_score'],
					'roc_auc': metric_values['roc_auc'],
					'pr_auc': metric_values['pr_re_auc'],
					'f1_prediction': metric_values['f1'],
					'accuracy': metric_values['accuracy'],
					'sensitivity': metric_values['re'],
					'specificity': metric_values['specificity'],
					'PPV': metric_values['pr'],
					'NPV': metric_values['NPV'],
					'AP': metric_values['AP'],
					'brier_score': metric_values['brier_score'],
					'log_loss': metric_values['log_loss'],
					'calibration_slope': metric_values['calibration_slope'],
					'calibration_intercept': metric_values['calibration_intercept'],
					'n_features_prediction': n_features_by_label.get(name, np.nan),
					'prob': metric_values['prob'],
				})

			log(f'Outer fold {fold_i + 1}: full pool transparency - {len(pool_resdict)}/{len(fold_results)} '
				f'candidate(s) evaluated on outer_test (descriptive only, not used for selection)')

		# Training-only usability check for the one-SE rule: can this fitted pipeline give a
		# probability for every sample, either directly or via the same CalibratedClassifierCV
		# fallback evaluate_models uses (fit on the training set only)? Cached per label.
		usable_cache = {}

		def _is_usable(lbl, _X=X_outer_train, _y=y_outer_train):

			if lbl in usable_cache:
				return usable_cache[lbl]

			pipe = by_label[lbl]['fitted_pipeline']
			result = (True, '')

			try:

				proba = pipe.predict_proba(_X)

				if proba.ndim != 2 or proba.shape[1] != 2 or not np.all(np.isfinite(proba)):
					result = (False, f'predict_proba returned shape {proba.shape} / non-finite values')

			except Exception:

				try:

					from sklearn.calibration import CalibratedClassifierCV
					cal = CalibratedClassifierCV(pipe, cv=calibration_cv)
					cal.fit(_X, _y)
					proba = cal.predict_proba(_X)

					if not np.all(np.isfinite(proba)):
						result = (False, 'calibrated probabilities are non-finite')

				except Exception as e:

					result = (False, f'calibration failed: {str(e)[:120]}')

			usable_cache[lbl] = result

			return result

		for crit in selection_criteria:

			one_se_band = []
			selected = SELECTION_CRITERIA[crit](scored, candidate_scores_by_fold=scores_by_fold,
												  n_features_by_label=n_features_by_label,
												  is_usable=_is_usable, classifier_by_label=classifier_by_label,
												  band_out=one_se_band, one_se_simplicity=one_se_simplicity)

			if not selected:

				warn(f'Outer fold {fold_i + 1}, criterion {crit}: no model selected')
				failures.append({'outer_fold': fold_i, 'criterion': crit, 'reason': 'no_usable_model_selected'})
				continue
			selected_labels = [s[0] for s in selected]

			models = {lbl: by_label[lbl]['fitted_pipeline'] for lbl in selected_labels}

			resdict, predictions = _evaluate_models_cached(
				X_outer_train, X_outer_test, y_outer_test, y_outer_train, models,
				FSS=list(X_outer_train.columns), cv=calibration_cv, threads=threads, cache=eval_cache)

			dropped = [lbl for lbl in selected_labels if lbl not in resdict]

			if dropped:

				warn(f'Outer fold {fold_i + 1}, criterion {crit}: {len(dropped)} of {len(selected_labels)} selected '
					 f'model(s) could not be evaluated and are NOT part of the ensemble (see the warnings above '
					 f'and failures.tsv): {", ".join(dropped[:5])}{" ..." if len(dropped) > 5 else ""}')

				for lbl in dropped:
					failures.append({
						'outer_fold': fold_i, 'stage': 'evaluation', 'criterion': crit, 'label': lbl,
						'transformation': by_label[lbl]['candidate'].transformation,
						'sampling': by_label[lbl]['candidate'].sampler,
						'FS': by_label[lbl]['candidate'].fs_algorithm, 'ML': by_label[lbl]['classifier'],
						'reason': 'excluded_at_evaluation',
					})

			if not resdict:

				warn(f'Outer fold {fold_i + 1}, criterion {crit}: no selected model could be evaluated on outer_test')
				failures.append({'outer_fold': fold_i, 'criterion': crit, 'reason': 'no_evaluable_model'})
				continue

			yhat_by_model = {name: predictions[name]['yhat'] for name in resdict}
			plot_metadata = {
				name: {
					'ML': by_label[name]['classifier'],
					'FS': by_label[name]['candidate'].fs_algorithm,
					'transformation': by_label[name]['candidate'].transformation,
					'sampling': by_label[name]['candidate'].sampler,
				}
				for name in resdict
			}
			inner_scores_for_plot = {name: by_label[name]['inner_score'] for name in resdict}
			per_model_metrics = {
				name: {
					'accuracy': resdict[name][0], 'pr': resdict[name][1], 're': resdict[name][2],
					'f1_prediction': resdict[name][3], 'AP': resdict[name][4], 'roc_auc': resdict[name][5],
					'pr_auc': resdict[name][6], 'log_loss': resdict[name][7],
					'specificity': resdict[name][10], 'NPV': resdict[name][11], 'brier_score': resdict[name][12],
					'calibration_slope': resdict[name][13], 'calibration_intercept': resdict[name][14],
				}
				for name in resdict
			}
			ensemble = TSVEnsemble.from_predictions(yhat_by_model, scores=inner_scores_for_plot,
													 score_column=metric, metadata=plot_metadata,
													 per_model_metrics=per_model_metrics,
													 weighting=ensemble_weighting, temperature=ensemble_temperature)
			ensemble_pred = ensemble.get_ensemble_predictions()

			# In-sample ensemble prediction on the outer-TRAINING set, from the already-fitted
			# constituent pipelines (cheap inference, no refitting) - the training-side basis
			# for threshold_selection and/or calibrate_probabilities below. See
			# _compute_threshold's docstring for the in-sample-vs-cross_val_predict trade-off.
			if threshold_selection != 'fixed' or calibrate_probabilities:

				yhat_by_model_train = {}

				for name in yhat_by_model:

					if name not in by_label:
						continue

					try:
						yhat_by_model_train[name] = by_label[name]['fitted_pipeline'].predict_proba(X_outer_train)[:, 1]
					except Exception as e:
						warn(f'Outer fold {fold_i + 1}, criterion {crit}, {name}: predict_proba failed on the '
							 f'training set ({e}) - excluded from in-sample threshold/calibration estimation only '
							 f'(still included in the actual ensemble_pred on the outer-test/validation set above, '
							 f'since it is present in yhat_by_model)')

				if not yhat_by_model_train:

					warn(f'Outer fold {fold_i + 1}, criterion {crit}: no model produced an in-sample training '
						 f'prediction - falling back to threshold=0.5 for this fold')
					threshold = 0.5

				else:

					ensemble_train = TSVEnsemble.from_predictions(
						yhat_by_model_train, scores=inner_scores_for_plot, score_column=metric,
						weighting=ensemble_weighting, temperature=ensemble_temperature)
					train_pred = ensemble_train.get_ensemble_predictions()

					if calibrate_probabilities:

						ensemble_pred = _calibrate_probabilities(y_outer_train.values, train_pred, ensemble_pred)
						# train_pred itself is also recalibrated, so threshold_selection below (in
						# particular 'youden', which needs an ROC curve) is estimated on the SAME
						# probability scale as the now-recalibrated ensemble_pred it will threshold.
						train_pred = _calibrate_probabilities(y_outer_train.values, train_pred, train_pred)

					threshold = _compute_threshold(y_outer_train.values, train_pred,
													method=threshold_selection, cost_ratio=fn_fp_cost_ratio)

			else:

				threshold = 0.5

			pooled_predictions[crit].extend([
				{'ptid': pid, 'outer_fold': fold_i, 'y_true': yt, 'y_pred_proba': yp, 'threshold': threshold}
				for pid, yt, yp in zip(ptid_outer_test, y_outer_test.values, ensemble_pred)
			])

			# threshold is 0.5 unless --threshold-selection/--calibrate-probabilities request
			# otherwise - always computed on y_outer_train/X_outer_train above, never on
			# y_outer_test/X_validation: picking the "optimal" ROC-curve point on y_outer_test
			# itself would use the evaluation set to tune a decision parameter (leakage into
			# the threshold-dependent metrics below; roc_auc is threshold-free).
			y_pred_binary = (ensemble_pred >= threshold).astype(int)

			if threshold_selection != 'fixed' or calibrate_probabilities:
				log(f'Outer fold {fold_i + 1}, criterion {crit}: threshold={threshold:.4f} '
					f'(method={threshold_selection}' +
					(', calibrated' if calibrate_probabilities else '') + ')')

			# Same 12-metric battery as clinical_metrics_summary.tsv (see
			# _clinical_metrics_from_predictions), computed here once per outer fold
			# instead of once pooled across all of them - this is the fold-level detail
			# view (useful for fold-to-fold stability), clinical_metrics_summary.tsv is
			# the pooled, patient-level-CI view. Reusing the same function means both
			# are guaranteed to agree on definitions/thresholding.
			# Key names as in clinical_metrics_summary.tsv/ensemble_export.*.tsv: 'PPV'
			# (precision), 'sensitivity' (recall), 'F1'.
			metrics = _clinical_metrics_from_predictions(y_outer_test.values, ensemble_pred, threshold=threshold)

			if plot_dir:

				fold_crit_dir = os.path.join(plot_dir, f'{crit}', f'outer_fold_{fold_i}')
				os.makedirs(fold_crit_dir, exist_ok=True)

				# Mirrors fold_crit_dir 1:1 under table_dir instead of plot_dir, so every path
				# under plots/ is a plot (PDF) and every path under tables/ is a table (TSV) -
				# nothing else changes about *when*/*for what* each file is written, only *where*.
				fold_crit_table_dir = os.path.join(table_dir, f'{crit}', f'outer_fold_{fold_i}') if table_dir else fold_crit_dir
				if table_dir:
					os.makedirs(fold_crit_table_dir, exist_ok=True)

				try:
					ensemble.plot_ensemble_analysis(y_true=y_outer_test.values, save_path=fold_crit_dir)
				except Exception as e:
					warn(f'Outer fold {fold_i + 1}, criterion {crit}: ensemble plot failed: {e}')

				plot_final_result(y_outer_test.values, y_pred_binary, ensemble_pred, fold_crit_dir,
								   label=f'{crit}, outer fold {fold_i + 1}')

				# table_pred.tsv - one row per held-out patient (patient identifier as index): true label,
				# ensemble probability (mean of the members' probabilities, as used for every metric),
				# binary ensemble prediction and its threshold
				try:
					table_pred = pd.DataFrame({'y_true': y_outer_test.values, 'y_prob': ensemble_pred,
											   'y_pred_binary': y_pred_binary, 'threshold': threshold},
											   index=pd.Index([str(p) for p in ptid_outer_test], name='ptid'))
					table_pred.to_csv(os.path.join(fold_crit_table_dir, 'table_pred.tsv'), sep='\t')
				except Exception as e:
					warn(f'Outer fold {fold_i + 1}, criterion {crit}: failed to write table_pred.tsv: {e}')

				# summary_table.tsv - ensemble vs median of the selected models (as in ENSEMBLE.run())
				try:
					summary = create_performance_summary_table(ensemble, y_true=y_outer_test.values)
					summary.to_csv(os.path.join(fold_crit_table_dir, 'summary_table.tsv'), sep='\t', index=False)
				except Exception as e:
					warn(f'Outer fold {fold_i + 1}, criterion {crit}: failed to write summary_table.tsv: {e}')

				for name in selected_labels:

					select_step = by_label[name]['fitted_pipeline'].named_steps.get('select')

					if select_step is not None:

						fs_plot_dir = os.path.join(fold_crit_dir, 'feature_selection', name)
						plot_selected_features(select_step, X_outer_train.columns, fs_plot_dir, metric=metric,
												fs_algorithm=by_label[name]['candidate'].fs_algorithm)

						try:
							fs_table_dir = os.path.join(fold_crit_table_dir, 'feature_selection', name)
							os.makedirs(fs_table_dir, exist_ok=True)
							export_selected_features_tsv(select_step, X_outer_train.columns,
														   os.path.join(fs_table_dir, 'selected_features.tsv'))
						except Exception as e:
							warn(f'Outer fold {fold_i + 1}, criterion {crit}, {name}: failed to export selected_features.tsv: {e}')

						# --- opt-in: full consensus sweep (expensive, off by default) ---
						if full_fs_sweep and by_label[name]['candidate'].fs_algorithm == 'consensus':

							try:
								_run_full_fs_sweep(X_outer_train, y_outer_train,
													by_label[name]['candidate'].fs_consensus_algorithms,
													fs_plot_dir, seed=seed, threads=threads, metric=metric,
													inner_cv=inner_n_splits)
							except Exception as e:
								warn(f'Outer fold {fold_i + 1}, criterion {crit}, {name}: full_fs_sweep failed: {e}')

				# --- opt-in: persist the selected pipeline(s) to disk (expensive on disk, off by default) ---
				if save_models:

					try:
						import joblib
						models_dir = os.path.join(fold_crit_dir, 'models')
						os.makedirs(models_dir, exist_ok=True)

						for name in selected_labels:
							joblib.dump(by_label[name]['fitted_pipeline'],
										os.path.join(models_dir, f'{name}_alg.sav'))

					except Exception as e:
						warn(f'Outer fold {fold_i + 1}, criterion {crit}: failed to save model(s): {e}')

			# Rows for the ENSEMBLE-compatible export: one per selected+evaluated model,
			# in the schema ENSEMBLE reads (transformation/sampling/FS/ML/inner_score/prob/ptid;
			# inner_score = the model's CV score, the only leakage-safe score to weigh models by,
			# and ptid = the outer-test samples the probabilities refer to, in order), so a user can re-run `PYRAMID ENSEMBLE` standalone on any subset
			# of these without re-running the nested CV. Only selected, outer-test-evaluated
			# models are exported (non-selected candidates only have inner scores, never an
			# outer-test 'prob' - exporting them would mix leakage-safe and non-comparable
			# numbers in the same file).
			def _export_row(name, res, crit_label, extra=None, y_pred=None):

				cand = by_label[name]['candidate']
				clf_name = by_label[name]['classifier']
				metric_values = dict(zip(
					['accuracy', 'pr', 're', 'f1', 'AP', 'roc_auc', 'pr_re_auc', 'log_loss', 'MAE', 'MSE',
					 'specificity', 'NPV', 'brier_score', 'calibration_slope', 'calibration_intercept', 'prob'],
					res))
				pipe = by_label[name]['fitted_pipeline']
				sample_step = pipe.named_steps.get('sample') if hasattr(pipe, 'named_steps') else None
				resampled = getattr(sample_step, 'resampled_counts_', None) if sample_step is not None else None

				row = {
					'outer_fold': fold_i,
					'criterion': crit_label,
					'transformation': cand.transformation,
					'sampling': cand.sampler,
					'FS': cand.fs_algorithm,
					'ML': clf_name,
					'label': name,
					'inner_score': by_label[name]['inner_score'],
					'roc_auc': metric_values['roc_auc'],
					'pr_auc': metric_values['pr_re_auc'],
					'f1_prediction': metric_values['f1'],
					'accuracy': metric_values['accuracy'],
					'sensitivity': metric_values['re'],
					'specificity': metric_values['specificity'],
					'PPV': metric_values['pr'],
					'NPV': metric_values['NPV'],
					'AP': metric_values['AP'],
					'brier_score': metric_values['brier_score'],
					'log_loss': metric_values['log_loss'],
					'calibration_slope': metric_values['calibration_slope'],
					'calibration_intercept': metric_values['calibration_intercept'],
					'n_features_prediction': n_features_by_label.get(name, np.nan),
					# For post-hoc recalibration (prior correction for resampling) without
					# re-running: the class balance the model was trained on, and whether its
					# probabilities come from the CalibratedClassifierCV fallback (no
					# predict_proba, e.g. Perceptron), which is calibrated on held-out folds at
					# the ORIGINAL prevalence and must not be prior-corrected again.
					'resampled_n_neg': resampled.get(0, 0) if resampled else int((y_outer_train == 0).sum()),
					'resampled_n_pos': resampled.get(1, 0) if resampled else int((y_outer_train == 1).sum()),
					'proba_via_calibration': not hasattr(pipe, 'predict_proba'),
					'prob': metric_values['prob'],
					# the member's own binary call per patient (its predict(), the one its accuracy,
					# sensitivity, specificity, PPV, NPV and F1 above are computed from), same order as ptid
					'pred_binary': ','.join(str(int(v)) for v in y_pred) if y_pred is not None else '',
					'ptid': ','.join(str(p) for p in ptid_outer_test),
				}

				if extra:
					row.update(extra)

				return row

			for name in resdict:
				export_rows.append(_export_row(name, resdict[name], crit, y_pred=predictions[name]['y_pred']))

			# The whole one-SE band, evaluated on outer_test/validation and exported as
			# criterion 'one-se-band' (ensemble_export.one-se-band.tsv) - DESCRIPTIVE ONLY,
			# never used to select anything: it lets any alternative definition of "simplest
			# within one SE" be evaluated later without re-running the search. Band members
			# that are also top-k members are read from the evaluation cache (no extra cost).
			if crit == 'one-se' and one_se_band:

				band_models = {lbl: by_label[lbl]['fitted_pipeline'] for lbl, _ in one_se_band}
				band_res, band_pred = _evaluate_models_cached(
					X_outer_train, X_outer_test, y_outer_test, y_outer_train, band_models,
					FSS=list(X_outer_train.columns), cv=calibration_cv, threads=threads, cache=eval_cache)

				for rank, (lbl, _) in enumerate(one_se_band, start=1):
					if lbl in band_res:
						export_rows.append(_export_row(lbl, band_res[lbl], 'one-se-band', y_pred=band_pred[lbl]['y_pred'], extra={
							'band_rank_by_score': rank,
							'complexity_class': CLASSIFIER_COMPLEXITY.get(by_label[lbl]['classifier'], _UNKNOWN_COMPLEXITY),
							'selected': lbl in selected_labels,
						}))

				log(f'Outer fold {fold_i + 1}, one-se band: {len(band_res)}/{len(one_se_band)} candidate(s) evaluated '
					f'and exported (ensemble_export.one-se-band.tsv, descriptive only)')

			results[crit].append({
				'outer_fold': fold_i,
				'metrics': metrics,
				'selected_labels': selected_labels,
				'n_selected': len(selected_labels),
				'n_used': len(resdict),
			})

			log(f'Outer fold {fold_i + 1}, criterion {crit}: {len(selected_labels)} model(s) selected, '
				f'{len(resdict)} used in the ensemble, outer-test AUC={metrics["roc_auc"]:.4f}')

	clinical_metrics_summary = {}

	for crit in selection_criteria:

		if not pooled_predictions[crit]:

			warn(f'Criterion {crit}: no prediction available across any outer fold, '
				 f'skipping the pooled clinical-metrics/bootstrap summary')
			continue

		# Mean of the threshold(s) actually applied per outer fold (identical across all rows
		# within a fold; with --validation there is exactly one fold, so this IS that fold's
		# threshold). With repeated outer CV, each fold's threshold is estimated from that
		# fold's own training set and can differ slightly fold-to-fold; averaging them for one
		# final pooled threshold is a pragmatic simplification, not a re-estimation on the
		# pooled/test data - still zero leakage, just a coarser summary in that mode.
		pooled_threshold = float(np.mean([r['threshold'] for r in pooled_predictions[crit]]))

		try:

			summary_df, pooled_per_patient = pool_and_summarize_predictions(
				pooled_predictions[crit], n_bootstrap=n_bootstrap, seed=seed, threshold=pooled_threshold)

		except Exception as e:

			warn(f'Criterion {crit}: pooled clinical-metrics/bootstrap summary failed, skipping '
				 f'(everything else in this run - outer_fold_results.tsv, ensemble_export.*.tsv, etc. '
				 f'- is unaffected): {e}')
			continue

		summary_df.insert(0, 'criterion', crit)
		summary_df.insert(1, 'n_patients', pooled_per_patient.shape[0])
		clinical_metrics_summary[crit] = summary_df

		log(f'Criterion {crit}: pooled clinical metrics over {pooled_per_patient.shape[0]} patient(s), '
			f'{n_bootstrap} patient-level bootstrap resample(s) - '
			f'ROC-AUC = {summary_df.loc[summary_df["metric"] == "roc_auc", "point_estimate"].iloc[0]:.4f} '
			f'[{summary_df.loc[summary_df["metric"] == "roc_auc", "ci_lower_95"].iloc[0]:.4f}, '
			f'{summary_df.loc[summary_df["metric"] == "roc_auc", "ci_upper_95"].iloc[0]:.4f}]')

		if plot_dir:

			try:
				plot_calibration_curve(pooled_per_patient['y_true'].values, pooled_per_patient['y_pred_proba'].values,
										os.path.join(plot_dir, crit), label=f'{crit}, pooled across all outer fold(s)')
			except Exception as e:
				warn(f'Criterion {crit}: calibration plot failed: {e}')

	_log_failure_summary(failures, consensus_rows)

	return {'results': results, 'failures': failures, 'n_candidates': len(candidates),
			'ensemble_export_rows': export_rows, 'full_pool_export_rows': full_pool_export_rows,
			'candidate_pool_rows': candidate_pool_rows, 'clinical_metrics_summary': clinical_metrics_summary,
			'search_space_rows': search_space_rows, 'consensus_diagnostics_rows': consensus_rows,
			'full_pool_validation_rows': full_pool_validation_rows,
			'full_pool_validation_ptid': full_pool_validation_ptid}


def save_ensemble_export(export_rows, path, criterion=None):

	'''
	Write NESTOR/PILOT's ensemble_export_rows to a TSV in the exact schema
	ENSEMBLE reads (transformation/sampling/FS/ML/inner_score/prob/ptid),
	so the models NESTOR/PILOT selected and evaluated on each outer fold can be
	re-combined independently with `PYRAMID ENSEMBLE` without re-running the nested CV.

	If criterion is given, only rows for that selection criterion are written;
	otherwise all criteria are written together (with a 'criterion' column to
	distinguish them).
	'''

	df = pd.DataFrame(export_rows)

	if criterion is not None:
		df = df[df['criterion'] == criterion]

	df.to_csv(path, sep='\t', index=False)
	log(f'Wrote {df.shape[0]} model row(s) to {path} (ENSEMBLE-compatible format)')

	return df