import argparse
import sys
import numpy as np
import pandas as pd
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, precision_recall_curve,average_precision_score
from sklearn.metrics import confusion_matrix, brier_score_loss, log_loss, auc
from sklearn.linear_model import LogisticRegression
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from dataclasses import dataclass

from ..utils import log, warn, error, mergeDFs, CustomFormat

@dataclass
class Config:

	OUT: str = ''
	INPUT: str = ''
	metadata_validation: str = ''
	label: str = ''
	validation: str = ''
	ensemble_weighting: str = 'uniform'
	ensemble_temperature: float = 1.0

class TSVEnsemble:
	
	"""
	Ensemble class for combining predictions from TSV file containing model results
	Based on the methodology from https://doi.org/10.1016/j.acra.2023.07.024
	"""
	
	def __init__(self, df: pd.DataFrame, score_column: str = 'roc_auc'):
		
		"""
		Initialize the ensemble with data from TSV file
		
		Args:
			df: DataFrame containing model results with 'prob' column and performance metrics
			score_column: Column name to use for ranking models (default: 'roc_auc')
		"""
		self.df = df.copy()
		self.score_column = score_column
		self.top_models_df = None
		self.top_predictions = None
		
		# Parse predictions from prob column
		self._parse_predictions()
		
	def _parse_predictions(self):
		
		"""Parse the comma-separated probabilities from the 'prob' column"""
		
		predictions_list = []
		
		for idx, row in self.df.iterrows():
			
			try:
				
				prob_str = str(row['prob'])
				
				if prob_str and prob_str != 'nan':
					
					# Parse comma-separated probabilities
					prob_values = [float(x.strip()) for x in prob_str.split(',')]
					predictions_list.append(np.array(prob_values))
				
				else:
					
					warn('Empty or invalid prob for row ' + str(idx))
					predictions_list.append(np.array([]))
			
			except Exception as e:
				
				warn('Could not parse probabilities for row ' + str(idx) + ': ' + str(e))
				predictions_list.append(np.array([]))
		
		self.df['parsed_predictions'] = predictions_list 
		self.df['binary_predictions'] = self.df['parsed_predictions'].apply(
												lambda arr: (arr > 0.5).astype(int))

		# Remove rows with empty predictions
		valid_mask = self.df['parsed_predictions'].apply(lambda x: len(x) > 0)
		self.df = self.df[valid_mask].reset_index(drop=True)

		# Use all models directly
		self.top_models_df = self.df
		self.top_predictions = list(self.df['parsed_predictions'])
		self.top_model_names = [f'Model_{i}' for i in range(len(self.df))]

		log('Successfully parsed predictions for ' + str(len(self.df)) + ' models')

	@classmethod
	def from_predictions(cls, predictions: dict, scores: dict = None, score_column: str = 'score',
						  metadata: dict = None, per_model_metrics: dict = None,
						  weighting: str = 'uniform', temperature: float = 1.0):

		'''
		Build an ensemble directly from in-memory predicted probabilities, bypassing the TSV file
		and its comma-separated string parsing entirely. Intended for use by NESTOR/PILOT, which
		already hold per-model probability arrays in memory (e.g. from PREDICT.evaluate_models'
		"predictions" output) and need to combine them fold-by-fold without touching disk.

		Parameters
		----------
		predictions : dict mapping model name -> 1D array-like of predicted probabilities
		              (positive class) for the same set of samples.
		scores : optional dict mapping model name -> a scalar ranking score (e.g. the inner-CV
		         score used to select that model). Stored in score_column; filled with NaN for
		         any model not present in scores. Not required for get_ensemble_predictions()/
		         evaluate_ensemble()/majority_voting(), only for methods that rank/display by score,
		         or when weighting != 'uniform' (see below).
		score_column : name under which the scores are stored (default 'score').
		metadata : optional dict mapping model name -> {'ML': ..., 'FS': ..., 'transformation': ...,
		           'sampling': ...}. Populates the same columns plot_ensemble_analysis() already
		           knows how to summarise (model-type pie chart, FS-method bar chart) - without it,
		           those panels just show "not available" placeholders.
		per_model_metrics : optional dict mapping model name -> {'accuracy':, 'pr':, 're':,
		           'f1_prediction':, 'roc_auc':, 'AP':, 'specificity':, 'NPV':, 'brier_score':,
		           'log_loss':, 'pr_auc':, 'calibration_slope':, 'calibration_intercept':}.
		           Required for create_performance_summary_table()'s "median of top models"
		           columns to be populated instead of NaN.
		weighting : how get_ensemble_predictions() combines the individual model predictions -
		           'uniform' (default, plain mean - unweighted, same behaviour as before this
		           parameter existed), 'linear' (weight proportional to score_column, i.e. to
		           inner_score), or 'softmax' (weight proportional to exp(score/temperature) -
		           sharper than 'linear', pushes weight further towards the higher-scoring models).
		           Falls back to 'uniform' with a warning if any model's score is missing/NaN, or
		           if all scores are non-positive under 'linear' (nothing to weight by).
		temperature : only used when weighting='softmax'. Smaller values make the weighting more
		           aggressive (closer to "winner takes all" among the highest-scoring models);
		           larger values make it closer to uniform.
		'''

		names = list(predictions.keys())

		obj = cls.__new__(cls)

		obj.df = pd.DataFrame({
			'model_name': names,
			score_column: [scores.get(n, np.nan) if scores else np.nan for n in names],
		})

		if metadata:

			for col in ('ML', 'FS', 'transformation', 'sampling'):

				if any(col in metadata.get(n, {}) for n in names):
					obj.df[col] = [metadata.get(n, {}).get(col, 'unknown') for n in names]

		if per_model_metrics:

			for col in ('accuracy', 'pr', 're', 'f1_prediction', 'roc_auc', 'AP', 'specificity', 'NPV',
						'brier_score', 'log_loss', 'pr_auc', 'calibration_slope', 'calibration_intercept'):

				if any(col in per_model_metrics.get(n, {}) for n in names):
					obj.df[col] = [per_model_metrics.get(n, {}).get(col, np.nan) for n in names]

		obj.score_column = score_column
		obj.weighting = weighting
		obj.temperature = temperature
		obj.df['parsed_predictions'] = [np.asarray(predictions[n]) for n in names]
		obj.df['binary_predictions'] = obj.df['parsed_predictions'].apply(lambda arr: (arr > 0.5).astype(int))

		obj.top_models_df = obj.df
		obj.top_predictions = list(obj.df['parsed_predictions'])
		obj.top_model_names = names

		log('Successfully built in-memory ensemble for ' + str(len(names)) + ' models')

		return obj

	def _ensemble_weights(self) -> np.ndarray:

		'''
		Weight vector for get_ensemble_predictions(), same order as self.top_predictions/
		self.top_model_names. Always returns a valid, non-negative, sum-to-1 vector - falls
		back to uniform (with a warning) for any condition that would make score-based
		weighting ill-defined, rather than raising or silently producing NaN weights.
		'''

		n = len(self.top_predictions)
		weighting = getattr(self, 'weighting', 'uniform')

		if weighting == 'uniform':
			return np.full(n, 1.0 / n)

		scores = np.asarray(self.top_models_df[self.score_column].values, dtype=float)

		if np.isnan(scores).any():
			warn(f"ensemble weighting='{weighting}' requested but {np.isnan(scores).sum()} model(s) "
				 f"have no score - falling back to uniform weighting for this ensemble")
			return np.full(n, 1.0 / n)

		if weighting == 'linear':

			scores_clipped = np.clip(scores, 0, None)

			if scores_clipped.sum() <= 0:
				warn("ensemble weighting='linear' requested but all scores are <= 0 - "
					 "falling back to uniform weighting for this ensemble")
				return np.full(n, 1.0 / n)

			return scores_clipped / scores_clipped.sum()

		elif weighting == 'softmax':

			temperature = getattr(self, 'temperature', 1.0) or 1.0
			z = scores / temperature
			z = z - z.max()  # numerically stable softmax
			exp_z = np.exp(z)

			return exp_z / exp_z.sum()

		else:

			warn(f"Unknown ensemble weighting '{weighting}' - falling back to uniform")
			return np.full(n, 1.0 / n)

	def get_ensemble_predictions(self) -> np.ndarray:
		
		"""
		Generate ensemble predictions by combining posterior probabilities across the top
		models - a plain (unweighted) average by default, or a weighted average if this
		object was built with weighting='linear'/'softmax' (see from_predictions()).
		
		Returns:
			Combined posterior probabilities from top models
		"""
		
		if self.top_predictions is None:
			
			error("No valid predictions available")
			sys.exit(1)

		if not self.top_predictions:
			
			error("No valid predictions available for ensemble")
			sys.exit(1)
		
		# Check if all predictions have the same length
		lengths = [len(pred) for pred in self.top_predictions]
		
		if len(set(lengths)) > 1:

			warn('Predictions have different lengths: ' + str(set(lengths)))
			
			# Use minimum length to make them compatible
			min_length = min(lengths)
			self.top_predictions = [pred[:min_length] for pred in self.top_predictions]
			warn('Truncated all predictions to length ' + str(min_length))
		
		# Combine the posterior probabilities - weighted average (weights sum to 1, so this
		# is np.mean's weighted generalisation; uniform weighting reduces to exactly the old
		# np.mean(self.top_predictions, axis=0) behaviour).
		weights = self._ensemble_weights()
		ensemble_predictions = np.average(np.asarray(self.top_predictions), axis=0, weights=weights)
		self.ensemble_predictions = ensemble_predictions
		
		log('Generated ensemble predictions from ' + str(len(self.top_predictions)) + ' models '
			f"(weighting='{getattr(self, 'weighting', 'uniform')}')")
		log('Ensemble prediction shape: ' + str(ensemble_predictions.shape))
		log('Prediction range: [' + f'{ensemble_predictions.min():.4f}' + ', ' + f'{ensemble_predictions.max():.4f}' + ']')

		return ensemble_predictions

	def majority_voting(self) -> np.ndarray:

		'''
		Combine top-model binary predictions by majority vote.
		In the case of a tie the ensemble's averaged posterior probability
		is used as the tiebreaker (threshold 0.5).
		Returns a binary array of shape (n_samples,).
		'''

		binary = list(self.top_models_df['binary_predictions'])

		# Step 1: Stack arrays to shape (n_samples, 28)
		stacked = np.stack(binary)

		# Step 2: Count 1s along axis=0
		sum_ones = np.sum(stacked, axis=0)
		n_arrays = stacked.shape[0]
		half = n_arrays / 2

		# Step 3: Initialize result array
		majority_vote = np.zeros(stacked.shape[1], dtype=int)

		# Step 4: Logic
		# Where 1s are majority
		majority_vote[sum_ones > half] = 1

		# Where it's a tie, use fallback array thresholding
		ties = sum_ones == half
		majority_vote[ties] = (self.ensemble_predictions[ties] > 0.5).astype(int)

		self.majority_vote = majority_vote

		return majority_vote

	def evaluate_ensemble(self, y_true: np.ndarray) -> Dict[str, float]:
		"""
		Evaluate ensemble performance
		
		Args:
			y_true: True labels
			
		Returns:
			Dictionary of performance metrics
		"""
		ensemble_pred = self.get_ensemble_predictions()
		
		# Handle different prediction formats
		if len(ensemble_pred) != len(y_true):

			warn('Prediction length (' + str(len(ensemble_pred)) + ') != y_true length (' + str(len(y_true)) + ')')
			min_len = min(len(ensemble_pred), len(y_true))
			ensemble_pred = ensemble_pred[:min_len]
			y_true = y_true[:min_len]
		
		# Fixed 0.5 threshold - not chosen by looking at y_true, same reasoning as
		# engine.py's run_nested_cv (see there for the full rationale).
		y_pred_binary = (ensemble_pred >= 0.5).astype(int)
		
		metrics = {}
		
		try:
			metrics['accuracy'] = accuracy_score(y_true, y_pred_binary)
			metrics['precision'] = precision_score(y_true, y_pred_binary)#, average='weighted', zero_division=0)
			metrics['recall'] = recall_score(y_true, y_pred_binary)#, average='weighted', zero_division=0)
			metrics['f1_score'] = f1_score(y_true, y_pred_binary)#, average='weighted', zero_division=0)
			# NOTE: was average_precision_score(y_true, y_pred_binary) - AP is defined over
			# continuous scores, not binarized predictions; passing y_pred_binary silently
			# gave a degenerate value (equivalent to precision at a single operating point,
			# not a true area under the PR curve). Fixed to use ensemble_pred, matching how
			# AP is computed everywhere else in this codebase (PREDICT.evaluate_models,
			# engine._clinical_metrics_from_predictions).
			metrics['AP']= average_precision_score(y_true, ensemble_pred)

			tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
			metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else np.nan
			metrics['NPV'] = tn / (tn + fn) if (tn + fn) > 0 else np.nan

			metrics['brier_score'] = brier_score_loss(y_true, ensemble_pred)
			metrics['log_loss'] = log_loss(y_true, ensemble_pred, labels=[0, 1])

			# ROC-AUC using probabilities
			if np.max(ensemble_pred) <= 1.0 and np.min(ensemble_pred) >= 0.0:
				
				metrics['roc_auc'] = roc_auc_score(y_true, ensemble_pred)

				precision_curve, recall_curve, _ = precision_recall_curve(y_true, ensemble_pred)
				metrics['pr_auc'] = auc(recall_curve, precision_curve)

				# Calibration slope/intercept: same pragmatic single-fit logistic regression
				# on logit(ensemble_pred) used everywhere else in the codebase (see
				# engine._clinical_metrics_from_predictions for the full rationale - no
				# statsmodels dependency). Ideal values: slope=1, intercept=0.
				try:
					eps = 1e-6
					p_clipped = np.clip(ensemble_pred, eps, 1 - eps)
					logit_p = np.log(p_clipped / (1 - p_clipped)).reshape(-1, 1)
					cal_model = LogisticRegression(C=1e6, solver='lbfgs')
					cal_model.fit(logit_p, y_true)
					metrics['calibration_slope'] = cal_model.coef_[0][0]
					metrics['calibration_intercept'] = cal_model.intercept_[0]
				except Exception:
					metrics['calibration_slope'] = np.nan
					metrics['calibration_intercept'] = np.nan
			
			else:
				
				warn('Predictions not in [0,1] range, skipping ROC-AUC/PR-AUC/calibration')
				metrics['roc_auc'] = np.nan
				metrics['pr_auc'] = np.nan
				metrics['calibration_slope'] = np.nan
				metrics['calibration_intercept'] = np.nan
				
		except Exception as e:
			
			warn('Could not calculate some metrics: ' + str(e))
			
		return metrics
	
	def get_top_models_info(self) -> pd.DataFrame:
		"""
		Get information about the selected top models
		
		Returns:
			DataFrame with information about top models
		"""
		if self.top_models_df is None:
			
			error("No valid predictions available")
			sys.exit(1)
		info_cols = ['Analysis_prediction', self.score_column, 'ML', 'FS', 'transformation', 
					'sampling', 'n_features_prediction', 'f1_prediction', 'accuracy']
		available_cols = [col for col in info_cols if col in self.top_models_df.columns]
		
		return self.top_models_df[available_cols].copy()
	
	def plot_ensemble_analysis(self, y_true: np.ndarray = None, figsize: Tuple[int, int] = (20, 17),save_path: str = None):
		"""
		Create comprehensive visualization of ensemble analysis
		
		Args:
			y_true: True labels for evaluation plots (optional)
			figsize: Figure size for the plots
		"""
		if self.top_models_df is None:
			
			error("No valid predictions available")
			sys.exit(1)
		
		# Set up the plot style
		plt.style.use('default')
		fig = plt.figure(figsize=figsize)
		
		# Create subplot layout
		if y_true is not None:
			gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
		else:
			gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
		
		# 1. Score distribution of all models vs top models
		ax1 = fig.add_subplot(gs[0, 0])
		self._plot_score_distribution(ax1)
		
		# 2. Model type distribution in top models
		ax2 = fig.add_subplot(gs[0, 1])
		self._plot_model_types(ax2)
		
		# 3. Feature selection methods in top models
		ax3 = fig.add_subplot(gs[0, 2])
		self._plot_feature_selection(ax3)
		
		# 4. Prediction distribution
		ax4 = fig.add_subplot(gs[1, 0])
		self._plot_prediction_distribution(ax4)
		
		# 5. Individual vs ensemble predictions
		ax5 = fig.add_subplot(gs[1, 1])
		self._plot_individual_vs_ensemble(ax5)
		
		# 6. Top model scores
		ax6 = fig.add_subplot(gs[1, 2])
		self._plot_top_model_scores(ax6)
		
		if y_true is not None:
			ensemble_pred = self.get_ensemble_predictions()
			
			# Ensure same length
			min_len = min(len(ensemble_pred), len(y_true))
			ensemble_pred = ensemble_pred[:min_len]
			y_true = y_true[:min_len]
			
			# 7. ROC Curve
			ax7 = fig.add_subplot(gs[2, 0])
			self._plot_roc_curve(ax7, y_true, ensemble_pred)
			
			# 8. Precision-Recall Curve
			ax8 = fig.add_subplot(gs[2, 1])
			self._plot_precision_recall_curve(ax8, y_true, ensemble_pred)
			
			# 9. Prediction vs True labels
			ax9 = fig.add_subplot(gs[2, 2])
			self._plot_predictions_vs_truth(ax9, y_true, ensemble_pred)
		
		plt.suptitle(f'Ensemble Analysis: Top {len(self.top_predictions)} Models', 
					 fontsize=16, fontweight='bold')
		plt.tight_layout(rect=[0, 0, 1, 0.97])
		
		if save_path:
	
			plt.savefig(save_path + '/' + 'ensemble_analysis.pdf')
			
		else:
	
			plt.show()
	
	def _plot_score_distribution(self, ax):
		"""Plot distribution of scores for all models vs top models"""
		ax.hist(self.df[self.score_column], bins=30, alpha=0.6, label='All Models', color='lightblue')
		ax.hist(self.top_models_df[self.score_column], bins=20, alpha=0.8, label=f'Top {len(self.top_models_df)}', color='darkblue')
		ax.set_xlabel(f'{self.score_column.upper()} Score')
		ax.set_ylabel('Frequency')
		ax.set_title('Score Distribution')
		ax.legend()
		ax.grid(True, alpha=0.3)
	
	def _plot_model_types(self, ax):
		"""Plot distribution of ML model types in top models"""
		if 'ML' in self.top_models_df.columns:
			ml_counts = self.top_models_df['ML'].value_counts()
			colors = plt.cm.Set3(np.linspace(0, 1, len(ml_counts)))
			wedges, texts, autotexts = ax.pie(ml_counts.values, labels=ml_counts.index, autopct='%1.1f%%', colors=colors)
			ax.set_title('ML Model Types in Top Models')
		else:
			ax.text(0.5, 0.5, 'ML column not available', ha='center', va='center', transform=ax.transAxes)
			ax.set_title('ML Model Types')
	
	def _plot_feature_selection(self, ax):
		"""Plot distribution of feature selection methods in top models"""
		if 'FS' in self.top_models_df.columns:
			fs_counts = self.top_models_df['FS'].value_counts()
			colors = plt.cm.Set2(np.linspace(0, 1, len(fs_counts)))
			ax.bar(range(len(fs_counts)), fs_counts.values, color=colors)
			ax.set_xticks(range(len(fs_counts)))
			ax.set_xticklabels(fs_counts.index, rotation=45, ha='right')
			ax.set_ylabel('Count')
			ax.set_title('Feature Selection Methods')
		else:
			ax.text(0.5, 0.5, 'FS column not available', ha='center', va='center', transform=ax.transAxes)
			ax.set_title('Feature Selection Methods')
	
	def _plot_prediction_distribution(self, ax):
		"""Plot distribution of ensemble predictions"""
		ensemble_pred = self.get_ensemble_predictions()
		ax.hist(ensemble_pred, bins=30, alpha=0.7, color='green', edgecolor='black')
		ax.axvline(0.5, color='red', linestyle='--', linewidth=2, label='Decision Threshold (0.5)')
		ax.set_xlabel('Ensemble Prediction Probability')
		ax.set_ylabel('Frequency')
		ax.set_title('Ensemble Prediction Distribution')
		ax.legend()
		ax.grid(True, alpha=0.3)
	
	def _plot_individual_vs_ensemble(self, ax):
		"""Plot individual model predictions vs ensemble"""
		if len(self.top_predictions) > 10:
			# Sample 10 random models for visualization
			rng = np.random.default_rng(42)
			sample_idx = rng.choice(len(self.top_predictions), 10, replace=False)
			sample_predictions = [self.top_predictions[i] for i in sample_idx]
			sample_names = [self.top_model_names[i] for i in sample_idx]
		else:
			sample_predictions = self.top_predictions
			sample_names = self.top_model_names
		
		ensemble_pred = self.get_ensemble_predictions()
		
		# Plot first few samples
		n_samples = min(100, len(ensemble_pred))
		x = range(n_samples)
		
		# Plot individual models (faded)
		for i, pred in enumerate(sample_predictions):
			ax.plot(x, pred[:n_samples], alpha=0.3, linewidth=0.5, color='gray')
		
		# Plot ensemble (bold)
		ax.plot(x, ensemble_pred[:n_samples], color='red', linewidth=2, label='Ensemble')
		ax.set_xlabel('Sample Index')
		ax.set_ylabel('Prediction Probability')
		ax.set_title('Individual Models vs Ensemble Predictions')
		ax.legend()
		ax.grid(True, alpha=0.3)
	
	def _plot_top_model_scores(self, ax):
		"""Plot scores of top models"""
		scores = self.top_models_df[self.score_column].values
		x = range(len(scores))
		ax.plot(x, scores, 'o-', color='purple', markersize=4)
		ax.set_xlabel('Model Rank')
		ax.set_ylabel(f'{self.score_column.upper()} Score')
		ax.set_title(f'Top {len(scores)} Model Scores')
		ax.grid(True, alpha=0.3)
	
	def _plot_roc_curve(self, ax, y_true, ensemble_pred):
		"""Plot ROC curve"""
		try:
			fpr, tpr, _ = roc_curve(y_true, ensemble_pred)
			roc_auc = roc_auc_score(y_true, ensemble_pred)
			
			ax.plot(fpr, tpr, color='darkorange', lw=2, 
				   label=f'ROC Curve (AUC = {roc_auc:.3f})')
			ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
			ax.set_xlim([0.0, 1.0])
			ax.set_ylim([0.0, 1.05])
			ax.set_xlabel('False Positive Rate')
			ax.set_ylabel('True Positive Rate')
			ax.set_title('ROC Curve')
			ax.legend(loc="lower right")
			ax.grid(True, alpha=0.3)
		except Exception as e:
			ax.text(0.5, 0.5, f'ROC curve error: {str(e)}', ha='center', va='center', transform=ax.transAxes)
	
	def _plot_precision_recall_curve(self, ax, y_true, ensemble_pred):
		"""Plot Precision-Recall curve"""
		try:
			precision, recall, _ = precision_recall_curve(y_true, ensemble_pred)
			
			ax.plot(recall, precision, color='blue', lw=2, label='PR Curve')
			ax.set_xlim([0.0, 1.0])
			ax.set_ylim([0.0, 1.05])
			ax.set_xlabel('Recall')
			ax.set_ylabel('Precision')
			ax.set_title('Precision-Recall Curve')
			ax.legend(loc="lower left")
			ax.grid(True, alpha=0.3)
		except Exception as e:
			ax.text(0.5, 0.5, f'PR curve error: {str(e)}', ha='center', va='center', transform=ax.transAxes)
	
	def _plot_predictions_vs_truth(self, ax, y_true,ensemble_pred): #
		"""Plot predictions vs true labels"""
		# Create bins for visualization
		# Fixed 0.5 threshold, same reasoning as evaluate_ensemble() above - this is
		# only for the plot's visual grouping, but the same leakage principle applies.
		y_pred_binary = (ensemble_pred >= 0.5).astype(int)
		
		# Scatter plot with jitter
		jitter = 0.1
		# local seeded generator (as for the model sample above): the plot is identical
		# at every run and the global numpy random state is not touched
		y_true_jitter = y_true + np.random.default_rng(42).normal(0, jitter, len(y_true))
		
		colors = ['red' if yt != yp else 'green' for yt, yp in zip(y_true, y_pred_binary)]
		ax.scatter(ensemble_pred, y_true_jitter, c=colors, alpha=0.6, s=20)
		
		#ax.axvline(0.5, color='black', linestyle='--', alpha=0.7, label='Decision Threshold')
		ax.set_xlabel('Ensemble Prediction Probability')
		ax.set_ylabel('True Label (with jitter)')
		ax.set_title('Predictions vs True Labels')
		ax.set_ylim([-0.5, 1.5])
		ax.legend(['Correct', 'Incorrect', 'Threshold'])
		ax.grid(True, alpha=0.3)
	
def create_performance_summary_table(ensemble: TSVEnsemble, y_true: np.ndarray) -> pd.DataFrame:
	
	"""
	Create a performance summary table comparing:
	- Ensemble's overall performance
	- Median performance of top individual models (from top_models_df)

	Args:
		ensemble: TSVEnsemble instance
		y_true: Ground truth labels

	Returns:
		pd.DataFrame: Summary with metrics from ensemble and median of top models
	"""
	
	if ensemble.top_models_df is None:
		
		error("No valid predictions available")
		sys.exit(1)

	# Evaluate ensemble predictions
	ensemble_metrics = ensemble.evaluate_ensemble(y_true)

	# Mapping: Ensemble metric name -> column in top_models_df
	metric_column_map = {
		'accuracy': 'accuracy',
		'precision': 'pr',
		'recall': 're',
		'f1_score': 'f1_prediction',
		'roc_auc': 'roc_auc',
		'AP' : 'AP',
		'specificity': 'specificity',
		'NPV': 'NPV',
		'brier_score': 'brier_score',
		'log_loss': 'log_loss',
		'pr_auc': 'pr_auc',
		'calibration_slope': 'calibration_slope',
		'calibration_intercept': 'calibration_intercept',
	}

	# Compute median metrics from top models
	model_medians = {}
	
	for metric, col in metric_column_map.items():
		
		if col in ensemble.top_models_df.columns:
			
			model_medians[metric] = ensemble.top_models_df[col].median()
		
		else:
			
			model_medians[metric] = np.nan

	# Create summary DataFrame
	summary_df = pd.DataFrame({
		'Metric': list(ensemble_metrics.keys()),
		'Ensemble': [ensemble_metrics[k] for k in ensemble_metrics],
		'Median_Top_Models': [model_medians[k] for k in ensemble_metrics]
	})

	return summary_df

def run(parser,args):

	'''
	Check arguments, run functions
	'''

	cfg = Config(
		INPUT=args.input,
		OUT=args.output,
		metadata_validation=args.metadata_validation,
		label=args.label,
		validation=args.validation,
		ensemble_weighting=args.ensemble_weighting,
		ensemble_temperature=args.ensemble_temperature,
	)

	if not os.path.exists(cfg.OUT):

		try:

			os.makedirs(cfg.OUT)

		except Exception as e:

			error('Cannot create the output folder: ' + str(e))
			sys.exit(1)

	else:

		if not os.access(os.path.abspath(cfg.OUT),os.W_OK):

			error('Missing write permissions on the output folder')
			sys.exit(1)
			
		elif os.listdir(os.path.abspath(cfg.OUT)):

			error('The output folder is not empty: specify another output folder or clean the current one')
			sys.exit(1)

	log('Loading data from ' + cfg.INPUT)

	try:

		export = pd.read_csv(cfg.INPUT, sep='\t')

	except Exception as e:

		error('TSV ' + cfg.INPUT + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
		sys.exit(1)

	if 'prob' not in export.columns:

		error("'prob' column not found in " + cfg.INPUT + ': expected an ensemble_export.*.tsv written by NESTOR, PILOT or PREDICT')
		sys.exit(1)

	# The score the models are weighed by (and plotted with) is their INNER score: the CV score, computed on
	# the training set only. Scores measured on the validation set must never weigh the models, because the
	# ensemble is evaluated on those very samples.
	if 'inner_score' in export.columns:

		score_column = 'inner_score'

	elif cfg.ensemble_weighting != 'uniform':

		error('--ensemble-weighting ' + cfg.ensemble_weighting + ' needs an inner_score column (the CV score of each model, written by NESTOR, PILOT and PREDICT): it must not come from the validation set')
		sys.exit(1)

	else:

		score_column = 'roc_auc'		# only shown in the plots; recomputed below from the probabilities

	ensemble = TSVEnsemble(export, score_column)
	ensemble.weighting = cfg.ensemble_weighting
	ensemble.temperature = cfg.ensemble_temperature

	try:

		dataframe_finalTest = pd.read_csv(cfg.validation, sep='\t', index_col='ptid') #sampled 
		dataframe_finalTest = dataframe_finalTest.drop(columns=[col for col in dataframe_finalTest.columns if "extraction_ID" in col or "diagnostics" in col])
		dataframe_finalTest = dataframe_finalTest.select_dtypes(include=['number'])
		dataframe_finalTest.dropna(inplace=True)

	except Exception as e:

		error('TSV ' + cfg.validation + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
		sys.exit(1)

	try:

		metadata_validation = pd.read_csv(cfg.metadata_validation, sep='\t', index_col='ptid')

	except Exception as e:

		error('TSV ' + cfg.metadata_validation + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
		sys.exit(1)


	validation = mergeDFs(dataframe_finalTest, metadata_validation[cfg.label])
	validation.dropna(inplace=True)
	y_all = validation[cfg.label]
	y_all.index = y_all.index.astype(str)

	sizes = sorted({len(p) for p in ensemble.df['parsed_predictions']})

	if len(sizes) != 1:

		error('The models have probabilities for a different number of samples (' + ', '.join(str(n) for n in sizes) + '): ENSEMBLE needs models evaluated on the same samples')
		sys.exit(1)

	if 'ptid' in ensemble.df.columns:

		# the table says which samples the probabilities refer to, and in which order: align by id
		id_lists = {tuple(str(row).split(',')) for row in ensemble.df['ptid']}

		if len(id_lists) != 1:

			error('The rows refer to different samples (e.g. different outer folds): ENSEMBLE needs models evaluated on the same samples, such as the single validation set of NESTOR, PILOT or PREDICT')
			sys.exit(1)

		ids = list(id_lists.pop())
		missing = [i for i in ids if i not in y_all.index]

		if missing or len(ids) != sizes[0]:

			error('The ptid of the table do not match the validation set: ' + str(len(missing)) + ' of ' + str(len(ids)) + ' not found in --validation/--metadata-validation (the models have ' + str(sizes[0]) + ' probabilities each)')
			sys.exit(1)

		y_true = y_all.loc[ids]

	else:

		if len(y_all) != sizes[0]:

			error('The validation set has ' + str(len(y_all)) + ' samples but the models have ' + str(sizes[0]) + ' probabilities each')
			sys.exit(1)

		warn('The table has no ptid column: it cannot be checked that the validation samples are the same, and in the same order, as the ones the probabilities refer to')
		y_true = y_all

	# Per-model metrics are recomputed from each model's probabilities and the validation labels, with the
	# same fixed 0.5 threshold as the ensemble: nothing measured elsewhere is read from the table.
	from .._engine import engine

	per_model = [engine._clinical_metrics_from_predictions(y_true.values, p, threshold=0.5) for p in ensemble.df['parsed_predictions']]

	for column, source in (('accuracy', 'accuracy'), ('pr', 'PPV'), ('re', 'sensitivity'), ('f1_prediction', 'F1'), ('roc_auc', 'roc_auc'),
						   ('specificity', 'specificity'), ('NPV', 'NPV'), ('brier_score', 'brier_score'), ('log_loss', 'log_loss'), ('pr_auc', 'pr_auc'),
						   ('calibration_slope', 'calibration_slope'), ('calibration_intercept', 'calibration_intercept')):

		ensemble.df[column] = [m[source] for m in per_model]

	ensemble.df['AP'] = [average_precision_score(y_true.values, p) for p in ensemble.df['parsed_predictions']]

	name_columns = [c for c in ('transformation', 'sampling', 'FS', 'ML') if c in ensemble.df.columns]

	if name_columns:

		ensemble.df['pipeline'] = ensemble.df[name_columns].astype(str).agg('_'.join, axis=1)
		ensemble.top_model_names = list(ensemble.df['pipeline'])

	log('Ensemble of ' + str(ensemble.df.shape[0]) + ' pipelines by averaging their posterior probabilities')

	# Step Get ensemble predictions
	final_predictions =ensemble.get_ensemble_predictions()

	#store results
	y_pred_binary = (final_predictions >= 0.5).astype(int)		# fixed 0.5, as in evaluate_ensemble: never chosen by looking at y_true
	# one row per validation sample (identifier as index): true label, ensemble probability, binary call and
	# threshold - same columns as NESTOR/PILOT's tables/<criterion>/outer_fold_N/table_pred.tsv
	table_pred = pd.DataFrame({'y_true': y_true.values, 'y_prob': np.asarray(final_predictions, dtype=float),
							   'y_pred_binary': np.asarray(y_pred_binary, dtype=int), 'threshold': 0.5},
							  index=pd.Index([str(i) for i in y_true.index], name='ptid'))
	table_pred.to_csv(os.path.join(cfg.OUT, 'table_pred.tsv'), sep='\t')

	# Evaluate the ensemble
	if y_true is not None:
		
		metrics = ensemble.evaluate_ensemble(y_true)
		log('Top ' + str(ensemble.df.shape[0]) + ' Ensemble Performance')
		
		for metric, value in metrics.items():
			
			log(str(metric) + ': ' + f'{value:.4f}')

	# Create comprehensive visualizations
	# With true labels (if you have them)
	ensemble.plot_ensemble_analysis(y_true=y_true,figsize=(30,30),save_path=cfg.OUT)

	# Get performance summary table
	log('Writing summary output')
	summary = create_performance_summary_table(ensemble, y_true=y_true)
	summary.to_csv(cfg.OUT + "/" + "summary_table.tsv",sep="\t", index=None)

	sys.exit(0)