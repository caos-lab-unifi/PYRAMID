import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib
import os
from sklearn.metrics import roc_curve
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_score, recall_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import log_loss
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import average_precision_score
from sklearn.metrics import auc
from sklearn.metrics import brier_score_loss
import warnings
from sklearn.utils import shuffle, check_random_state
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import RepeatedStratifiedKFold
from dataclasses import dataclass

from ..utils import log, warn, error, mergeDFs, CustomFormat

# FS.FindNfeatures writes this rank (fillna) instead of NA for 'not selected by this algorithm' in
# FSS_dataframe*.tsv / results.parameters.selected.tsv; FS.results.tsv uses NA.
NOT_SELECTED_RANK = 9999


@dataclass
class Config:

	INPUT: str = ''
	validation: str = ''
	OUT: str = ''
	label: str = ''
	feature_selection: str = ''
	tunedir: str = ''
	additional_training: str = ''
	additional_validation: str = ''
	metadata_validation: str = ''
	metadata_training: str = ''
	permutation: bool = False
	n_perm: int = None
	verbose: bool = False
	seed: int = None
	n_splits: int = None
	n_repeats: int = None
	selection_criteria: list = None
	transformation: str = 'unknown'
	sampling: str = 'unknown'

def permutation_test(Xtrain, Xtest, ytest, ytrain, model, FSS, metric=f1_score, n_permutations=100, random_state=None):

	'''
	Assess model significance via a permutation test.
	Fits the model on true labels, records the original metric score, then
	repeats fitting on randomly shuffled labels n_permutations times.
	Returns the original score, the array of permuted scores, and the
	permutation p-value (k+1)/(n+1), k = permuted scores >= original score.
	'''

	# Train the model on the true labels and calculate the performance metric
	model.fit(Xtrain[FSS], ytrain)
	y_pred = model.predict(Xtest[FSS])
	original_score = metric(ytest, y_pred)
	
	# Initialize an array to store the scores of the permuted datasets
	permuted_scores = np.zeros(n_permutations)

	# One generator for the whole test: shuffle(..., random_state=<int>) returns the SAME permutation
	# at every call, so a fixed seed has to seed a generator that advances, not each shuffle.
	# random_state=None keeps the previous behaviour (numpy's global generator, i.e. random).
	rng = check_random_state(random_state)
	
	for i in range(n_permutations):
		
		# Randomize (shuffle) the labels
		y_train_permuted = shuffle(ytrain, random_state=rng)
		
		# Train the model on the permuted labels
		model.fit(Xtrain[FSS], y_train_permuted)
		y_pred_permuted = model.predict(Xtest[FSS])
		
		# Calculate the performance metric for the permuted data
		permuted_scores[i] = metric(ytest, y_pred_permuted)
	
	# p-value with the +1 correction (Phipson & Smyth 2010): the observed labelling counts as one
	# of the permutations, so p is never 0 and its smallest value is 1/(n_permutations+1)
	p_value = (np.sum(permuted_scores >= original_score) + 1) / (n_permutations + 1)
	
	return original_score, permuted_scores, p_value


def plot_ROC_curve(pos_probs, ytest, clf, outdir):

	'''
	Plot the ROC curve for a classifier against a no-skill baseline and
	save the figure to <clf>_roc_curve.pdf in outdir.
	'''

	# plot no skill roc curve
	plt.plot([0, 1], [0, 1], linestyle='--', label='No Skill')
	# calculate roc curve for model
	fpr, tpr, _ = roc_curve(ytest, pos_probs)
	# plot model roc curve
	plt.plot(fpr, tpr, marker='.', label='Logistic')
	# axis labels
	plt.xlabel('False Positive Rate')
	plt.ylabel('True Positive Rate')
	# show the legend
	plt.legend()

	plt.savefig(outdir + "/" + clf + "_roc_curve.pdf")
	plt.clf()


def plot_PR_curve(pos_probs, ytest, ytrain, clf, outdir):

	'''
	Plot the precision-recall curve for a classifier against a no-skill
	baseline (positive class prevalence) and save the figure to
	<clf>_pr_curve.pdf in outdir.
	'''

	# calculate the no skill line as the proportion of the positive class
	no_skill = len(ytrain[ytrain==1]) / len(ytrain)
	# plot the no skill precision-recall curve
	plt.plot([0, 1], [no_skill, no_skill], linestyle='--', label='No Skill')
	# calculate model precision-recall curve
	precision, recall, _ = precision_recall_curve(ytest, pos_probs)
	# plot the model precision-recall curve
	plt.plot(recall, precision, marker='.', label='Logistic')
	# axis labels
	plt.xlabel('Recall')
	plt.ylabel('Precision')
	# show the legend
	plt.legend()

	plt.savefig(outdir + "/" + clf + "_pr_curve.pdf")
	plt.clf()

def evaluate_models(Xtrain, Xtest, ytest, ytrain, models, FSS, cv, permutation=False, n_perm=100, strict=True, random_state=None):

	'''
	Pure, in-memory evaluation of a set of already-fitted classifiers. No file I/O, no plotting.

	Parameters
	----------
	models : dict mapping a model name -> fitted estimator (already .fit() on Xtrain[FSS], ytrain)
	strict : if True, a prediction failure is fatal (error() + sys.exit(1)), matching the historical
	         standalone PREDICT behaviour. If False, a failing model is skipped with a warning and
	         evaluation continues with the remaining models — required for use inside NESTOR/PILOT,
	         where a single candidate failing across thousands of fold iterations must not abort the run.
	random_state : seed of the permutation test (an int gives the same permutations at every run; None = random)

	Returns
	-------
	resdict : dict mapping model name -> list of metric values, in the same order as metrics_
	          (accuracy, pr, re, f1, AP, roc_auc, pr_re_auc, log_loss, MAE, MSE, specificity,
	          NPV, brier_score, calibration_slope, calibration_intercept, prob[, original_score,
	          mean_permuted_score, p_value, permuted_scores if permutation=True])
	predictions : dict mapping model name -> {'y_pred': ..., 'yhat': ...}, for downstream use
	              (e.g. ENSEMBLE averaging) without needing to re-read or re-predict anything.
	metrics_ : list of column names matching resdict's value order, for building a DataFrame.
	'''

	metrics_ = ['accuracy', 'pr', 're', 'f1', 'AP', 'roc_auc', 'pr_re_auc', 'log_loss', 'MAE', 'MSE',
				'specificity', 'NPV', 'brier_score', 'calibration_slope', 'calibration_intercept', 'prob']

	if permutation:
		metrics_.extend(['original_score', 'mean_permuted_score', 'p_value', 'permuted_scores'])

	resdict = {}
	predictions = {}

	for name, clf in models.items():

		# The actual number of features THIS pipeline's own 'select' step kept - not
		# len(FSS), which is the full post-Spearman candidate feature space shared by
		# every model in the pool (misleading: it printed the same number for every
		# single model regardless of what that model's own FS step actually selected).
		# Mirrors engine.count_selected_features' introspection; duplicated rather than
		# imported to avoid a cross-module dependency for five lines of logic.
		try:

			select_step = clf.named_steps['select']

			if hasattr(select_step, 'n_features_'):
				n_selected = int(select_step.n_features_)
			elif hasattr(select_step, 'support_'):
				n_selected = int(np.sum(select_step.support_))
			elif hasattr(select_step, 'get_support'):
				n_selected = int(np.sum(select_step.get_support()))
			else:
				n_selected = len(FSS)

		except Exception:

			n_selected = len(FSS)

		log('Prediction using ' + str(name) + ' algorithm and ' + str(n_selected) + ' features selected')

		try:

			y_pred = clf.predict(Xtest[FSS])

		except Exception as e:

			if strict:

				error('Unable to fit ' + str(name) + ': ' + str(e))
				sys.exit(1)

			else:

				warn('Unable to predict with ' + str(name) + ', skipping: ' + str(e))
				continue

		try:

			yhat = clf.predict_proba(Xtest[FSS])[:, 1]

		except Exception as e:

			warn('Unable to calculate positive observation probability for ' + str(name) + ' with predict_proba, wrapping in CalibratedClassifierCV: ' + str(e))

			try:

				cal_clf = CalibratedClassifierCV(clf, cv=cv)
				cal_clf.fit(Xtrain[FSS], ytrain)
				yhat = cal_clf.predict_proba(Xtest[FSS])[:, 1]

			except Exception as e2:

				if strict:

					error('Unable to calibrate probabilities for ' + str(name) + ': ' + str(e2))
					sys.exit(1)

				else:

					warn('Unable to calibrate probabilities for ' + str(name) + ', skipping: ' + str(e2))
					continue

		acc, pr, re, f1 = accuracy_score(ytest, y_pred), precision_score(ytest, y_pred, zero_division=0), recall_score(ytest, y_pred, zero_division=0), f1_score(ytest, y_pred, zero_division=0)
		roc_auc, AP = roc_auc_score(ytest, yhat), average_precision_score(ytest, yhat)
		precision,recall,_ = precision_recall_curve(ytest, yhat)
		auc_score = auc(recall,precision)
		log_loss_ = log_loss(ytest, yhat)
		MAE, MSE = mean_absolute_error(ytest, y_pred), mean_squared_error(ytest, y_pred)

		# specificity/NPV from the SAME y_pred already used for accuracy/pr/re/f1 above
		# (the classifier's own .predict() decision), not a separately re-thresholded
		# yhat - keeping every classification metric in this function derived from one
		# consistent binary prediction, rather than mixing two different thresholding
		# conventions inside the same row.
		tn, fp, fn, tp = confusion_matrix(ytest, y_pred, labels=[0, 1]).ravel()
		specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
		NPV = tn / (tn + fn) if (tn + fn) > 0 else np.nan

		brier = brier_score_loss(ytest, yhat)

		# Calibration slope/intercept: same pragmatic single-fit logistic regression on
		# logit(yhat) as engine.py's _clinical_metrics_from_predictions - see there for
		# why (no statsmodels dependency). Ideal values: slope=1, intercept=0.
		try:

			eps = 1e-6
			p_clipped = np.clip(yhat, eps, 1 - eps)
			logit_p = np.log(p_clipped / (1 - p_clipped)).reshape(-1, 1)
			cal_model = LogisticRegression(C=1e6, solver='lbfgs')
			cal_model.fit(logit_p, ytest)
			calibration_slope = cal_model.coef_[0][0]
			calibration_intercept = cal_model.intercept_[0]

		except Exception:

			calibration_slope, calibration_intercept = np.nan, np.nan

		resdict[name] = [acc, pr, re, f1, AP, roc_auc, auc_score, log_loss_, MAE, MSE,
						  specificity, NPV, brier, calibration_slope, calibration_intercept,
						  ",".join(f"{v:.6f}" for v in yhat)]
		predictions[name] = {'y_pred': y_pred, 'yhat': yhat}

		if permutation:

			log('Performing permutation test for ' + str(name) + ' algorithm and ' + str(len(FSS)) + ' features selected')

			try:

				original, permuted, pvalue = permutation_test(Xtrain, Xtest, ytest, ytrain, clf, FSS, metric=f1_score, n_permutations=n_perm, random_state=random_state)
				resdict[name].extend([original, float(np.mean(permuted)), pvalue, ",".join(f"{v:.6f}" for v in permuted)])

			except Exception as e:

				warn('Permutation test failed for ' + str(name) + ' algorithm and ' + str(len(FSS)) + ' features selected: ' + str(e))

	return resdict, predictions, metrics_


def Prediction(Xtrain, Xtest, ytest, ytrain, pattern, FSS, permutation, tunedir, outdir, n_perm, cv, save_outputs=True, random_state=None):

	'''
	Load all .sav model files matching pattern from tunedir, run predictions
	on Xtest using FSS features, and compute a full set of classification
	metrics (accuracy, precision, recall, F1, AP, ROC-AUC, PR-AUC, log-loss,
	MAE, MSE, predicted probabilities). Optionally runs a permutation test.
	If save_outputs is True (default, matching historical behaviour), saves
	ROC curve, PR curve, confusion matrix PDFs, and a TSV metrics table per
	pattern to outdir. Returns a dict mapping filename to metric values.
	'''

	sav_files = [f for f in os.listdir(tunedir) if f.endswith(pattern)]

	if not sav_files:

		error('No .sav files found in ' + str(tunedir) + ' using ' + str(pattern.split('_alg.sav')[0]))
		sys.exit(1)

	models = {}

	for file in sav_files:

		clf_file = os.path.join(tunedir, file)

		if not os.path.exists(clf_file):

			error(str(file) + ' does not exist, is not readable or is not a valid .sav file')
			sys.exit(1)

		try:

			models[file] = joblib.load(clf_file)

		except Exception as e:

			error(str(file) + ' does not exist, is not readable or is not a valid .sav file ' + str(e))
			continue

	resdict, predictions, metrics_ = evaluate_models(Xtrain, Xtest, ytest, ytrain, models, FSS, cv, permutation=permutation, n_perm=n_perm, strict=True, random_state=random_state)

	if save_outputs:

		for file in resdict:

			name = file.split('.sav')[0]

			log('Plot ROC curve for ' + str(file) + ' algorithm and ' + str(len(FSS)) + ' features selected by ' + str(pattern.split('.sav')[0]))
			plot_ROC_curve(predictions[file]['yhat'],ytest,name,outdir)

			log('Plot PR curve for ' + str(file) + ' algorithm and ' + str(len(FSS)) + ' features selected by ' + str(pattern.split('.sav')[0]))
			plot_PR_curve(predictions[file]['yhat'],ytest,ytrain,name,outdir)

			log('Plot Confusion Matrix for ' + str(file) + ' algorithm and ' + str(len(FSS)) + ' features selected by ' + str(pattern.split('.sav')[0]))
			sns.heatmap(confusion_matrix(ytest, predictions[file]['y_pred']), annot=True)
			plt.savefig(outdir + '/' + name + '.cm.pdf')
			plt.clf()

		model_metrics = pd.DataFrame.from_dict(resdict, orient='index', columns=metrics_)

		name = pattern.split('_alg.sav')[0]
		model_metrics['Analysis'] = pattern
		model_metrics['n_features'] = len(FSS)

		model_metrics.to_csv(outdir + "/" + "model_metrics." + name + ".tsv", sep="\t")

	return resdict


def hyperparameter_scores(tunedir, col):

	'''
	CV score (and its standard deviation across folds) that HyPerTune recorded for every model tuned
	with the features of column `col`, read from hyptuning_results_<col>.tsv. It is the score the model
	was selected with on the training set, so it can rank models without looking at the validation set.
	Returns {model file name: (classifier name, CV score, CV std)}, empty if the file is missing.
	'''

	path = os.path.join(tunedir, 'hyptuning_results_' + col + '.tsv')

	if not os.path.exists(path):

		return {}

	hyp = pd.read_csv(path, sep='\t', index_col=0)
	metric = hyp.columns[0]

	return {f'{ml}_{metric}_{col}_alg.sav': (ml, float(hyp.loc[ml, metric]), float(hyp.loc[ml, 'stds'])) for ml in hyp.index}


def write_ensemble_exports(rows, criteria, outdir):

	'''
	Write one ensemble_export.<criterion>.tsv per criterion (top1/top5/top10) in the schema NESTOR and
	PILOT use, so that `PYRAMID ENSEMBLE` can combine the models: the k models with the best CV score
	(ties: the lower CV std, then the label - the same stability rule as NESTOR), with the probabilities
	they gave on the validation samples (ptid, in order). Ranking uses the CV score only, never any
	performance measured on the validation set.
	'''

	ranked = sorted(rows, key=lambda r: (-r['inner_score'], r['inner_std'], r['label']))
	columns = ['outer_fold', 'criterion', 'transformation', 'sampling', 'FS', 'ML', 'label', 'inner_score', 'prob', 'ptid']

	for crit in criteria:

		export = pd.DataFrame(ranked[:int(crit[3:])])
		export.insert(1, 'criterion', crit)
		path = os.path.join(outdir, 'ensemble_export.' + crit + '.tsv')
		export[columns].to_csv(path, sep='\t', index=False)
		log('Wrote ' + str(export.shape[0]) + ' model row(s) to ' + path + ' (ENSEMBLE-compatible format)')


def run(parser,args):

	cfg = Config(
		INPUT=args.input,
		validation=args.validation,
		OUT=args.output,
		label=args.label,
		additional_training=args.additional_training,
		additional_validation=args.additional_validation,
		feature_selection=args.feature_selection,
		metadata_validation=args.metadata_validation,
		metadata_training=args.metadata_training,
		permutation=args.permutation,
		tunedir=args.dir,
		verbose=args.verbose,
		n_perm=args.n_perm,
		seed=args.seed,
		n_splits=args.n_splits,
		n_repeats=args.n_repeats,
		selection_criteria=args.selection_criteria,
		transformation=args.transformation,
		sampling=args.sampling,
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

	try:
		
		dataframe = pd.read_csv(cfg.INPUT, sep='\t', index_col='ptid')
		dataframe = dataframe.drop(columns=[col for col in dataframe.columns if "extraction_ID" in col or "diagnostics" in col])
		dataframe = dataframe.select_dtypes(include=['number'])
		dataframe.dropna(inplace=True)
	
	except Exception:

		warn('ptid column not in ' + cfg.INPUT + ' try without searching for ptid column')

		try:
			
			dataframe = pd.read_csv(cfg.INPUT, sep='\t', index_col=None)
			dataframe = dataframe.drop(columns=[col for col in dataframe.columns if "extraction_ID" in col or "diagnostics" in col])
			dataframe = dataframe.select_dtypes(include=['number'])
			dataframe.dropna(inplace=True)
		
		except Exception:
			
			error('TSV ' + cfg.INPUT + ' does not exist, is not readable or is not a valid TSV')
			sys.exit(1)
	
	if cfg.additional_training:

		try:

			# Test dataset
			additional_training = pd.read_csv(cfg.additional_training, sep="\t", index_col='ptid')


		except Exception as e:

			error('TSV ' + cfg.additional_training + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
			sys.exit(1)

		dataframe=mergeDFs(dataframe,additional_training)
		dataframe.dropna(inplace=True)

	try:

		dataframe_finalTest = pd.read_csv(cfg.validation, sep='\t', index_col='ptid') #sampled 
		dataframe_finalTest = dataframe_finalTest.drop(columns=[col for col in dataframe_finalTest.columns if "extraction_ID" in col or "diagnostics" in col])
		dataframe_finalTest = dataframe_finalTest.select_dtypes(include=['number'])
		dataframe_finalTest.dropna(inplace=True)

	except Exception as e:

		error('TSV ' + cfg.validation + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
		sys.exit(1)

	if cfg.additional_validation:

		try:

			# Test dataset
			additional_validation = pd.read_csv(cfg.additional_validation, sep="\t", index_col='ptid')


		except Exception as e:

			error('TSV ' + cfg.additional_validation + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
			sys.exit(1)

		dataframe_finalTest=mergeDFs(dataframe_finalTest,additional_validation)
		dataframe_finalTest.dropna(inplace=True)

	try:

		FS = pd.read_csv(cfg.feature_selection, sep='\t', index_col=0) #sampled 
		FS = FS.replace(NOT_SELECTED_RANK, np.nan)

	except Exception as e:

		error('TSV ' + cfg.feature_selection + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
		sys.exit(1)

	if not cfg.verbose:
	
		log('Disable scikit-learn warnings')
		warnings.simplefilter("ignore")
		os.environ["PYTHONWARNINGS"] = "ignore"

	else: 

		log('Enable scikit-learn warnings')

	try:

		metadata_validation = pd.read_csv(cfg.metadata_validation, sep='\t', index_col='ptid')

	except Exception as e:

		error('TSV ' + cfg.metadata_validation + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
		sys.exit(1)

	if cfg.metadata_training:

		if cfg.label in dataframe.columns:

			error('The label ' + cfg.label + ' is already a column of --input: do not pass --metadata-training, or remove that column from --input')
			sys.exit(1)

		try:

			metadata_training = pd.read_csv(cfg.metadata_training, sep="\t", index_col='ptid')
			dataframe = mergeDFs(dataframe, metadata_training[cfg.label])
			dataframe.dropna(inplace=True)

		except Exception as e:

			error('TSV ' + cfg.metadata_training + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
			sys.exit(1)

	log('Start Prediction')

	seed = cfg.seed
	cv = RepeatedStratifiedKFold(n_splits=cfg.n_splits, n_repeats=cfg.n_repeats, random_state=seed)

	#drop colu
	X_train = dataframe.drop(columns = cfg.label)
	y_train = dataframe[cfg.label]

	if X_train.shape[0] == 0:

		error('No samples left in the training set: with --metadata-training or --additional-training, --input must have a ptid column matching them')
		sys.exit(1)

	validation = mergeDFs(dataframe_finalTest, metadata_validation[cfg.label])
	validation.dropna(inplace=True)
	X_test = validation.drop(columns = cfg.label)
	y_test = validation[cfg.label]

	if X_test.shape[0] == 0:

		error('No samples left in the validation set: --validation and --metadata-validation must share the ptid')
		sys.exit(1)

	export_rows = []
	n_unscored = 0

	for col in FS.columns:

		searched= col + '_alg.sav'#r'ANOVA.*\.sav$'
		FS_ = list(FS[col].dropna().sort_values().index)
		resdict = Prediction(X_train,X_test,y_test,y_train,searched,FS_,cfg.permutation,cfg.tunedir,cfg.OUT,cfg.n_perm,cv,random_state=cfg.seed)

		if cfg.selection_criteria:

			scores = hyperparameter_scores(cfg.tunedir, col)

			for file, values in resdict.items():

				if file not in scores:

					n_unscored += 1
					continue

				ml, score, std = scores[file]

				# values follow evaluate_models' metrics_: the 16th entry is 'prob', before any permutation column
				export_rows.append({'outer_fold': 0, 'transformation': cfg.transformation, 'sampling': cfg.sampling,
									'FS': col[len('rank_'):] if col.startswith('rank_') else col, 'ML': ml, 'label': file.split('.sav')[0],
									'inner_score': score, 'inner_std': std, 'prob': values[15], 'ptid': ','.join(str(i) for i in X_test.index)})

	if cfg.selection_criteria:

		if n_unscored:

			warn(str(n_unscored) + ' model(s) without a CV score in hyptuning_results_*.tsv are left out of the ensemble export')

		if export_rows:

			write_ensemble_exports(export_rows, cfg.selection_criteria, cfg.OUT)

		else:

			warn('No ensemble_export written: no model has a CV score (hyptuning_results_<column>.tsv written by HyPerTune is needed in ' + cfg.tunedir + ')')

	log('Done')
	sys.exit(0)