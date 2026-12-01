import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
import joblib
import os
import warnings
import json
from dataclasses import dataclass

from ..utils import log, warn, error, mergeDFs, CustomFormat
from .._engine import engine

# FS.FindNfeatures writes this rank (fillna) instead of NA for 'not selected by this algorithm' in
# FSS_dataframe*.tsv / results.parameters.selected.tsv; FS.results.tsv uses NA.
NOT_SELECTED_RANK = 9999

@dataclass
class Config:

	INPUT: str = ''
	OUT: str = ''
	label: str = ''
	json: str = ''
	feature_selection: str = ''
	metadata: str = ''
	search: str = ''
	threshold: float = None
	metric: str = ''
	additional: str = ''
	threads: int = None
	verbose: bool = False
	parameters: str = ''
	seed: int = None
	n_splits: int = None
	n_repeats: int = None

class ModelParams:
	
	def __init__(self, json_file_path):
		"""
		Initialize ModelParams by loading parameters from a JSON file.
		
		Args:
			json_file_path (str): Path to the JSON file containing model parameters
		"""
		# Load parameters from JSON file
		
		with open(json_file_path, 'r') as f:
			
			params = json.load(f)
		
		# Dynamically set attributes based on JSON content
		for param_name, param_value in params.items():
			
			# Handle numpy arrays if present in the parameters
			if isinstance(param_value, dict):
				
				for key, value in param_value.items():
					
					if isinstance(value, list) and key in ['var_smoothing', 'min_samples_split', 'min_samples_leaf', 'subsample']:
						
						param_value[key] = np.array(value)
			
			# Set the attribute
			setattr(self, param_name, param_value)

	def get_params(self, model_name):
		
		"""Return parameters for a given model"""
		
		return getattr(self, f'parameters_{model_name}', None)

	def load_all_params(self):
		"""
		Load all parameters into a dictionary based on attribute names starting with 'parameters_'
		
		Returns:
			dict: Dictionary containing all model parameters
		"""
		return {
			name.replace('parameters_', ''): getattr(self, name)
			for name in dir(self)
			if name.startswith('parameters_')
		}

def load_model_parameters(json_path):
	
	"""
	Load all model parameters from a JSON file into a dictionary
	
	Args:
		json_path (str): Path to the JSON file containing model parameters
	
	Returns:
		dict: Dictionary where keys are model names and values are their parameters
	"""
	
	params = ModelParams(json_path)	
	return params.load_all_params()

def plot_search_results(search, algorithm, RFECV_FS, outdir, method='Grid'):

	'''
	Plot cross-validation results from a fitted GridSearchCV or RandomizedSearchCV.

	For Grid search: one subplot per hyperparameter showing mean train/test scores
	with error bars while all other parameters are fixed at their best values.
	Saves to <algorithm>_<RFECV_FS>_grid.pdf.

	For Random search: a single panel showing mean test and train scores sorted by
	descending test score across all sampled iterations, with a vertical marker at
	the best iteration. Saves to <algorithm>_<RFECV_FS>_random.pdf.
	'''

	results     = search.cv_results_
	means_test  = results['mean_test_score']
	stds_test   = results['std_test_score']
	means_train = results['mean_train_score']
	stds_train  = results['std_train_score']

	if method == 'Grid':

		## Getting indexes of values per hyper-parameter
		masks       = []
		masks_names = list(search.best_params_.keys())

		for p_k, p_v in search.best_params_.items():

			masks.append(list(results['param_' + p_k].data == p_v))

		parameter = search.param_grid

		## Plotting results
		fig, ax = plt.subplots(1, len(parameter), sharex='none', sharey='all', figsize=(20, 5))
		fig.suptitle('Score per parameter')
		fig.text(0.04, 0.5, 'MEAN SCORE', va='center', rotation='vertical')

		for i, p in enumerate(masks_names):

			if len(masks_names) > 1:

				m                = np.stack(masks[:i] + masks[i+1:])
				best_parms_mask  = m.all(axis=0)
				best_index       = np.where(best_parms_mask)[0]
				x  = np.array(parameter[p])
				y_1, e_1 = np.array(means_test[best_index]),  np.array(stds_test[best_index])
				y_2, e_2 = np.array(means_train[best_index]), np.array(stds_train[best_index])
				ax[i].errorbar(x, y_1, e_1, linestyle='--', marker='o', label='test')
				ax[i].errorbar(x, y_2, e_2, linestyle='-',  marker='^', label='train')
				ax[i].set_xlabel(p.upper())

			else:

				m                = np.array(masks)
				best_parms_mask  = m.all(axis=0)
				best_index       = np.where(best_parms_mask)[0]
				x  = np.array(parameter[p])
				y_1, e_1 = np.array(means_test),  np.array(stds_test)
				y_2, e_2 = np.array(means_train), np.array(stds_train)
				ax.errorbar(x, y_1, e_1, linestyle='--', marker='o', label='test')
				ax.errorbar(x, y_2, e_2, linestyle='-',  marker='^', label='train')
				ax.set_xlabel(p.upper())

		plt.legend()
		plt.savefig(outdir + '/' + algorithm + '_' + RFECV_FS + '_grid.pdf')
		plt.clf()

	else:

		## Sort all sampled iterations by descending mean test score
		order       = np.argsort(means_test)[::-1]
		x           = np.arange(len(order))
		best_pos    = np.where(order == search.best_index_)[0][0]

		fig, ax = plt.subplots(figsize=(12, 5))
		ax.errorbar(x, means_test[order],  stds_test[order],  linestyle='--', marker='o', label='test')
		ax.errorbar(x, means_train[order], stds_train[order], linestyle='-',  marker='^', label='train')
		ax.axvline(best_pos, color='red', linestyle=':', label='best iteration')
		ax.set_xlabel('Iteration (sorted by test score)')
		ax.set_ylabel('Mean score')
		ax.set_title('RandomizedSearchCV – score across sampled iterations\n' + algorithm)
		ax.legend()
		plt.tight_layout()
		plt.savefig(outdir + '/' + algorithm + '_' + RFECV_FS + '_random.pdf')
		plt.clf()


def SearchCV_(Xtrain, ytrain, FSS, RFECV_FS, params, outdir, indexes, metric, threads, cv, seed, threshold, method='Grid'):

	'''
	Run hyperparameter search (GridSearchCV or RandomizedSearchCV) for each
	algorithm defined in params, using the selected feature subset FSS.
	Models whose best score meets the threshold are saved as .sav files and their
	results written to hyptuning_results_<RFECV_FS>.tsv; models that fall below
	the threshold are recorded in discarded_results_<RFECV_FS>.tsv.
	Returns a DataFrame of best scores and standard deviations for accepted models.
	'''

	hyperdf  = pd.DataFrame(0.0,    index=indexes, columns=[metric, 'stds'])
	wastedf  = pd.DataFrame(9999.0, index=indexes, columns=[metric, 'stds'])
	accepted = False

	for i, (k, v) in enumerate(params.items()):

		estimator   = engine.make_classifier(k, seed)    # NESTOR/PILOT's own base classifier for this name
		search_name = 'GridSearchCV' if method == 'Grid' else 'RandomizedSearchCV'

		try:

			log(search_name + ' tuning for ' + str(estimator) + ' using ' + str(RFECV_FS) + ' selected features n= ' + str(len(FSS)))

			if method == 'Grid':

				search = GridSearchCV(
					estimator=estimator,
					param_grid=v, n_jobs=threads, cv=cv,
					scoring=metric, error_score='raise', return_train_score=True)

			else:

				search = RandomizedSearchCV(
					estimator=estimator,
					param_distributions=v, n_jobs=threads, cv=cv,
					scoring=metric, error_score='raise', return_train_score=True,
					random_state=seed)

			result = search.fit(Xtrain[FSS], ytrain)
			log(search_name + ' results for ' + str(estimator) + ' and ' + str(RFECV_FS) + ': best ' + str(metric) + ' ' + str(result.best_score_) + ' using ' + str(result.best_params_))

		except Exception as e:

			if method == 'Grid':

				warn(search_name + ' tuning failed for ' + str(estimator) + ' using ' + str(RFECV_FS) + ' selected features: ' + str(e))

			else:

				warn(search_name + ' tuning failed for ' + str(estimator) + ' using ' + str(RFECV_FS) + ' and ' + str(v) + ' hyperparameters ' + str(e))

			continue

		plot_search_results(result, indexes[i], RFECV_FS, outdir, method=method)

		ix         = result.best_index_
		beststds   = result.cv_results_['std_test_score'][ix]
		means      = result.cv_results_['mean_test_score']
		stds       = result.cv_results_['std_test_score']
		result_params = result.cv_results_['params']

		if result.best_score_ >= threshold:

			accepted = True
			log('Writing ML models with best ' + str(metric) + ' score > ' + str(threshold))
			hyperdf.loc[indexes[i], metric]       = result.best_score_
			hyperdf.loc[indexes[i], 'stds']       = beststds
			hyperdf.loc[indexes[i], 'n_features'] = len(FSS)

			with open(outdir + '/' + indexes[i] + '_hyptuning_' + RFECV_FS + '.tsv', 'a') as fout:

				fout.write('Best {}: {} ({}) using {}\n'.format(metric, result.best_score_, beststds, result.best_params_))

				for mean, stdev, param in zip(means, stds, result_params):

					fout.write('{} : {} {} with {}\n'.format(metric, mean, stdev, param))

				joblib.dump(result.best_estimator_, outdir + '/' + indexes[i] + '_' + metric + '_' + RFECV_FS + '_alg.sav')

		else:

			log('Writing discarded ML models')
			wastedf.loc[indexes[i], metric] = result.best_score_
			wastedf.loc[indexes[i], 'stds'] = beststds

	if accepted:

		hyperdf.to_csv(outdir + '/' + 'hyptuning_results_' + RFECV_FS + '.tsv', sep='\t')

	else:

		warn('No hyptuning models were written, considering decrease ' + str(metric) + ' threshold')

	if (wastedf[metric] != 9999).any():

		wastedf = wastedf[wastedf[metric] != 9999]
		wastedf.to_csv(outdir + '/' + 'discarded_results_' + RFECV_FS + '.tsv', sep='\t')

	else:

		warn('No models were discarded with ' + str(metric) + ' threshold ' + str(threshold))

	return hyperdf



def run(parser,args):

	cfg = Config(
		INPUT=args.input,
		OUT=args.output,
		label=args.label,
		additional=args.additional,
		feature_selection=args.feature_selection,
		threshold=args.threshold,
		search=args.search,
		json=args.json,
		metadata=args.metadata,
		metric=args.metric,
		threads=args.threads,
		seed=args.seed,
		verbose=args.verbose,
		n_splits=args.n_splits,
		n_repeats=args.n_repeats,
	)

	cv = RepeatedStratifiedKFold(n_splits=cfg.n_splits, n_repeats=cfg.n_repeats, random_state=cfg.seed)
	seed = cfg.seed
	params = load_model_parameters(cfg.json)
	metric = cfg.metric
	threads = cfg.threads
	threshold = cfg.threshold
	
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

		# --metadata / --additional are indexed by ptid, so --input must be too (same convention as NESTOR);
		# without them the input is read without index, exactly as before
		if cfg.metadata or cfg.additional:

			try:

				dataframe = pd.read_csv(cfg.INPUT, sep='\t', index_col='ptid')

			except Exception:

				warn('ptid column not in ' + cfg.INPUT + ', trying without searching for ptid column')
				dataframe = pd.read_csv(cfg.INPUT, sep='\t', index_col=None)

		else:

			dataframe = pd.read_csv(cfg.INPUT, sep='\t', index_col=None) #sampled
		dataframe = dataframe.drop(columns=[col for col in dataframe.columns if "extraction_ID" in col or "diagnostics" in col])
		dataframe = dataframe.select_dtypes(include=['number'])
		dataframe.dropna(inplace=True)

	except Exception as e:

		error('TSV ' + cfg.INPUT + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
		sys.exit(1)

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
	
	# features (+ additional covariates) first, then the label: same order as NESTOR's loader
	training = dataframe

	if cfg.additional:

		try:

			additional = pd.read_csv(cfg.additional, sep="\t", index_col='ptid')

		except Exception as e:

			error('TSV ' + cfg.additional + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
			sys.exit(1)

		training = mergeDFs(training, additional)
		training.dropna(inplace=True)

	if cfg.metadata:

		try:

			metadata = pd.read_csv(cfg.metadata, sep='\t', index_col='ptid')

		except Exception as e:

			error('TSV ' + cfg.metadata + ' does not exist, is not readable or is not a valid TSV: ' + str(e))
			sys.exit(1)

		if cfg.label in training.columns:

			error('The label ' + cfg.label + ' is already a column of --input: do not pass --metadata, or remove that column from --input')
			sys.exit(1)

		training = mergeDFs(training, metadata[cfg.label])
		training.dropna(inplace=True)

	#drop label column
	X_train = training.drop(columns = cfg.label)
	y_train = training[cfg.label]

	if X_train.shape[0] == 0:

		error('No samples left in the training set: with --metadata/--additional, --input must have a ptid column matching them')
		sys.exit(1)

	indexes = list(params.keys())
	log('Start Hyperparameters Tuning with ' + str(threads) + ' threads and ' + str(metric) + ' scorer')

	#FSdir = os.path.dirname(cfg.feature_selection)

	method = 'Grid' if cfg.search == 'GridSearchCV' else 'Random'

	for col in FS.columns:

		FS_ = list(FS[col].dropna().sort_values().index)
		
		if FS_:
			
			log('Hyperparameters tuning with ' + cfg.search + ' ' + metric + ' scorer using ' + str(col))
			SearchCV_(X_train, y_train, FS_, col, params, cfg.OUT, indexes, metric, threads, cv, seed, threshold, method=method)

		else:

			warn('None features were selected by ' + str(col))
			
	log('Done')
	sys.exit(0)