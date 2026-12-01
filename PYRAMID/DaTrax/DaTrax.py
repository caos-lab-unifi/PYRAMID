import pandas as pd
import os
import sys
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from dataclasses import dataclass

from ..utils import log, warn, error, mergeDFs, CustomFormat
from .._engine import engine

@dataclass
class Config:
	OUT: str = ''
	INPUT: str = ''
	VALIDATION: str = ''
	additional_training: str = ''
	additional_validation: str = ''
	transformation: str = ''
	n_quantiles: str = ''

def _align_columns(Xtrain, Xtest):

	'''
	Restrict both Xtrain and Xtest to their common columns, in Xtrain's column order.
	Every transformation branch in transform() does this identically before fitting -
	factored out here so it's defined once instead of eight times.
	'''

	common_cols = Xtrain.columns.intersection(Xtest.columns)

	return Xtrain[common_cols], Xtest[common_cols]


def _fit_apply(transformer, Xtrain, Xtest, has_test, test_log_msg=None, warn_ignore=False):

	'''
	Fit `transformer` on Xtrain, transform Xtrain, and (if has_test) transform Xtest
	with the SAME fitted transformer - the shared shape of scaler/normalize/robust/
	quantile-uniform/quantile-normal, which differ only in which transformer they use
	and whether sklearn warnings are suppressed (warn_ignore, only the two quantile
	branches). mixture/yeo-johnson/box-cox are NOT built on this - they chain two
	transformers, or fall back on a different path on exception, so forcing them into
	this shape would obscure rather than simplify them.
	'''

	if warn_ignore:
		with warnings.catch_warnings():
			warnings.simplefilter("ignore")
			transformer.fit(Xtrain)
			Xtrain = pd.DataFrame(transformer.transform(Xtrain), columns=Xtrain.columns, index=Xtrain.index)
	else:
		transformer.fit(Xtrain)
		Xtrain = pd.DataFrame(transformer.transform(Xtrain), columns=Xtrain.columns, index=Xtrain.index)

	if has_test:

		if test_log_msg:
			log(test_log_msg)

		if warn_ignore:
			with warnings.catch_warnings():
				warnings.simplefilter("ignore")
				Xtest = pd.DataFrame(transformer.transform(Xtest), columns=Xtest.columns, index=Xtest.index)
		else:
			Xtest = pd.DataFrame(transformer.transform(Xtest), columns=Xtest.columns, index=Xtest.index)

	return Xtrain, Xtest


# Log wording and failure message of the transformations that take no parameter
# (robust and the two quantile ones build theirs from --robust-parameter / --n-quantiles).
_WORDING = {
	'scaler':      ('Perform standardization',                           'Standardization failed using scaler'),
	'normalize':   ('Perform normalization',                             'Normalization failed using normalize'),
	'mixture':     ('Perform mixture (standardization + normalization)', 'Standardization and Normalization failed using mixture'),
	'yeo-johnson': ('Perform yeo-johnson transformation',                'Yeo-Johnson transformation failed using yeo-johnson'),
	'box-cox':     ('Perform box-cox transformation',                    'Power transformation failed using box-cox'),
}


def transform(args, transformation, Xtrain, Xtest=None, seed=None):

	'''
	Apply `transformation` to Xtrain and, with the statistics fitted on Xtrain only, to Xtest.

	The transformers are NESTOR/PILOT's own (engine.make_transformer): one implementation of
	every transformation, so the standalone cannot drift from what the pipelines do - in
	particular Yeo-Johnson and Box-Cox, whose test values are brought back into the training
	range before the power transform and whose output is bounded. What is specific to
	DaTrax stays here: the common-column alignment, the dropping of constant columns before
	Box-Cox (which has no transform for them) and the cap of n_quantiles to the sample size.
	'''

	has_test = Xtest is not None
	quantile = transformation.startswith('quantile-')
	robust_range, n_quantiles = (25.0, 75.0), 100

	if transformation == 'robust':

		if not (isinstance(args.robust_parameter[0], (int, float)) and isinstance(args.robust_parameter[1], (int, float))):

			error('--robust-parameter is not an int or float')
			sys.exit(1)

		robust_range = (args.robust_parameter[0], args.robust_parameter[1])
		what = f'Perform Robust transformation using the range {robust_range[0]:.2f} , {robust_range[1]:.2f}'
		failure = f'Robust transformation failed using {transformation} with {robust_range[0]:.2f}, {robust_range[1]:.2f}'

	elif quantile:

		if not isinstance(args.n_quantiles, (int, float)):

			error('--n-quantiles is not an int or float')
			sys.exit(1)

		distribution = 'Uniform' if transformation == 'quantile-uniform' else 'Normal'
		what = f'Perform {distribution} Quantile transformation using n_quantile {args.n_quantiles}'
		failure = f'Quantile transformation failed using {distribution.lower()} distribution with {args.n_quantiles}'

	else:

		what, failure = _WORDING[transformation]

	log(what + ' on train dataset')

	try:

		if transformation == 'box-cox':

			Xtrain = Xtrain.loc[:, Xtrain.nunique() > 1]  # filter constant cols from train

		if has_test:

			Xtrain, Xtest = _align_columns(Xtrain, Xtest)

		if quantile:

			n_quantiles = min(int(args.n_quantiles), Xtrain.shape[0])
			what = f'Perform {distribution} Quantile transformation using n_quantile {n_quantiles}'

			if n_quantiles < args.n_quantiles:

				(log if transformation == 'quantile-uniform' else warn)(f'Adjusting n_quantiles from {args.n_quantiles} to {n_quantiles} due to sample size.')

		transformer = engine.make_transformer(transformation, seed=seed, robust_range=robust_range, n_quantiles=n_quantiles)
		Xtrain, Xtest = _fit_apply(transformer, Xtrain, Xtest, has_test, what + ' on test dataset', warn_ignore=quantile)

	except Exception as e:

		error(f'{failure} : {e}')
		sys.exit(1)

	return (Xtrain, Xtest) if has_test else Xtrain

def run(parser, args):

	cfg = Config(
		INPUT=args.input,
		OUT=args.output,
		VALIDATION=args.validation,
		transformation=args.transformation,
		additional_training=args.additional_training,
		additional_validation=args.additional_validation,
		n_quantiles=args.n_quantiles,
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

	try:
		
		training = pd.read_csv(cfg.INPUT, sep='\t', index_col='ptid')
		training = training.drop(columns=[col for col in training.columns if "extraction_ID" in col or "diagnostics" in col])
		training_ = training.select_dtypes(include=['number'])
		training_.dropna(inplace=True)
	
	except Exception as e:
		
		error(f'TSV {cfg.INPUT} does not exist, is not readable or is not a valid TSV: {e}')
		sys.exit(1)

	if cfg.VALIDATION:
		
		try:
			
			validation = pd.read_csv(cfg.VALIDATION, sep="\t", index_col='ptid')
			validation = validation.drop(columns=[col for col in validation.columns if "extraction_ID" in col or "diagnostics" in col])
			validation_ = validation.select_dtypes(include=['number'])
			validation_.dropna(inplace=True)
		
		except Exception as e:
			
			error(f'TSV {cfg.VALIDATION} does not exist, is not readable or is not a valid TSV: {e}')
			sys.exit(1)

		if cfg.additional_validation:
			
			try:
				
				additional_validation = pd.read_csv(cfg.additional_validation, sep="\t", index_col='ptid')
			
			except Exception as e:
				
				error(f'TSV {cfg.additional_validation} does not exist, is not readable or is not a valid TSV: {e}')
				sys.exit(1)
			
			validation = mergeDFs(validation, additional_validation)
			validation_ = validation.select_dtypes(include=['number'])
			validation_.dropna(inplace=True)

	if cfg.additional_training:
		
		try:
			
			additional_training = pd.read_csv(cfg.additional_training, sep="\t", index_col='ptid')
		
		except Exception as e:
			
			error(f'TSV {cfg.additional_training} does not exist, is not readable or is not a valid TSV: {e}')
			sys.exit(1)
		
		log(f'Start Data transformation using {cfg.additional_training} file to add covariates')
		training_ = mergeDFs(training, additional_training)
		training_ = training_.select_dtypes(include=['number'])
		training_.dropna(inplace=True)
		
	log('Start Data transformation')

	if cfg.VALIDATION:
		
		X_train_, X_test_ = transform(args, cfg.transformation, training_, validation_, seed=getattr(args, 'seed', None))
		log('Transformation Done')
		log('Writing output')
		X_train_.to_csv(os.path.join(cfg.OUT, 'train.transformed.tsv'), sep='\t', index=True)
		X_test_.to_csv(os.path.join(cfg.OUT, 'test.transformed.tsv'), sep='\t', index=True)
	
	else:
		
		X_train_ = transform(args, cfg.transformation, training_, seed=getattr(args, 'seed', None))
		log('Transformation Done')
		log('Writing output')
		X_train_.to_csv(os.path.join(cfg.OUT, 'train.transformed.tsv'), sep='\t', index=True)

	sys.exit(0)