import pandas as pd
import os
import sys
from collections import Counter
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

# Suppress all FutureWarnings specifically
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore", message="Unable to import Axes3D")

from dataclasses import dataclass

from ..utils import log, warn, error, mergeDFs, CustomFormat
from .._engine import engine

@dataclass
class Config:
	INPUT: str = ''
	OUT: str = ''
	label: str = ''
	metadata: str = ''
	additional: str = ''
	algorithm: str = ''
	sampling_strategy: object = 'auto'		# 'auto' | 'all' | float
	threads: int = 1
	seed: int = None
	neighbors: int = 5

def sampling(Algorithm, samplingStrategy, Xtrain, ytrain, seed, threads, neighbors):

	'''
	Resample the dataset with NESTOR/PILOT's own sampler (engine.make_sampler): same
	imbalanced-learn algorithms, k_neighbors/n_neighbors capped to the minority class size
	(with a warning when it is reduced), and an explicit error - instead of an output that
	silently misses a class - when the resampling leaves a single class or ADASYN has
	nothing to generate.
	'''

	if not (isinstance(samplingStrategy, (int, float)) or samplingStrategy in ["auto", "all"]):
		error(f"{samplingStrategy} is not a valid choice for --sampling-strategy")
		sys.exit(1)

	log(f"Performing {Algorithm} with strategy '{samplingStrategy}', seed={seed}, threads={threads}")

	try:

		sampler = engine.make_sampler(Algorithm, seed=seed, sampling_strategy=samplingStrategy, neighbors=neighbors, threads=threads)
		X_resampled, y_resampled = sampler.fit_resample(Xtrain, ytrain)
		log(f"Resampling complete. Class distribution after {Algorithm}: {dict(Counter(y_resampled))}")
		return X_resampled, y_resampled

	except Exception as e:

		error(f"Unable to perform {Algorithm} resampling: {e}")
		sys.exit(1)

def plot_class_distribution(y, outpath):

	'''
	Bar plot of class counts, annotated with the count on top of each bar. Shared
	between the pre- and post-resampling plots (identical rendering, different y/outpath).
	'''

	ax = sns.countplot(x=y, hue=y, palette=['#008000', '#E50000'])

	for p in ax.patches:

		ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2, p.get_height()), ha='center', va='bottom')

	plt.savefig(outpath)
	plt.clf()


def run(parser, args):
	'''
	Main execution logic: loads data, merges covariates, and applies resampling.
	'''
	cfg = Config(
		INPUT=args.input,
		OUT=args.output,
		label=args.label,
		metadata=args.metadata,
		additional=args.additional,
		algorithm=args.algorithm,
		threads=args.threads,
		seed=args.seed,
		neighbors=args.neighbors,
	)



	if args.sampling_strategy == "auto" or args.sampling_strategy == "all":
		
		cfg.sampling_strategy = str(args.sampling_strategy)
	
	else:	
		
		cfg.sampling_strategy = float(args.sampling_strategy)
	
	if not os.path.exists(cfg.OUT):
		
		try:
			
			os.makedirs(cfg.OUT)
		
		except Exception as e:
			
			error("Cannot create the output folder: " + str(e))
			sys.exit(1)
	else:
		
		if not os.access(os.path.abspath(cfg.OUT), os.W_OK):
			
			error("Missing write permissions on the output folder")
			sys.exit(1)
		
		elif os.listdir(os.path.abspath(cfg.OUT)):
			
			error("The output folder is not empty: specify another output folder or clean the current one")
			sys.exit(1)

	try:

		# Accept both a raw pyradiomics extraction and an already-transformed feature
		# TSV (e.g. DaTrax output) identically - same ptid-index fallback NESTOR/PILOT
		# use, since a transformed file is still a ptid-indexed numeric feature table.
		try:

			dataframe = pd.read_csv(cfg.INPUT, sep='\t', index_col='ptid')

		except Exception:

			warn('ptid column not in ' + cfg.INPUT + ', trying without searching for ptid column')
			dataframe = pd.read_csv(cfg.INPUT, sep='\t', index_col=None)

		dataframe = dataframe.drop(columns=[col for col in dataframe.columns if "extraction_ID" in col or "diagnostics" in col])
		dataframe = dataframe.select_dtypes(include=['number'])
		dataframe.dropna(inplace=True)
	
	except Exception as e:
		
		error(f"TSV {cfg.INPUT} does not exist, is not readable or is not a valid TSV: {e}")
		sys.exit(1)

	try:
		
		metadata = pd.read_csv(cfg.metadata, sep='\t', index_col='ptid')
	
	except Exception as e:
		
		error(f"TSV {cfg.metadata} does not exist, is not readable or is not a valid TSV: {e}")
		sys.exit(1)

	if cfg.additional:
		
		try:
			
			additional = pd.read_csv(cfg.additional, sep="\t", index_col='ptid')
		
		except Exception as e:
			
			error(f"TSV {cfg.additional} does not exist, is not readable or is not a valid TSV: {e}")
			sys.exit(1)

		log(f"Start Sampling with {cfg.seed} seed and {cfg.threads} threads and {cfg.additional} file to add covariates")
		dataframe = mergeDFs(dataframe, additional)
		dataframe = dataframe.select_dtypes(include=['number'])
		dataframe.dropna(inplace=True)

	log(f"Start Sampling with {cfg.seed} seed and {cfg.threads} threads and sampling strategy {cfg.sampling_strategy}")

	training = mergeDFs(dataframe, metadata[cfg.label])
	training.dropna(inplace=True)
	X_train = training.drop(columns=cfg.label)
	y_train = training[cfg.label]

	# Plot class distribution
	plot_class_distribution(training[cfg.label], os.path.join(cfg.OUT, 'barplot.train.pdf'))

	X_train_, y_train_ = sampling(cfg.algorithm, cfg.sampling_strategy, X_train, y_train, cfg.seed, cfg.threads, cfg.neighbors)

	# Plot class distribution after resampling
	plot_class_distribution(y_train_, os.path.join(cfg.OUT, f'barplot.{cfg.algorithm}.pdf'))

	log("Writing Output")
	X_train_final = mergeDFs(X_train_, y_train_)
	X_train_final.to_csv(os.path.join(cfg.OUT, 'train.sampled.tsv'), sep='\t', index=False)

	log("Sampling Done")
	sys.exit(0)