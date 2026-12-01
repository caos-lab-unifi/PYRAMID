"""
The standalone modules run and the output of each one is accepted by the next, as in the
documentation: DaTrax -> SLIC -> FS -> HyPerTune -> PREDICT -> ENSEMBLE.
"""

import pytest

from conftest import run_pyramid


@pytest.fixture(scope='module')
def chain(classification_data, tmp_path_factory):

	'''Run the classification chain once; the tests below check each step.'''

	d, out = classification_data, tmp_path_factory.mktemp('chain')
	run_pyramid('DaTrax', '-i', d['train'], '--validation', d['val'], '--transformation', 'yeo-johnson', '--seed', '1',
				'-o', out / 'datrax')
	run_pyramid('SLIC', '-i', out / 'datrax' / 'train.transformed.tsv', '-m', d['train_md'], '-l', 'lab',
				'-a', 'SMOTE', '--seed', '1', '-o', out / 'slic')
	run_pyramid('FS', '-i', out / 'slic' / 'train.sampled.tsv', '-l', 'lab', '--fs-algorithms', 'ANOVA', 'Lasso',
				'--fs-consensus', '--supporting-algorithm', '2', '--metric', 'balanced_accuracy',
				'--n-splits', '3', '--n-repeats', '1', '--seed', '1', '-o', out / 'fs')
	run_pyramid('HyPerTune', '-i', out / 'fs' / 'train.sampled.filtered.tsv', '-l', 'lab',
				'--feature-selection', out / 'fs' / 'FS.results.tsv', '-j', d['json'],
				'--search', 'RandomizedSearchCV', '--metric', 'balanced_accuracy', '--threshold', '0.0',
				'--n-splits', '3', '--n-repeats', '1', '--seed', '1', '-o', out / 'hypertune')
	run_pyramid('PREDICT', '-i', out / 'fs' / 'train.sampled.filtered.tsv', '-l', 'lab',
				'--validation', out / 'datrax' / 'test.transformed.tsv', '-mv', d['val_md'],
				'--feature-selection', out / 'fs' / 'FS.results.tsv', '-d', out / 'hypertune',
				'--selection-criteria', 'top1', 'top5', '--transformation', 'yeo-johnson', '--sampling', 'SMOTE',
				'--seed', '1', '-o', out / 'predict')
	run_pyramid('ENSEMBLE', '-i', out / 'predict' / 'ensemble_export.top5.tsv',
				'--validation', out / 'datrax' / 'test.transformed.tsv', '-mv', d['val_md'], '-l', 'lab',
				'-o', out / 'ensemble')
	return out


@pytest.mark.parametrize('step, files', [
	('datrax', ['train.transformed.tsv', 'test.transformed.tsv']),
	('slic', ['train.sampled.tsv']),
	('fs', ['FS.results.tsv', 'train.sampled.filtered.tsv']),
	('predict', ['ensemble_export.top1.tsv', 'ensemble_export.top5.tsv']),
	('ensemble', ['summary_table.tsv', 'table_pred.tsv']),
])
def test_chain_outputs(chain, step, files):

	for f in files:
		assert (chain / step / f).exists(), f'{step}: {f} not written'


def test_ensemble_table_pred(chain):

	'''ENSEMBLE table_pred.tsv: same columns as NESTOR/PILOT; probability = average of the models, call at 0.5.'''

	import numpy as np
	import pandas as pd
	tp = pd.read_csv(chain / 'ensemble' / 'table_pred.tsv', sep='\t', index_col=0)
	assert tp.index.name == 'ptid' and list(tp.columns) == ['y_true', 'y_prob', 'y_pred_binary', 'threshold']
	ex = pd.read_csv(chain / 'predict' / 'ensemble_export.top5.tsv', sep='\t')
	probs = np.array([[float(v) for v in s.split(',')] for s in ex['prob']])
	assert np.allclose(tp['y_prob'].values, probs.mean(axis=0), atol=1e-5)
	assert (tp['y_pred_binary'] == (tp['y_prob'] >= 0.5).astype(int)).all() and (tp['threshold'] == 0.5).all()
	if 'ptid' in ex.columns:
		assert [str(i) for i in tp.index] == str(ex['ptid'].iloc[0]).split(',')


def test_hypertune_models(chain):

	# one model per classifier of the JSON (2) and feature subset of FS.results.tsv (ANOVA, Lasso, consensus)
	assert len(list((chain / 'hypertune').glob('*.sav'))) >= 2

