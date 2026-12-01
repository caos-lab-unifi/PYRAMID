"""
PILOT / PILOT_SURV reproduce the corresponding pipeline of NESTOR / NESTOR_SURV exactly (same engine,
data, split, seed and settings) - the check run on the real datasets before the release, here on
small synthetic data.
"""

import pandas as pd
import pytest

from conftest import run_pyramid

COMMON = ['--n-iter', '2', '--metric', 'balanced_accuracy', '--seed', '1', '--n-bootstrap', '50', '-t', '1']


def _roc_auc(path):

	m = pd.read_csv(path, sep='\t')
	return float(m.loc[m['metric'] == 'roc_auc', 'point_estimate'].iloc[0])


@pytest.mark.parametrize('classifier', ['LogisticRegression_l2', 'Perceptron_l2'])
def test_pilot_reproduces_nestor(classification_data, tmp_path, classifier):

	d = classification_data
	io = ['-i', d['train'], '-m', d['train_md'], '-l', 'lab', '-j', d['json'], '--validation', d['val'], '-mv', d['val_md']]
	run_pyramid('PILOT', *io, '-o', tmp_path / 'pilot', '--transformation', 'scaler', '--sampler', 'none',
				'--fs-algorithm', 'Lasso', '--fs-C-grid', '1', '10', '100', '--classifier', classifier, *COMMON)
	run_pyramid('NESTOR', *io, '-o', tmp_path / 'nestor', '--transformations', 'scaler', '--samplers', 'none',
				'--fs-algorithms', 'Lasso', '--fs-C-grid', '1', '10', '100', '--selection-criteria', 'top1', *COMMON)

	label = f'scaler__none__Lasso__{classifier}'
	pilot = pd.read_csv(tmp_path / 'pilot' / 'ensemble_export.prespecified.tsv', sep='\t').iloc[0]
	full = pd.read_csv(tmp_path / 'nestor' / 'full_pool_validation_predictions.tsv', sep='\t').set_index('label')
	assert pilot['label'] == label
	assert pilot['inner_score'] == pytest.approx(full.loc[label, 'inner_score'], abs=1e-12)
	assert 0.0 <= _roc_auc(tmp_path / 'pilot' / 'clinical_metrics_summary.tsv') <= 1.0

	if classifier == 'LogisticRegression_l2':   # NESTOR's pool has no held-out probabilities for Perceptron
		assert pilot['roc_auc'] == pytest.approx(full.loc[label, 'roc_auc'], abs=1e-12)


def test_pilot_surv_reproduces_nestor_surv(survival_data, tmp_path):

	d = survival_data
	io = ['-i', d['train'], '-m', d['train_md'], '--validation', d['test'], '-mv', d['test_md'], '-j', d['json'],
		  '--n-iter', '2', '--n-bootstrap', '50', '--seed', '1']
	run_pyramid('PILOT_SURV', *io, '-o', tmp_path / 'pilot', '--transformation', 'scaler', '--fs-algorithm', 'lasso', '--model', 'CoxPH')
	run_pyramid('NESTOR_SURV', *io, '-o', tmp_path / 'nestor', '--transformations', 'scaler', '--fs-algorithms', 'lasso',
				'--models', 'CoxPH', '--selection-criteria', 'best', '--primary-criterion', 'best')

	a = pd.read_csv(tmp_path / 'pilot' / 'tables' / 'risk_scores.prespecified.tsv', sep='\t')
	b = pd.read_csv(tmp_path / 'nestor' / 'tables' / 'risk_scores.best.tsv', sep='\t')
	pd.testing.assert_series_equal(a['risk'], b['risk'], check_exact=False, atol=1e-12)
	va = pd.read_csv(tmp_path / 'pilot' / 'tables' / 'validation_metrics.tsv', sep='\t')
	vb = pd.read_csv(tmp_path / 'nestor' / 'tables' / 'validation_metrics.tsv', sep='\t')
	assert va['c_harrell'].iloc[0] == pytest.approx(vb['c_harrell'].iloc[0], abs=1e-12)
