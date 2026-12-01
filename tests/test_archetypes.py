"""NESTOR_SURV --archetypes: the threshold sweep follows --archetype-grid, and the risk scores do not
depend on it (only the archetype groups do)."""

import numpy as np
import pandas as pd
import pytest

from conftest import run_pyramid


def test_archetype_grid(survival_data, tmp_path):

	d = survival_data
	common = ['-i', d['train'], '-m', d['train_md'], '--validation', d['test'], '-mv', d['test_md'], '-j', d['json'],
			  '--n-iter', '2', '--n-bootstrap', '20', '--seed', '1', '--transformations', 'scaler',
			  '--fs-algorithms', 'lasso', '--models', 'CoxPH', '--selection-criteria', 'best', '--primary-criterion', 'best',
			  '--archetypes']
	run_pyramid('NESTOR_SURV', *common, '-o', tmp_path / 'default')
	run_pyramid('NESTOR_SURV', *common, '--archetype-grid', '0.05', '0.95', '19', '-o', tmp_path / 'wide')

	default = pd.read_csv(tmp_path / 'default' / 'tables' / 'archetypes' / 'archetype_threshold.best.tsv', sep='\t')
	wide = pd.read_csv(tmp_path / 'wide' / 'tables' / 'archetypes' / 'archetype_threshold.best.tsv', sep='\t')
	assert len(default) == 15 and default['threshold'].min() == pytest.approx(0.3) and default['threshold'].max() == pytest.approx(0.7)
	assert len(wide) == 19 and np.allclose(wide['threshold'], np.linspace(0.05, 0.95, 19))

	# same model and risk scores: the sweep only changes the groups
	a = pd.read_csv(tmp_path / 'default' / 'tables' / 'risk_scores.best.tsv', sep='\t')
	b = pd.read_csv(tmp_path / 'wide' / 'tables' / 'risk_scores.best.tsv', sep='\t')
	pd.testing.assert_series_equal(a['risk'], b['risk'], check_exact=False, atol=1e-12)


def test_archetype_criterion(survival_data, tmp_path):

	'''--archetype-criterion hr-ci-low picks the threshold with the largest lower 95% CI bound of the
	training HR; the sweep table reports log-rank p and HR for both rules; risk scores unchanged.'''

	d = survival_data
	common = ['-i', d['train'], '-m', d['train_md'], '--validation', d['test'], '-mv', d['test_md'], '-j', d['json'],
			  '--n-iter', '2', '--n-bootstrap', '20', '--seed', '1', '--transformations', 'scaler',
			  '--fs-algorithms', 'lasso', '--models', 'CoxPH', '--selection-criteria', 'best', '--primary-criterion', 'best',
			  '--archetypes', '--archetype-grid', '0.05', '0.95', '19']
	run_pyramid('NESTOR_SURV', *common, '-o', tmp_path / 'logrank')
	run_pyramid('NESTOR_SURV', *common, '--archetype-criterion', 'hr-ci-low', '-o', tmp_path / 'hrci')

	for name, col, pick in (('logrank', 'logrank_p', 'idxmin'), ('hrci', 'hr_ci_low', 'idxmax')):
		sweep = pd.read_csv(tmp_path / name / 'tables' / 'archetypes' / 'archetype_threshold.best.tsv', sep='\t')
		assert {'logrank_p', 'hr', 'hr_ci_low', 'hr_ci_high'} <= set(sweep.columns)
		v = sweep.dropna(subset=[col])
		expected = v.loc[getattr(v[col], pick)(), 'threshold']
		groups = pd.read_csv(tmp_path / name / 'tables' / 'risk_groups.tsv', sep='\t')
		assert groups['aa_threshold_train'].iloc[0] == pytest.approx(expected)
		assert groups['aa_criterion'].iloc[0] == ('logrank' if name == 'logrank' else 'hr-ci-low')

	a = pd.read_csv(tmp_path / 'logrank' / 'tables' / 'risk_scores.best.tsv', sep='\t')
	b = pd.read_csv(tmp_path / 'hrci' / 'tables' / 'risk_scores.best.tsv', sep='\t')
	pd.testing.assert_series_equal(a['risk'], b['risk'], check_exact=False, atol=1e-12)
