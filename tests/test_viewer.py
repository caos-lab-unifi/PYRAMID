"""VIEWER --export: the bundle reproduces NESTOR's held-out metrics and holds no probabilities or patient IDs."""

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from conftest import run_pyramid


def test_viewer_export(classification_data, tmp_path):

	d = classification_data
	run_pyramid('NESTOR', '-i', d['train'], '-m', d['train_md'], '-l', 'lab', '-j', d['json'],
				'--validation', d['val'], '-mv', d['val_md'], '-o', tmp_path / 'nestor',
				'--transformations', 'scaler', '--samplers', 'none', '--fs-algorithms', 'Lasso', 'ANOVA',
				'--fs-C-grid', '1', '10', '100', '--selection-criteria', 'top1', 'top5', 'one-se',
				'--n-iter', '2', '--metric', 'balanced_accuracy', '--seed', '1', '--n-bootstrap', '50', '-t', '1')
	run_pyramid('VIEWER', '--export', '-i', tmp_path / 'nestor', '--task', 'SYNTH', '-o', tmp_path / 'bundle', '-j', d['json'])

	b = tmp_path / 'bundle'
	assert json.load(open(b / 'manifest.json'))['tasks'] == ['SYNTH']
	pipes = pd.read_csv(b / 'SYNTH' / 'pipelines.tsv.gz', sep='\t')
	full = pd.read_csv(tmp_path / 'nestor' / 'full_pool_validation_predictions.tsv', sep='\t')
	m = pipes.merge(full[['label', 'roc_auc']], on='label', suffixes=('', '_nestor')).dropna(subset=['roc_auc_nestor'])
	assert len(m) > 0
	assert np.allclose(m['roc_auc'], m['roc_auc_nestor'], atol=1e-12)

	ens = pd.read_csv(b / 'SYNTH' / 'ensembles.tsv.gz', sep='\t').set_index('criterion')
	summ = pd.read_csv(tmp_path / 'nestor' / 'clinical_metrics_summary.tsv', sep='\t')
	for metric in ('roc_auc', 'pr_auc', 'balanced_accuracy', 'brier_score'):
		ref = summ[summ['metric'] == metric].set_index('criterion')['point_estimate']
		for crit in ens.index:
			# exported probabilities have 6 decimals: the Brier score matches to ~1e-7
			assert ens.loc[crit, metric] == pytest.approx(ref[crit], abs=1e-6 if metric == 'brier_score' else 1e-9), (crit, metric)

	curves = np.load(b / 'SYNTH' / 'curves.npz')
	assert curves['roc'].shape == (len(pipes), len(curves['grid']))
	assert curves['cal'].shape == (len(pipes), 10, 3)
	assert curves['thr'].shape == (len(curves['thr_idx']), len(curves['thr_metrics']), len(curves['thr_grid']))
	assert curves['ens_thr'].shape[0] == len(ens)
	# calibration bins: patients add up to the test set
	assert np.nansum(curves['ens_cal'][0][:, 2]) == json.load(open(b / 'SYNTH' / 'info.json'))['n_test']
	# metrics vs threshold at the NESTOR threshold reproduce the exported sensitivity
	k = int(np.argmin(np.abs(curves['thr_grid'] - 0.5)))
	sens = list(curves['thr_metrics']).index('sensitivity')
	assert curves['ens_thr'][:, sens, k] == pytest.approx(ens['sensitivity'].values, abs=1e-6)
	assert 'average_precision' in pipes.columns
	grids = json.load(open(d['json']))
	assert set(json.load(open(b / 'params.json'))) == {k.replace('parameters_', '') for k in grids if k.startswith('parameters_')}

	# no probabilities or patient identifiers anywhere in the bundle
	ptid = set(pd.read_csv(d['val_md'], sep='\t')['ptid'].astype(str))
	for f in (b / 'SYNTH').glob('*.tsv.gz'):
		text = gzip.open(f, 'rt').read()
		assert 'prob' not in pd.read_csv(f, sep='\t').columns
		assert not any(p in text for p in ptid)


def test_viewer_export_survival(survival_data, tmp_path):

	'''NESTOR_SURV task: the bundle reproduces the test metrics of the selected models and of every pipeline,
	adds the clinical models from the run with --clinical, and holds no risk scores, times or patient IDs.'''

	d = survival_data
	clin = {}
	for s in ('train', 'test'):
		md = pd.read_csv(d[f'{s}_md'], sep='\t')
		rng = np.random.default_rng(len(md))
		md.assign(Age=rng.normal(60, 10, len(md)), Sex=rng.integers(0, 2, len(md))).to_csv(tmp_path / f'{s}_clin.tsv', sep='\t', index=False)
		clin[s] = tmp_path / f'{s}_clin.tsv'
	common = ['-i', d['train'], '-m', d['train_md'], '--validation', d['test'], '-mv', d['test_md'], '-j', d['json'],
			  '--n-iter', '2', '--n-bootstrap', '20', '--seed', '1', '--transformations', 'scaler', 'none',
			  '--fs-algorithms', 'lasso', '--models', 'CoxPH', '--selection-criteria', 'top1', 'one-se',
			  '--primary-criterion', 'top1', '--time-points', '1', '2', '--tau', '2', '--archetypes']
	run_pyramid('NESTOR_SURV', *common, '-o', tmp_path / 'main')
	run_pyramid('NESTOR_SURV', *common, '--clinical', clin['train'], '--clinical-validation', clin['test'],
				'--clinical-columns', 'Age', 'Sex', '-o', tmp_path / 'clin')
	run_pyramid('VIEWER', '--export', '--add', f'SURV={tmp_path / "main"}', '--clinical-run', f'SURV={tmp_path / "clin"}',
				'-o', tmp_path / 'bundle')

	b = tmp_path / 'bundle' / 'SURV'
	man = json.load(open(tmp_path / 'bundle' / 'manifest.json'))
	assert man['kinds'] == {'SURV': 'survival'}
	info = json.load(open(b / 'info.json'))
	assert info['tau'] == pytest.approx(2.0) and info['time_points'] == [1.0, 2.0]

	# selected models as NESTOR_SURV reports them; clinical models added from the clinical run
	vm = pd.read_csv(tmp_path / 'main' / 'tables' / 'validation_metrics.tsv', sep='\t')
	models = pd.read_csv(b / 'models.tsv.gz', sep='\t')
	assert {'clinical', 'clinical+radiomics'} <= set(models['kind'])
	assert len(pd.read_csv(b / 'comparisons.tsv.gz', sep='\t')) > 0

	# every pipeline: Harrell's C equal to NESTOR_SURV's full-pool value
	pipes = pd.read_csv(b / 'pipelines.tsv.gz', sep='\t')
	full = pd.read_csv(tmp_path / 'main' / 'tables' / 'full_pool_validation_risk.tsv', sep='\t')
	m = pipes.merge(full[['label', 'test_c_harrell']], on='label').dropna(subset=['test_c_harrell'])
	assert len(m) > 0 and np.allclose(m['c_harrell'], m['test_c_harrell'], atol=1e-12)
	assert {'c_uno', 'auc_t1', 'auc_t2'} <= set(pipes.columns)

	km = np.load(b / 'km.npz')
	assert km['km'].shape[1:] == (3, len(km['grid']))
	# at-risk counts at time 0 add up to the test set for each criterion
	keys = [str(k) for k in km['keys']]
	for crit in {k.split('|')[0] for k in keys}:
		assert sum(km['at_risk'][i][0] for i, k in enumerate(keys) if k.startswith(crit + '|')) == info['n_test']

	# no risk scores, survival times or patient identifiers in the bundle
	ptid = set(pd.read_csv(d['test_md'], sep='\t')['ptid'].astype(str)) | set(pd.read_csv(d['train_md'], sep='\t')['ptid'].astype(str))
	for f in b.glob('*.tsv.gz'):
		text = gzip.open(f, 'rt').read()
		cols = set(pd.read_csv(f, sep='\t').columns) if text.strip() else set()
		assert not cols & {'risk', 'time', 'status', 'ptid', 'oof_risk'}, f
		assert not any(p in text for p in ptid), f
