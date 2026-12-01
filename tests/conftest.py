"""
Shared fixtures of the PYRAMID test suite: small synthetic datasets written to a temporary folder
(no real data in the repository) and a helper that runs the PYRAMID command line in a subprocess.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_pyramid(*args, cwd=None):

	'''Run "PYRAMID <args>" with the interpreter of the tests; fail with the tail of the log if it fails.'''

	cmd = [sys.executable, '-c', 'from PYRAMID.PYRAMID import main; main()', *map(str, args)]
	p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
	if p.returncode != 0:
		pytest.fail(f'PYRAMID {" ".join(map(str, args))} exited {p.returncode}\n{(p.stdout + p.stderr)[-3000:]}')
	return p


def _features(rng, ids, n_features=20):

	X = rng.normal(size=(len(ids), n_features))
	return pd.DataFrame(X, index=pd.Index(ids, name='ptid'), columns=[f'original_firstorder_f{j}' for j in range(n_features)])


@pytest.fixture(scope='session')
def classification_data(tmp_path_factory):

	'''Binary task: training (90) and validation (40) features + label "lab", signal in two features.'''

	d = tmp_path_factory.mktemp('classification')
	rng = np.random.default_rng(0)
	paths = {}
	for name, n in (('train', 90), ('val', 40)):
		ids = [f'{name}{i}' for i in range(n)]
		X = _features(rng, ids)
		p = 1 / (1 + np.exp(-(1.5 * X.iloc[:, 0] - 1.0 * X.iloc[:, 1])))
		y = (rng.uniform(size=n) < p).astype(int)
		X.to_csv(d / f'{name}.tsv', sep='\t')
		pd.DataFrame({'ptid': ids, 'lab': y}).to_csv(d / f'{name}_md.tsv', sep='\t', index=False)
		paths[name], paths[f'{name}_md'] = d / f'{name}.tsv', d / f'{name}_md.tsv'
	params = json.load(open(os.path.join(REPO, 'parameters.json')))
	paths['json'] = d / 'params.json'
	json.dump({k: params[k] for k in ('parameters_LogisticRegression_l2', 'parameters_Perceptron_l2')}, open(paths['json'], 'w'))
	return paths


@pytest.fixture(scope='session')
def survival_data(tmp_path_factory):

	'''Time-to-event task: training (150) and test (70), OS.time / OS.status, signal in two features.'''

	d = tmp_path_factory.mktemp('survival')
	rng = np.random.default_rng(1)
	paths = {}
	for name, n in (('train', 150), ('test', 70)):
		ids = [f'{name}{i}' for i in range(n)]
		X = _features(rng, ids, 12)
		risk = X.iloc[:, 0] - 0.7 * X.iloc[:, 1]
		t = rng.exponential(np.exp(-risk)) * 5
		c = rng.uniform(0, 8, n)
		X.to_csv(d / f'{name}.tsv', sep='\t')
		pd.DataFrame({'ptid': ids, 'OS.time': np.minimum(t, c) + 0.01, 'OS.status': (t < c).astype(int)}).to_csv(
			d / f'{name}_md.tsv', sep='\t', index=False)
		paths[name], paths[f'{name}_md'] = d / f'{name}.tsv', d / f'{name}_md.tsv'
	paths['json'] = os.path.join(REPO, 'parameters.SURV.json')
	return paths
