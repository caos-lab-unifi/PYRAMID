'''Per-patient held-out predictions written by NESTOR: table_pred.tsv (ensemble probability and binary call)
and ensemble_export.<criterion>.tsv (probability and binary call of every member).'''

import numpy as np
import pandas as pd

from conftest import run_pyramid


def test_per_patient_predictions(classification_data, tmp_path):

	d = classification_data
	run_pyramid('NESTOR', '-i', d['train'], '-m', d['train_md'], '-l', 'lab', '-j', d['json'],
				'--validation', d['val'], '-mv', d['val_md'], '-o', tmp_path / 'nestor',
				'--transformations', 'scaler', '--samplers', 'none', '--fs-algorithms', 'Lasso', 'ANOVA',
				'--fs-C-grid', '1', '10', '100', '--selection-criteria', 'top1', 'top5', 'one-se',
				'--n-iter', '2', '--metric', 'balanced_accuracy', '--seed', '1', '--n-bootstrap', '50', '-t', '1')
	out = tmp_path / 'nestor'

	for crit in ('top1', 'top5', 'one-se'):
		tp = pd.read_csv(out / 'tables' / crit / 'outer_fold_0' / 'table_pred.tsv', sep='\t', index_col=0)
		assert list(tp.columns) == ['y_true', 'y_prob', 'y_pred_binary', 'threshold']
		assert ((tp['y_prob'] >= 0) & (tp['y_prob'] <= 1)).all()
		# the binary call is the probability at the threshold (0.5 by default)
		assert (tp['y_pred_binary'] == (tp['y_prob'] >= tp['threshold']).astype(int)).all()
		assert (tp['threshold'] == 0.5).all()

		ex = pd.read_csv(out / f'ensemble_export.{crit}.tsv', sep='\t')
		probs = np.array([[float(v) for v in s.split(',')] for s in ex['prob']])
		calls = np.array([[int(v) for v in s.split(',')] for s in ex['pred_binary']])
		ptid = ex['ptid'].iloc[0].split(',')
		assert probs.shape == calls.shape == (len(ex), len(tp))
		assert set(np.unique(calls)) <= {0, 1}
		assert tp.index.name == 'ptid' and [str(i) for i in tp.index] == ptid
		# ensemble probability = plain average of the members (uniform weighting, default)
		assert np.allclose(tp['y_prob'].values, probs.mean(axis=0), atol=1e-5)
		# each member's binary call is the one its accuracy is computed from
		y = tp['y_true'].values
		for i, acc in enumerate(ex['accuracy']):
			assert np.isclose((calls[i] == y).mean(), acc)
