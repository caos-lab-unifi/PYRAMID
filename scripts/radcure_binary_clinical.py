#!/usr/bin/env python3
"""
RADCURE, binary endpoint (death within 2 years): clinical reference model versus the radiomic top1
ensemble of NESTOR, on the same held-out test patients.

Clinical model: logistic regression on the RADCURE challenge baseline covariates (age, sex, T, N,
HPV; the *.clinical.challenge.tsv files written by make_clinical_challenge.py: missing values as
their own category, T/N grouped), fitted on the NESTOR training patients only. Age standardized with
the training mean/SD, categorical covariates one-hot with the training levels (first level dropped;
a test level unseen in training gets all-zero indicators). Near-unpenalized (C = 1e4, as the ridge
1e-4 of the clinical Cox model of NESTOR_SURV).

Radiomics: the top1 ensemble probabilities on the test set exported by NESTOR (ensemble_export.top1.tsv),
raw for the ranking metrics and prior-corrected to the training prevalence for the Brier score.

Held-out comparison (test used once): ROC-AUC, PR-AUC, Brier score with patient bootstrap 95% CI, and
the paired difference radiomics - clinical (same resampled patients for both models).

A combined clinical + radiomic model is NOT computed: it would need the radiomic score of the training
patients out of fold, which NESTOR does not export for the binary task.

Usage:
  python radcure_binary_clinical.py \
      --nestor-dir /path/to/NESTOR/RADCURE/results/NESTOR_battery \
      --clinical-train /path/to/RADCURE/training.clinical.challenge.tsv \
      --clinical-test  /path/to/RADCURE/validation.clinical.challenge.tsv \
      -o /path/to/binary_clinical_reference
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prior_correction as pc   # scripts/prior_correction.py, same folder

COVARIATES = ['Age', 'Sex', 'T', 'N', 'HPV']


def encode(train, test):

	num = [c for c in train.columns if pd.api.types.is_numeric_dtype(train[c])]
	cat = [c for c in train.columns if c not in num]
	tr, te, notes = [], [], []
	if num:
		mu, sd = train[num].mean(), train[num].std(ddof=0).replace(0, 1.0)
		tr.append((train[num] - mu) / sd)
		te.append((test[num] - mu) / sd)
	for c in cat:
		levels = sorted(train[c].astype(str).unique())
		unseen = sorted(set(test[c].astype(str)) - set(levels))
		if unseen:
			notes.append(f'{c}: test level(s) {unseen} not in training -> reference level')
		for lev in levels[1:]:
			tr.append(pd.DataFrame({f'{c}={lev}': (train[c].astype(str) == lev).astype(float)}, index=train.index))
			te.append(pd.DataFrame({f'{c}={lev}': (test[c].astype(str) == lev).astype(float)}, index=test.index))
	return pd.concat(tr, axis=1), pd.concat(te, axis=1), notes


def metrics(y, p):

	return {'roc_auc': roc_auc_score(y, p), 'pr_auc': average_precision_score(y, p), 'brier_score': brier_score_loss(y, p)}


def main():

	ap = argparse.ArgumentParser()
	ap.add_argument('--nestor-dir', required=True)
	ap.add_argument('--clinical-train', required=True)
	ap.add_argument('--clinical-test', required=True)
	ap.add_argument('-o', '--out', required=True)
	ap.add_argument('--criterion', default='top1')
	ap.add_argument('--C', type=float, default=1e4)
	ap.add_argument('--n-bootstrap', type=int, default=2000)
	ap.add_argument('--seed', type=int, default=1234)
	a = ap.parse_args()
	os.makedirs(a.out, exist_ok=True)

	# ---- training patients and label, exactly as NESTOR used them
	trf = pd.read_csv(os.path.join(a.nestor_dir, 'train.filtered.tsv'), sep='\t')
	label = trf.columns[-1]
	y_tr = trf.set_index(trf['ptid'].astype(str))[label].astype(int)
	n_neg, n_pos, _ = pc.training_prevalence(a.nestor_dir)
	pi_train = n_pos / (n_neg + n_pos)

	# ---- test patients, labels and radiomic probabilities (NESTOR order)
	rows = pd.read_csv(os.path.join(a.nestor_dir, f'ensemble_export.{a.criterion}.tsv'), sep='\t')
	pred = pd.read_csv(os.path.join(a.nestor_dir, 'tables', a.criterion, 'outer_fold_0', 'table_pred.tsv'), sep='\t', index_col=0)
	ptid = str(rows['ptid'].iloc[0]).split(',')
	y_te = pred['y_true'].astype(int).values
	if len(ptid) != len(y_te):
		sys.exit(f'ERROR: {len(ptid)} ptid in the export, {len(y_te)} rows in table_pred.tsv')
	p_raw, p_cor = pc.ensemble_probabilities(rows, pc.member_table(rows, pi_train), ptid)

	# ---- clinical covariates
	ctr = pd.read_csv(a.clinical_train, sep='\t').assign(ptid=lambda d: d['ptid'].astype(str)).set_index('ptid')[COVARIATES]
	cte = pd.read_csv(a.clinical_test, sep='\t').assign(ptid=lambda d: d['ptid'].astype(str)).set_index('ptid')[COVARIATES]
	miss_tr = sorted(set(y_tr.index) - set(ctr.index))
	miss_te = sorted(set(ptid) - set(cte.index))
	if miss_tr or miss_te:
		sys.exit(f'ERROR: patients without clinical covariates: training {len(miss_tr)} (e.g. {miss_tr[:3]}), '
				 f'test {len(miss_te)} (e.g. {miss_te[:3]})')
	Xtr, Xte, notes = encode(ctr.loc[y_tr.index], cte.loc[ptid])
	if Xtr.isna().any().any() or Xte.isna().any().any():
		sys.exit('ERROR: missing values in the clinical covariates (Age?) - not imputed')

	model = LogisticRegression(C=a.C, max_iter=10000)
	model.fit(Xtr.values, y_tr.values)
	p_cli = model.predict_proba(Xte.values)[:, 1]
	pd.DataFrame({'term': ['intercept'] + list(Xtr.columns), 'coef': [model.intercept_[0]] + list(model.coef_[0])}) \
		.to_csv(os.path.join(a.out, 'clinical_logistic_coefficients.tsv'), sep='\t', index=False)

	# ---- held-out metrics with patient bootstrap (paired)
	models = {'clinical': (p_cli, p_cli), f'radiomics_{a.criterion}': (p_raw, p_cor)}   # (for ranking, for Brier)
	point = {m: {**{k: v for k, v in metrics(y_te, pr).items() if k != 'brier_score'}, 'brier_score': brier_score_loss(y_te, pb)}
			 for m, (pr, pb) in models.items()}
	rng = np.random.default_rng(a.seed)
	boot = {m: {k: [] for k in point[m]} for m in models}
	n, valid = len(y_te), 0
	for _ in range(a.n_bootstrap):
		idx = rng.integers(0, n, n)
		yb = y_te[idx]
		if yb.min() == yb.max():
			continue
		valid += 1
		for m, (pr, pb) in models.items():
			boot[m]['roc_auc'].append(roc_auc_score(yb, pr[idx]))
			boot[m]['pr_auc'].append(average_precision_score(yb, pr[idx]))
			boot[m]['brier_score'].append(brier_score_loss(yb, pb[idx]))

	rows_out, cmp_out = [], []
	for m in models:
		for k, v in point[m].items():
			lo, hi = np.percentile(boot[m][k], [2.5, 97.5])
			rows_out.append({'model': m, 'metric': k, 'point_estimate': v, 'ci_lower_95': lo, 'ci_upper_95': hi,
							 'n_patients': n, 'n_events': int(y_te.sum()), 'n_bootstrap_valid': valid})
	rad = f'radiomics_{a.criterion}'
	for k in point['clinical']:
		d = np.array(boot[rad][k]) - np.array(boot['clinical'][k])
		lo, hi = np.percentile(d, [2.5, 97.5])
		p_two = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
		cmp_out.append({'model': rad, 'reference': 'clinical', 'metric': k, 'difference': point[rad][k] - point['clinical'][k],
						'ci_lower_95': lo, 'ci_upper_95': hi, 'bootstrap_p': p_two, 'n_patients': n})
	m_df, c_df = pd.DataFrame(rows_out), pd.DataFrame(cmp_out)
	m_df.to_csv(os.path.join(a.out, 'binary_clinical_metrics.tsv'), sep='\t', index=False)
	c_df.to_csv(os.path.join(a.out, 'binary_clinical_comparison.tsv'), sep='\t', index=False)
	pd.DataFrame({'ptid': ptid, 'y_true': y_te, 'p_clinical': p_cli, 'p_radiomics_raw': p_raw, 'p_radiomics_corrected': p_cor}) \
		.to_csv(os.path.join(a.out, 'binary_clinical_predictions.tsv'), sep='\t', index=False)

	print(f'training: {len(y_tr)} patients, {int(y_tr.sum())} events (prevalence {pi_train:.3f}); label "{label}"')
	print(f'test: {n} patients, {int(y_te.sum())} events; bootstrap {valid}/{a.n_bootstrap} valid, seed {a.seed}')
	for s in notes:
		print('note:', s)
	pd.set_option('display.width', 200)
	print('\n' + m_df.round(3).to_string(index=False))
	print('\n' + c_df.round(3).to_string(index=False))
	print(f'\nwrote {a.out}/binary_clinical_metrics.tsv, binary_clinical_comparison.tsv, binary_clinical_predictions.tsv, '
		  f'clinical_logistic_coefficients.tsv')


if __name__ == '__main__':
	main()
