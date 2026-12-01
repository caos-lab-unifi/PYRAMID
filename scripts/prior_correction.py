#!/usr/bin/env python3
"""
Post-hoc prior-correction recalibration of NESTOR's held-out probabilities, WITHOUT re-running
NESTOR. Reads only; never writes inside the NESTOR result folders.

Why. A pipeline with a class-imbalance sampler (SMOTE, ADASYN, SMOTEENN, SMOTETomek, AllKNN, CNN,
RENN) is fitted on a training set whose class balance is not the real one, so its probabilities
refer to the resampled prevalence pi_eff instead of the training prevalence pi_train. This shifts
every probability by the same amount on the logit scale - visible as a calibration intercept far
from 0 - while leaving the ranking of the patients unchanged. The standard correction (Elkan 2001;
Saerens et al. 2002) maps each model back to the training prevalence:

    logit(p_corrected) = logit(p) - logit(pi_eff) + logit(pi_train)

Everything comes from the training set and from NESTOR's own exports, never from the held-out set:
  - pi_eff: the class counts the classifier actually learned from, recorded by NESTOR after the
    final refit on the whole training set (columns resampled_n_neg / resampled_n_pos of the
    ensemble_export files). Pipelines without a sampler have pi_eff = pi_train: no correction.
  - pi_train: class counts of the training set (train.filtered.tsv in the NESTOR folder; if it is
    missing, the counts NESTOR recorded for the pipelines without a sampler, candidate_pool.tsv).
  - Models whose probabilities came from NESTOR's CalibratedClassifierCV fallback (column
    proba_via_calibration, e.g. Perceptron) are NOT corrected: their sigmoid calibration was fitted
    on held-out folds of the original training data, so they already refer to pi_train.

Ensembles (top1/top5/top10): each member is corrected with its own pi_eff, then the corrected
probabilities are averaged with equal weights, as NESTOR averages the raw ones (the manuscript runs used
--ensemble-weighting uniform; the script stops if a criterion's export carries other weights).

Threshold (pre-specified, option A): the binary predictions stay those of NESTOR (threshold 0.5 on
the RAW ensemble probability), so accuracy, sensitivity, specificity, PPV, NPV, F1 and balanced
accuracy are unchanged. The recalibration changes the probabilistic metrics (Brier score, log loss,
calibration slope and intercept), reported before and after. ROC-AUC and PR-AUC are reported for both
probability sets: the correction is monotone for a single model, but an ensemble whose members have
different pi_eff can change its ranking slightly. As a declared sensitivity analysis (option B) the
threshold-dependent metrics are also given at threshold = pi_train on the corrected probabilities.

Criteria: top1, top5, top10, one-se (the model NESTOR selected, rule v2) and one-se-v1 (the model of
the same one-SE band with the fewest features, as in scripts/one_se_rule.py).

Checks (per task): the raw probabilities, re-pooled here with NESTOR's own functions, must reproduce
NESTOR's clinical_metrics_summary.tsv (same tolerance rules as one_se_rule.py: the probabilities in
the exports have 6 decimals). If a check fails the task is marked FAIL and must not be used.

Usage (PYRAMID conda environment active):
    python prior_correction.py --battery battery_NESTOR_battery.tsv --out prior_correction --threads 12
    python prior_correction.py --nestor-dir <NESTOR folder> --task WORC-lipo --out prior_correction_lipo
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

from PYRAMID._engine import engine

CRITERIA = ('top1', 'top5', 'top10', 'one-se')
EPS = 1e-6                      # probability clipping before the logit, as in engine's calibration fit
TOL = 1e-3                      # check against NESTOR (see one_se_rule.py)
UNSTABLE_CI = ('calibration_slope', 'calibration_intercept')
RANKING = ('roc_auc', 'pr_auc')
PROBABILISTIC = ('brier_score', 'log_loss', 'calibration_slope', 'calibration_intercept')
V1_KEY = lambda r: (r['n_features_prediction'], -r['inner_score'], str(r['label']))


def logit(p):

	p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)

	return np.log(p / (1 - p))


def expit(x):

	return 1.0 / (1.0 + np.exp(-x))


def training_prevalence(nestor_dir):

	'''(n_neg, n_pos, source) of the training set.'''

	path = os.path.join(nestor_dir, 'train.filtered.tsv')

	if os.path.exists(path):
		y = pd.read_csv(path, sep='\t').iloc[:, -1]          # NESTOR appends the label as last column
		values = set(pd.unique(y.dropna()))
		if not values <= {0, 1}:
			raise ValueError(f'last column of train.filtered.tsv is not a 0/1 label: {sorted(values)[:5]}')
		return int((y == 0).sum()), int((y == 1).sum()), 'train.filtered.tsv'

	pool = pd.read_csv(os.path.join(nestor_dir, 'candidate_pool.tsv'), sep='\t')
	none = pool[(pool['sampling'] == 'none')].dropna(subset=['resampled_n_neg', 'resampled_n_pos'])

	if none.empty:
		raise ValueError('train.filtered.tsv missing and no pipeline without sampler in candidate_pool.tsv')

	counts = none[['resampled_n_neg', 'resampled_n_pos']].drop_duplicates()

	if len(counts) != 1:
		raise ValueError(f'pipelines without sampler report different training counts: {counts.values.tolist()}')

	return int(counts.iloc[0, 0]), int(counts.iloc[0, 1]), 'candidate_pool.tsv (sampling = none)'


def member_table(rows, pi_train):

	'''One row per model: pi_eff, whether it is corrected, logit offset.'''

	out = []

	for _, r in rows.iterrows():

		calibrated = bool(r.get('proba_via_calibration', False)) if pd.notna(r.get('proba_via_calibration', np.nan)) else False
		n_neg, n_pos = r.get('resampled_n_neg', np.nan), r.get('resampled_n_pos', np.nan)

		if r['sampling'] == 'none':
			pi_eff, reason = pi_train, 'no sampler'
		elif pd.isna(n_neg) or pd.isna(n_pos) or (n_neg + n_pos) == 0:
			pi_eff, reason = np.nan, 'resampled counts missing'
		else:
			pi_eff, reason = n_pos / (n_neg + n_pos), 'sampler'

		if calibrated:
			corrected, offset, reason = False, 0.0, 'CalibratedClassifierCV (already at training prevalence)'
		elif np.isnan(pi_eff):
			corrected, offset = False, 0.0
		else:
			offset = float(logit(pi_train) - logit(pi_eff))
			corrected = r['sampling'] != 'none'

		out.append({'label': r['label'], 'transformation': r['transformation'], 'sampling': r['sampling'],
					'FS': r['FS'], 'ML': r['ML'], 'resampled_n_neg': n_neg, 'resampled_n_pos': n_pos,
					'pi_eff': pi_eff, 'pi_train': pi_train, 'proba_via_calibration': calibrated,
					'corrected': corrected, 'logit_offset': offset, 'note': reason})

	return pd.DataFrame(out)


def ensemble_probabilities(rows, members, ptid_order):

	'''Raw and corrected ensemble probability (uniform mean), aligned to ptid_order.'''

	raw, cor = [], []

	for (_, r), (_, m) in zip(rows.iterrows(), members.iterrows()):

		p = np.array([float(v) for v in str(r['prob']).split(',')])
		ids = str(r['ptid']).split(',')

		if len(p) != len(ids):
			raise ValueError(f'{r["label"]}: {len(p)} probabilities for {len(ids)} ptid')

		s = pd.Series(p, index=ids).reindex(ptid_order)

		if s.isna().any():
			raise ValueError(f'{r["label"]}: {int(s.isna().sum())} held-out patients without probability')

		raw.append(s.values)
		cor.append(expit(logit(s.values) + m['logit_offset']) if m['corrected'] else s.values)

	return np.mean(raw, axis=0), np.mean(cor, axis=0)


def summarize(y, p, ptid, threshold, seed, n_bootstrap):

	rows = [{'ptid': i, 'outer_fold': 0, 'y_true': int(t), 'y_pred_proba': float(q)} for i, t, q in zip(ptid, y, p)]
	summary, _ = engine.pool_and_summarize_predictions(rows, n_bootstrap=n_bootstrap, seed=seed, threshold=threshold)

	return summary.set_index('metric')


def check_against_nestor(raw_summary, nestor_summary, p_raw):

	'''Same rules as one_se_rule.py. Returns (passed, detail).'''

	common = [m for m in raw_summary.index if m in nestor_summary.index]
	ties = len(np.unique(p_raw)) < len(p_raw)
	compared = [m for m in common if not (ties and m in RANKING)]
	d_point = (raw_summary.loc[compared, 'point_estimate'] - nestor_summary.loc[compared, 'point_estimate']).abs()
	ci_m = [m for m in compared if m not in UNSTABLE_CI]
	d_ci = pd.concat([(raw_summary.loc[ci_m, c] - nestor_summary.loc[ci_m, c]).abs() for c in ('ci_lower_95', 'ci_upper_95')])
	detail = f'max diff point {d_point.max():.1e}, CI {d_ci.max():.1e}' + ('; AUC/PR-AUC not compared (rounding ties)' if ties else '')

	return bool(d_point.max() < TOL and d_ci.max() < TOL), detail


def run_task(task, nestor_dir, seed, n_bootstrap, plot_dir):

	n_neg, n_pos, prev_source = training_prevalence(nestor_dir)
	pi_train = n_pos / (n_neg + n_pos)
	nestor = pd.read_csv(os.path.join(nestor_dir, 'clinical_metrics_summary.tsv'), sep='\t')
	band = pd.read_csv(os.path.join(nestor_dir, 'ensemble_export.one-se-band.tsv'), sep='\t')

	if band['outer_fold'].nunique() != 1:
		raise ValueError('more than one outer fold: this script is for fixed-validation (--validation) runs')

	metric_rows, member_rows, checks, curves = [], [], [], {}

	for crit in CRITERIA + ('one-se-v1',):

		if crit == 'one-se-v1':
			usable = [r for _, r in band.iterrows() if isinstance(r['prob'], str) and r['prob'].strip()]
			rows = pd.DataFrame([sorted(usable, key=V1_KEY)[0]])
			table = 'one-se'
		else:
			rows = pd.read_csv(os.path.join(nestor_dir, f'ensemble_export.{crit}.tsv'), sep='\t')
			table = crit

		if 'weight' in rows.columns and rows['weight'].nunique() > 1:
			raise ValueError(f'{crit}: non-uniform ensemble weights - this script assumes --ensemble-weighting uniform')

		# table_pred.tsv: its rows are the held-out patients in the same order as the ptid list of
		# the exports (ptid_outer_test); the index is positional in older runs, the ptid in newer ones.
		pred = pd.read_csv(os.path.join(nestor_dir, 'tables', table, 'outer_fold_0', 'table_pred.tsv'), sep='\t', index_col=0)
		ptid = str(rows['ptid'].iloc[0]).split(',')
		y = pred['y_true'].astype(int).values

		if len(ptid) != len(y):
			raise ValueError(f'{crit}: {len(ptid)} ptid in the export, {len(y)} rows in table_pred.tsv')

		members = member_table(rows, pi_train)
		p_raw, p_cor = ensemble_probabilities(rows, members, ptid)

		raw = summarize(y, p_raw, ptid, 0.5, seed, n_bootstrap)
		cor = summarize(y, p_cor, ptid, 0.5, seed, n_bootstrap)
		alt = summarize(y, p_cor, ptid, pi_train, seed, n_bootstrap)

		if crit in CRITERIA:
			ref = nestor[nestor['criterion'] == crit].set_index('metric')
			ok, detail = check_against_nestor(raw, ref, p_raw)
			checks.append({'task': task, 'criterion': crit, 'check': 'raw probabilities reproduce NESTOR', 'passed': ok, 'detail': detail})

		# Option A: threshold-dependent metrics from the raw probabilities (= NESTOR), probabilistic
		# metrics from the corrected ones; ranking metrics reported for both.
		for metric in raw.index:
			base = {'task': task, 'criterion': crit, 'metric': metric}
			metric_rows.append({**base, 'version': 'raw', **raw.loc[metric, ['point_estimate', 'ci_lower_95', 'ci_upper_95']].to_dict()})
			if metric in PROBABILISTIC or metric in RANKING:
				metric_rows.append({**base, 'version': 'corrected', **cor.loc[metric, ['point_estimate', 'ci_lower_95', 'ci_upper_95']].to_dict()})
			else:
				metric_rows.append({**base, 'version': 'optionB_threshold_pi_train', **alt.loc[metric, ['point_estimate', 'ci_lower_95', 'ci_upper_95']].to_dict()})

		members.insert(0, 'criterion', crit)
		members.insert(0, 'task', task)
		member_rows.append(members)
		curves[crit] = (y, p_raw, p_cor)

	info = {'task': task, 'n_train_neg': n_neg, 'n_train_pos': n_pos, 'pi_train': pi_train, 'prevalence_source': prev_source}

	if plot_dir:
		plot_calibration(task, curves, pi_train, plot_dir)

	return pd.DataFrame(metric_rows), pd.concat(member_rows, ignore_index=True), checks, info


def plot_calibration(task, curves, pi_train, plot_dir):

	'''Reliability diagram, raw vs corrected, one panel per criterion (quantile bins).'''

	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt

	fig, axes = plt.subplots(1, len(curves), figsize=(4 * len(curves), 4), sharey=True)

	for ax, (crit, (y, p_raw, p_cor)) in zip(axes, curves.items()):

		n_bins = int(max(3, min(10, len(y) // 20)))

		# When no member of this criterion was corrected (no sampler, or probabilities from
		# CalibratedClassifierCV) the two curves coincide: draw one, and say so in the title.
		same = np.allclose(p_raw, p_cor)
		curves_to_draw = ((p_raw, 'raw = corrected (no correction)', 'o--', 'C0'),) if same else \
						 ((p_cor, 'corrected', 's-', 'C1'), (p_raw, 'raw', 'o--', 'C0'))

		for p, name, style, color in curves_to_draw:
			edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
			idx = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, len(edges) - 2)
			xs = [p[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
			ys = [y[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
			ax.plot(xs, ys, style, label=name, ms=4, color=color)

		ax.plot([0, 1], [0, 1], color='grey', lw=0.8)
		ax.axhline(y.mean(), color='grey', lw=0.5, ls=':')
		ax.set_title(crit + (' (no correction)' if same else ''))
		ax.legend(loc='upper left', fontsize=7)
		ax.set_xlabel('predicted probability')
		ax.set_xlim(0, 1)
		ax.set_ylim(0, 1)

	axes[0].set_ylabel('observed proportion (held-out)')
	fig.suptitle(f'{task}: calibration before / after prior correction (training prevalence {pi_train:.2f})')
	fig.tight_layout()
	fig.savefig(os.path.join(plot_dir, f'{task}.calibration.pdf'))
	plt.close(fig)


def wide_summary(metrics):

	'''One row per task x criterion with the numbers that go into the paper.'''

	def val(d, metric, version):
		r = d[(d['metric'] == metric) & (d['version'] == version)]
		return float(r['point_estimate'].iloc[0]) if len(r) else np.nan

	out = []

	for (task, crit), d in metrics.groupby(['task', 'criterion'], sort=False):
		row = {'task': task, 'criterion': crit}
		for m in ('roc_auc', 'balanced_accuracy', 'sensitivity', 'specificity'):
			row[m] = val(d, m, 'raw')
		row['roc_auc_corrected'] = val(d, 'roc_auc', 'corrected')
		for m in PROBABILISTIC:
			row[f'{m}_raw'] = val(d, m, 'raw')
			row[f'{m}_corrected'] = val(d, m, 'corrected')
		for m in ('balanced_accuracy', 'sensitivity', 'specificity'):
			row[f'{m}_optionB'] = val(d, m, 'optionB_threshold_pi_train')
		out.append(row)

	return pd.DataFrame(out)


def main():

	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	src = ap.add_mutually_exclusive_group(required=True)
	src.add_argument('--battery', help='battery TSV with columns task and outdir (e.g. battery_NESTOR_battery.tsv)')
	src.add_argument('--nestor-dir', help='one NESTOR result folder (use with --task)')
	ap.add_argument('--task', help='task name for --nestor-dir')
	ap.add_argument('--override', action='append', default=[], metavar='TASK=DIR',
					help='replace the outdir of TASK from the battery file (e.g. RADCURE=<NESTOR folder>); repeatable')
	ap.add_argument('--out', required=True, help='output folder (must not exist)')
	ap.add_argument('--seed', type=int, default=1234, help='bootstrap seed, as in the NESTOR run [1234]')
	ap.add_argument('--n-bootstrap', type=int, default=2000, help='as in the NESTOR run [2000]')
	ap.add_argument('--no-plots', action='store_true', help='do not draw the calibration plots')
	ap.add_argument('-t', '--threads', type=int, default=1, help='tasks processed in parallel (one process each) [1]')
	args = ap.parse_args()

	if os.path.exists(args.out):
		sys.exit(f'ERROR: {args.out} already exists')

	if args.battery:
		tasks = pd.read_csv(args.battery, sep='\t')[['task', 'outdir']].values.tolist()
	else:
		if not args.task:
			sys.exit('ERROR: --nestor-dir requires --task')
		tasks = [[args.task, args.nestor_dir]]

	overrides = dict(o.split('=', 1) for o in args.override)
	unknown = set(overrides) - {t for t, _ in tasks}
	if unknown:
		sys.exit(f'ERROR: --override for task(s) not in the list: {sorted(unknown)}')
	tasks = [[t, overrides.get(t, d)] for t, d in tasks]

	os.makedirs(args.out)
	plot_dir = None if args.no_plots else os.path.join(args.out, 'plots')
	if plot_dir:
		os.makedirs(plot_dir)

	all_metrics, all_members, all_checks, infos = [], [], [], []
	n_fail = 0

	def safe_run(task, outdir):
		try:
			return run_task(task, outdir, args.seed, args.n_bootstrap, plot_dir), None
		except Exception as e:
			return None, f'{type(e).__name__}: {e}'

	if args.threads > 1 and len(tasks) > 1:
		from joblib import Parallel, delayed
		results = Parallel(n_jobs=min(args.threads, len(tasks)))(delayed(safe_run)(t, d) for t, d in tasks)
	else:
		results = [safe_run(t, d) for t, d in tasks]

	for (task, outdir), (res, err) in zip(tasks, results):

		if err:
			print(f'[{task}] ERROR: {err}', flush=True)
			all_checks.append({'task': task, 'criterion': '', 'check': 'run', 'passed': False, 'detail': err})
			n_fail += 1
			continue

		m, mem, checks, info = res

		ok = all(c['passed'] for c in checks)
		n_fail += not ok
		all_metrics.append(m)
		all_members.append(mem)
		all_checks += checks
		infos.append({**info, 'outdir': outdir, 'checks_passed': ok})

		top1 = m[m['criterion'] == 'top1'].pivot_table(index='metric', columns='version', values='point_estimate')
		n_cor = int(mem[mem['criterion'] == 'top1']['corrected'].sum())
		print(f'[{task}] {"PASS" if ok else "FAIL"} | pi_train {info["pi_train"]:.3f} | top1: {n_cor}/{int((mem["criterion"] == "top1").sum())} '
			  f'members corrected | calibration intercept {top1.loc["calibration_intercept", "raw"]:+.2f} -> '
			  f'{top1.loc["calibration_intercept", "corrected"]:+.2f}, Brier {top1.loc["brier_score", "raw"]:.3f} -> '
			  f'{top1.loc["brier_score", "corrected"]:.3f}'
			  + ('' if ok else ' | ' + '; '.join(c['detail'] for c in checks if not c['passed'])), flush=True)

	if all_metrics:
		metrics = pd.concat(all_metrics, ignore_index=True)
		metrics.to_csv(os.path.join(args.out, 'recalibration_metrics.tsv'), sep='\t', index=False)
		wide_summary(metrics).to_csv(os.path.join(args.out, 'recalibration_summary.tsv'), sep='\t', index=False)
		pd.concat(all_members, ignore_index=True).to_csv(os.path.join(args.out, 'members.tsv'), sep='\t', index=False)
		pd.DataFrame(infos).to_csv(os.path.join(args.out, 'tasks.tsv'), sep='\t', index=False)

	pd.DataFrame(all_checks).to_csv(os.path.join(args.out, 'checks.tsv'), sep='\t', index=False)

	print(f'\n{len(tasks) - n_fail}/{len(tasks)} task(s) passed all checks; outputs in {args.out}/')
	sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
	main()