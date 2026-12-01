#!/usr/bin/env python3
"""
One-SE rule v1 (fewest features) and v2 (classifier complexity class, then features),
recomputed from NESTOR's exported one-SE band, WITHOUT re-running NESTOR.

Why this works: v1 and v2 share the band (all candidates whose inner score is within one
SE of the best); they differ only in which candidate of the band is called "simplest".
NESTOR exports the whole band with each candidate's validation probabilities
(ensemble_export.one-se-band.tsv), so either choice can be evaluated exactly.

Selection uses ONLY training-side information already in the band file (inner score,
number of features, complexity class); the validation set is used only to evaluate the
chosen model, with NESTOR's own functions (engine.pool_and_summarize_predictions: same
metrics, same patient bootstrap, same seed, threshold 0.5).

Checks built in (per task): the v2 choice recomputed here must be the model NESTOR
selected (column 'selected' of the band file), and its metrics recomputed from the band
must match NESTOR's clinical_metrics_summary.tsv (one-se rows) up to the rounding of the
probabilities (see POINT_TOL/CI_TOL). If a check fails the task is marked FAIL and its
v1 numbers must not be used.

Usage (PYRAMID conda environment active):
    python one_se_rule.py --battery NESTOR/battery_NESTOR_battery.tsv --out one_se_v1_v2
    python one_se_rule.py --nestor-dir <results/NESTOR_battery> --task WORC-melanoma --out one_se_v1_v2
Reads only; never writes inside the NESTOR result folders.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

from PYRAMID._engine import engine

RULES = {
	# key = sort key within the band; ties: higher inner score, then label (as in NESTOR)
	'v1': lambda r: (r['n_features_prediction'], -r['inner_score'], str(r['label'])),
	'v2': lambda r: (r['complexity_class'], r['n_features_prediction'], -r['inner_score'], str(r['label'])),
}

# The band file stores probabilities with 6 decimals. Recomputing from them reproduces
# NESTOR's metrics up to rounding: tiny differences appear only where rounding creates
# ties (AUC/PR-AUC of calibrated Perceptrons, e.g. 0.4888 vs 0.4904) or in the bootstrap
# CIs of the calibration slope/intercept, whose extreme resamples are near-separated
# logistic fits (CI bounds of +-100 or more, not interpretable anyway). Hence:
#   - when a rule selects the SAME model NESTOR selected, NESTOR's own numbers are
#     reported (source = nestor);
#   - otherwise the numbers are recomputed from the band (source = recomputed_from_band).
# The check against NESTOR is strict (TOL) on every metric, except: the CIs of the
# calibration slope/intercept are not compared, and AUC/PR-AUC are not compared when the
# rounded probabilities of that model contain ties (the difference is still printed).
TOL = 1e-3
UNSTABLE_CI = ('calibration_slope', 'calibration_intercept')
RANKING = ('roc_auc', 'pr_auc')   # affected by ties created by the 6-decimal rounding


def load_task(nestor_dir):

	band = pd.read_csv(os.path.join(nestor_dir, 'ensemble_export.one-se-band.tsv'), sep='\t')
	summary = pd.read_csv(os.path.join(nestor_dir, 'clinical_metrics_summary.tsv'), sep='\t')
	table_pred = pd.read_csv(os.path.join(nestor_dir, 'tables', 'one-se', 'outer_fold_0', 'table_pred.tsv'), sep='\t')

	if band['outer_fold'].nunique() != 1:
		raise ValueError('more than one outer fold in the band file: this script is for --validation (fixed split) runs')

	return band, summary, table_pred


def choose(band, rule):

	'''Simplest usable candidate of the band under `rule` (rows without probabilities are skipped).'''

	rows = [r for _, r in band.iterrows()]
	usable = [r for r in rows if isinstance(r['prob'], str) and r['prob'].strip()]
	skipped = len(rows) - len(usable)

	return sorted(usable, key=RULES[rule])[0], skipped


def evaluate(row, y_true, seed, n_bootstrap):

	prob = np.array([float(v) for v in row['prob'].split(',')])
	ptid = str(row['ptid']).split(',')

	if len(prob) != len(y_true) or len(ptid) != len(y_true):
		raise ValueError(f'length mismatch: {len(prob)} probabilities, {len(ptid)} ptid, {len(y_true)} labels')

	rows = [{'ptid': p, 'outer_fold': 0, 'y_true': y, 'y_pred_proba': q} for p, y, q in zip(ptid, y_true, prob)]
	summary, _ = engine.pool_and_summarize_predictions(rows, n_bootstrap=n_bootstrap, seed=seed, threshold=0.5)

	return summary, prob


def run_task(task, nestor_dir, seed, n_bootstrap):

	band, nestor_summary, table_pred = load_task(nestor_dir)
	y_true = table_pred['y_true'].astype(int).values
	out_rows, sel_rows, checks = [], [], []

	ref = nestor_summary[nestor_summary['criterion'] == 'one-se'].set_index('metric')
	cols = ['point_estimate', 'ci_lower_95', 'ci_upper_95', 'n_bootstrap_valid']

	for rule in ('v1', 'v2'):

		row, skipped = choose(band, rule)
		recomputed, prob = evaluate(row, y_true, seed, n_bootstrap)
		same_as_nestor = bool(row['selected'])

		if rule == 'v2':

			mine = recomputed.set_index('metric')
			ties = len(np.unique(prob)) < len(prob)
			common = [m for m in mine.index if m in ref.index]
			compared = [m for m in common if not (ties and m in RANKING)]
			d_point = (mine.loc[compared, 'point_estimate'] - ref.loc[compared, 'point_estimate']).abs()
			ci_metrics = [m for m in compared if m not in UNSTABLE_CI]
			d_ci = pd.concat([(mine.loc[ci_metrics, c] - ref.loc[ci_metrics, c]).abs() for c in ('ci_lower_95', 'ci_upper_95')])
			note = ''

			if ties:
				d_rank = (mine.loc[list(RANKING), 'point_estimate'] - ref.loc[list(RANKING), 'point_estimate']).abs().max()
				note = f'; AUC/PR-AUC not compared: rounding ties, diff {d_rank:.1e}'

			checks.append(('v2 = model selected by NESTOR', same_as_nestor))
			checks.append((f'point estimates = NESTOR (max diff {d_point.max():.1e}{note})', bool(d_point.max() < TOL)))
			checks.append((f'95% CI = NESTOR (max diff {d_ci.max():.1e})', bool(d_ci.max() < TOL)))

		if same_as_nestor:
			summary = ref.reset_index()[['metric'] + cols].copy()
			summary['source'] = 'nestor'
		else:
			summary = recomputed[['metric'] + cols].copy()
			summary['source'] = 'recomputed_from_band'

		summary.insert(0, 'rule', rule)
		summary.insert(0, 'task', task)
		out_rows.append(summary)

		sel_rows.append({'task': task, 'rule': rule, 'label': row['label'], 'ML': row['ML'],
						 'complexity_class': row['complexity_class'], 'n_features': row['n_features_prediction'],
						 'inner_score': row['inner_score'], 'band_rank_by_score': row['band_rank_by_score'],
						 'band_size': len(band), 'skipped_without_prob': skipped,
						 'same_model_as_nestor': same_as_nestor})

	return pd.concat(out_rows, ignore_index=True), pd.DataFrame(sel_rows), checks


def main():

	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	src = ap.add_mutually_exclusive_group(required=True)
	src.add_argument('--battery', help='battery TSV with columns task and outdir (e.g. battery_NESTOR_battery.tsv)')
	src.add_argument('--nestor-dir', help='one NESTOR result folder (use with --task)')
	ap.add_argument('--task', help='task name for --nestor-dir')
	ap.add_argument('--out', required=True, help='output folder (must not exist)')
	ap.add_argument('--seed', type=int, default=1234, help='bootstrap seed, as in the NESTOR run [1234]')
	ap.add_argument('--n-bootstrap', type=int, default=2000, help='as in the NESTOR run [2000]')
	args = ap.parse_args()

	if os.path.exists(args.out):
		sys.exit(f'ERROR: {args.out} already exists')

	if args.battery:
		tasks = pd.read_csv(args.battery, sep='\t')[['task', 'outdir']].values.tolist()
	else:
		if not args.task:
			sys.exit('ERROR: --nestor-dir requires --task')
		tasks = [[args.task, args.nestor_dir]]

	metrics, selections, report = [], [], []
	n_fail = 0

	for task, outdir in tasks:

		try:
			m, s, checks = run_task(task, outdir, args.seed, args.n_bootstrap)
		except Exception as e:
			print(f'[{task}] ERROR: {e}')
			report.append({'task': task, 'check': 'run', 'passed': False, 'detail': str(e)})
			n_fail += 1
			continue

		ok = all(p for _, p in checks)
		n_fail += not ok
		metrics.append(m)
		selections.append(s)
		report += [{'task': task, 'check': c, 'passed': p, 'detail': ''} for c, p in checks]

		auc = m[m['metric'] == 'roc_auc'].set_index('rule')['point_estimate']
		sv1, sv2 = s.set_index('rule').loc['v1'], s.set_index('rule').loc['v2']
		print(f'[{task}] {"PASS" if ok else "FAIL"} | band {sv1["band_size"]} | '
			  f'v1: {sv1["ML"]} {sv1["n_features"]} feat, AUC {auc["v1"]:.3f} | '
			  f'v2: {sv2["ML"]} {sv2["n_features"]} feat, AUC {auc["v2"]:.3f}'
			  + ('' if ok else ' | ' + '; '.join(c for c, p in checks if not p)))

	os.makedirs(args.out)

	if metrics:
		pd.concat(metrics, ignore_index=True).to_csv(os.path.join(args.out, 'one_se_metrics.tsv'), sep='\t', index=False)
		pd.concat(selections, ignore_index=True).to_csv(os.path.join(args.out, 'one_se_selection.tsv'), sep='\t', index=False)

	pd.DataFrame(report).to_csv(os.path.join(args.out, 'checks.tsv'), sep='\t', index=False)

	print(f'\n{len(tasks) - n_fail}/{len(tasks)} task(s) passed all checks; outputs in {args.out}/')
	sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
	main()
