#!/usr/bin/env python3
"""
Supplementary Figure S8 - Sensitivity to the inner selection metric (balanced accuracy vs ROC-AUC).

The primary battery uses balanced accuracy as the inner-CV metric (feature selection, hyperparameter
tuning and the inner score that defines the ensembles). The same battery was
rerun with --metric roc_auc (same NESTOR, data, split, search space and seeds; only the inner
metric changes). For each task and ensemble criterion:
  (a) paired difference of held-out ROC-AUC, selection by AUC minus selection by BA, with patient
      bootstrap 95% CI (the same resamples for both ensembles);
  (b) the same for held-out balanced accuracy (threshold 0.5 on the probabilities as trained);
  (c) agreement of the two selections on training data only: Spearman correlation between the
      inner-CV rankings of all pipelines (BA vs AUC) and overlap of the two top1 sets (Jaccard).
The figure shows top1 (primary); top5 and top10 are in the table.

Ensemble probability = uniform mean of the members' held-out probabilities (as NESTOR). The point
estimates are checked against NESTOR's clinical_metrics_summary.tsv of each run (column check_*).

Config keys: "battery" (BA run, as for the other figures) and "battery_auc" (battery TSV of the
roc_auc run, columns task, outdir), optional "override_auc" {task: outdir}.
Writes figS8_metric_sensitivity.pdf/.png/.source_data.tsv and tableS6_metric_sensitivity.tsv.

Usage: python figS8_metric_sensitivity.py -c figures_config.json
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata

import figcommon as fc

CRITERIA = ('top1', 'top5', 'top10')
N_BOOT, SEED = 2000, 1234


def auc_rows(y, P):

	'''ROC-AUC (Mann-Whitney, ties = 1/2) of each row of P (scores) for labels y (1-D, same for all rows).'''

	r = np.apply_along_axis(rankdata, 1, P)
	pos = y == 1
	n1, n0 = pos.sum(), (~pos).sum()
	return (r[:, pos].sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def ensemble(outdir, crit, ptid_order):

	'''Uniform-mean held-out probability of the ensemble, aligned to ptid_order; members without
	probabilities are dropped (count returned).'''

	rows = pd.read_csv(os.path.join(outdir, f'ensemble_export.{crit}.tsv'), sep='\t')
	ps, dropped = [], 0
	for _, r in rows.iterrows():
		if not (isinstance(r['prob'], str) and r['prob'].strip()):
			dropped += 1
			continue
		s = pd.Series([float(v) for v in r['prob'].split(',')], index=str(r['ptid']).split(','))
		s = s.reindex(ptid_order)
		if s.isna().any():
			raise ValueError(f'{outdir} {crit} {r["label"]}: held-out patients without probability')
		ps.append(s.values)
	return np.mean(ps, axis=0), rows['label'].tolist(), dropped


def nestor_point(outdir, crit, metric):

	f = os.path.join(outdir, 'clinical_metrics_summary.tsv')
	if not os.path.exists(f):
		return np.nan
	m = pd.read_csv(f, sep='\t')
	m = m[(m['criterion'] == crit) & (m['metric'] == metric)]
	return float(m['point_estimate'].iloc[0]) if len(m) else np.nan


def paired(y, pa, pb, rng_idx):

	'''Point estimates and bootstrap of (b - a) for AUC and BA. rng_idx: n_boot x n resample indices.'''

	out = {}
	P = np.vstack([pa, pb])
	out['auc'] = auc_rows(y, P)
	out['ba'] = fc.balanced_accuracy(y, P)
	d_auc, d_ba = [], []
	for idx in rng_idx:
		yy = y[idx]
		if yy.min() == yy.max():
			continue
		Q = P[:, idx]
		a = auc_rows(yy, Q)
		b = fc.balanced_accuracy(yy, Q)
		d_auc.append(a[1] - a[0])
		d_ba.append(b[1] - b[0])
	for k, d in (('auc', np.array(d_auc)), ('ba', np.array(d_ba))):
		out[f'd_{k}_lo'], out[f'd_{k}_hi'] = np.quantile(d, [0.025, 0.975])
		out[f'd_{k}_p'] = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
	out['n_boot_valid'] = len(d_auc)
	return out


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	if not cfg.get('battery_auc') or not os.path.exists(cfg['battery_auc']):
		print('note: "battery_auc" not set or not found - Figure S8 skipped')
		return

	t = fc.tasks(cfg)
	b = pd.read_csv(cfg['battery_auc'], sep='\t')[['task', 'outdir']]
	auc_dir = dict(zip(b['task'], b['outdir']))
	auc_dir.update(cfg.get('override_auc', {}))

	rows = []
	for _, r in t.iterrows():
		if r['task'] not in auc_dir:
			print(f'warning: {r["task"]} not in {cfg["battery_auc"]} - skipped')
			continue
		d_ba, d_auc = r['outdir'], auc_dir[r['task']]
		ptid, y = fc.test_labels(d_ba)
		ptid2, y2 = fc.test_labels(d_auc)
		if set(ptid) != set(ptid2) or not np.array_equal(pd.Series(y2, index=ptid2).reindex(ptid).values, y):
			raise ValueError(f'{r["task"]}: the two runs do not share the same held-out patients/labels')

		# training-only agreement: inner ranking of all pipelines
		pa = pd.read_csv(os.path.join(d_ba, 'candidate_pool.tsv'), sep='\t', usecols=['label', 'inner_score'])
		pb = pd.read_csv(os.path.join(d_auc, 'candidate_pool.tsv'), sep='\t', usecols=['label', 'inner_score'])
		m = pa.merge(pb, on='label', suffixes=('_ba', '_auc')).dropna()
		rho = spearmanr(m['inner_score_ba'], m['inner_score_auc']).correlation

		rng = np.random.default_rng(SEED)
		idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))

		for crit in CRITERIA:
			p_ba, lab_ba, drop_ba = ensemble(d_ba, crit, ptid)
			p_auc, lab_auc, drop_auc = ensemble(d_auc, crit, ptid)
			s = paired(y, p_ba, p_auc, idx)
			A, B = set(lab_ba), set(lab_auc)
			rows.append({
				'task': r['task'], 'short_name': r['short_name'], 'criterion': crit, 'n_test': len(y), 'n_events': int(y.sum()),
				'auc_sel_ba': s['auc'][0], 'auc_sel_auc': s['auc'][1], 'd_auc': s['auc'][1] - s['auc'][0],
				'd_auc_lo': s['d_auc_lo'], 'd_auc_hi': s['d_auc_hi'], 'd_auc_p': s['d_auc_p'],
				'ba_sel_ba': s['ba'][0], 'ba_sel_auc': s['ba'][1], 'd_ba': s['ba'][1] - s['ba'][0],
				'd_ba_lo': s['d_ba_lo'], 'd_ba_hi': s['d_ba_hi'], 'd_ba_p': s['d_ba_p'],
				'n_members_ba': len(A), 'n_members_auc': len(B), 'n_common': len(A & B),
				'jaccard': len(A & B) / len(A | B), 'spearman_inner': rho, 'n_pipelines_compared': len(m),
				'members_dropped_ba': drop_ba, 'members_dropped_auc': drop_auc, 'n_bootstrap_valid': s['n_boot_valid'],
				'check_auc_ba_run': s['auc'][0] - nestor_point(d_ba, crit, 'roc_auc'),
				'check_auc_auc_run': s['auc'][1] - nestor_point(d_auc, crit, 'roc_auc'),
				'check_ba_ba_run': s['ba'][0] - nestor_point(d_ba, crit, 'balanced_accuracy'),
				'check_ba_auc_run': s['ba'][1] - nestor_point(d_auc, crit, 'balanced_accuracy'),
			})
		print(f'{r["short_name"]}: rho {rho:.2f}, top1 common {rows[-3]["n_common"]}/{rows[-3]["n_members_ba"]}, '
			  f'dAUC {rows[-3]["d_auc"]:+.3f}, dBA {rows[-3]["d_ba"]:+.3f}')

	d = pd.DataFrame(rows)
	fc.save_table(cfg, 'tableS6_metric_sensitivity', d)
	chk = d.filter(like='check_').abs().max()
	print('max |difference| vs NESTOR point estimates:', ', '.join(f'{k} {v:.1e}' for k, v in chk.items()),
		  '(AUC may differ slightly with tied probabilities)')

	# ---- figure (top1)
	f1 = d[d['criterion'] == 'top1'].sort_values('d_auc').reset_index(drop=True)
	yy = np.arange(len(f1))
	fig, axes = plt.subplots(1, 3, figsize=(fc.WIDTH['double'], 0.22 * len(f1) + 1.1), sharey=True,
							 gridspec_kw={'wspace': 0.1, 'width_ratios': [1, 1, 1]})
	for ax, k, xl in ((axes[0], 'auc', 'Δ held-out ROC-AUC\n(selected by AUC − by BA)'),
					  (axes[1], 'ba', 'Δ held-out balanced accuracy\n(selected by AUC − by BA)')):
		sig = f1[f'd_{k}_p'] < 0.05
		ax.axvline(0, color=fc.C['grey'], lw=0.6, ls='--', zorder=0)
		ax.hlines(yy, f1[f'd_{k}_lo'], f1[f'd_{k}_hi'], color=fc.C['primary'], lw=0.9)
		ax.scatter(f1[f'd_{k}'], yy, s=16, zorder=3, color=np.where(sig, fc.C['primary'], 'white'),
				   edgecolor=fc.C['primary'], lw=0.8)
		ax.set_xlabel(xl)
		lim = np.nanmax(np.abs(f1[[f'd_{k}_lo', f'd_{k}_hi']].values)) * 1.08
		ax.set_xlim(-lim, lim)
	c = axes[2]
	c.scatter(f1['spearman_inner'], yy, s=16, marker='o', color=fc.C['secondary'], label='Spearman ρ, inner rankings', zorder=3)
	c.scatter(f1['jaccard'], yy, s=18, marker='D', color=fc.C['tertiary'], label='Jaccard, top1 sets', zorder=3)
	c.set_xlim(-0.03, 1.03)
	c.set_xlabel('Agreement of the two selections\n(training data only)')
	axes[0].set_yticks(yy)
	axes[0].set_yticklabels(f1['short_name'])
	axes[0].set_ylim(-0.7, len(f1) - 0.3)
	for ax in axes:
		ax.grid(axis='y', color=fc.C['light'], lw=0.4)
		ax.set_axisbelow(True)
	from matplotlib.lines import Line2D
	h = [Line2D([], [], marker='o', ls='-', color=fc.C['primary'], mfc=fc.C['primary'], ms=4, lw=0.9, label='bootstrap p < 0.05'),
		 Line2D([], [], marker='o', ls='-', color=fc.C['primary'], mfc='white', ms=4, lw=0.9, label='p ≥ 0.05 (95% CI)')]
	h += c.get_legend_handles_labels()[0]
	fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, -0.04), ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.5)
	for ax, l, x in zip(axes, 'abc', (-0.42, -0.06, -0.06)):
		fc.panel_label(ax, l, x=x)
	fc.save(fig, cfg, 'figS8_metric_sensitivity', f1)


if __name__ == '__main__':
	main()
