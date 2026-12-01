#!/usr/bin/env python3
"""
Figure 3 - Selection bias: inner cross-validation score versus held-out performance.

(a) For every task, all completed non-Perceptron pipelines: inner score (balanced accuracy, mean over the inner
folds of the training set - the score NESTOR ranks on) against held-out balanced accuracy, with the
non-Perceptron top1 members highlighted (blue) and Spearman's rho of the two. (b) Optimism per task: inner score minus
held-out balanced accuracy, for the single best pipeline by inner score and for the top1 ensemble.
For the top1 ensemble, the inner score is the mean inner score of its members shown in (a), i.e. its
non-Perceptron members (the Perceptron members are not in the exported pool).
Tasks in the same order in (a) and (b): by Spearman's rho, highest first (--order rho, default), or
by number of patients, largest first (--order n); labels "task (n = training + test patients analyzed)".

The held-out scores of the non-selected pipelines are DESCRIPTIVE: NESTOR computed them after the
selection and never used them for any choice. Pipelines with a Perceptron classifier (3 of the 15 classifier variants, about 20% of the
pipelines) are not shown: they produce no native probabilities, and the full-pool export stores
held-out probabilities only. They take part in the search and in the selected models normally
(their probabilities are calibrated within the training set), so Figure 2, Figure S1 (calibration) and
the tables include them. Adding them here would require refitting thousands of pipelines per task for a
descriptive analysis.

Source: <outdir>/candidate_pool.tsv (not needed: inner scores are also in the full-pool file),
full_pool_validation_predictions.tsv, full_pool_validation_ptid.tsv, ensemble_export.top1.tsv,
tables/top1/outer_fold_0/table_pred.tsv; top1 held-out balanced accuracy from
<prior_correction>/recalibration_metrics.tsv (raw).

Usage: python fig3_selection_bias.py -c figures_config.json [--order rho|n] [--name fig3_selection_bias]
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

import figcommon as fc


def main():

	ap = argparse.ArgumentParser()
	ap.add_argument('-c', '--config', default='figures_config.json')
	ap.add_argument('--order', choices=['rho', 'n'], default='rho',
					help='task order: Spearman rho (highest first) or number of patients (largest first) [rho]')
	ap.add_argument('--name', default='fig3_selection_bias', help='output name [fig3_selection_bias]')
	args = ap.parse_args()

	cfg = fc.load_config(args.config)
	fc.setup_style()
	t = fc.add_run_counts(cfg, fc.tasks(cfg))

	m = pd.read_csv(os.path.join(cfg['prior_correction'], 'recalibration_metrics.tsv'), sep='\t')
	m = m[(m['version'] == 'raw') & (m['metric'] == 'balanced_accuracy') & (m['criterion'] == 'top1')].set_index('task')

	pools, summary = {}, []
	for _, r in t.iterrows():
		fp = fc.full_pool(r['outdir'])
		top1 = set(fc.selected_labels(r['outdir'], 'top1'))
		fp['top1'] = fp['label'].isin(top1)
		pools[r['task']] = fp
		best = fp.loc[fp['inner_score'].idxmax()]
		rho = spearmanr(fp['inner_score'], fp['test_ba']).correlation
		summary.append({'task': r['task'], 'short_name': r['short_name'], 'n_patients': fc.n_patients(r), 'label': fc.task_label(r),
						'n_pipelines': len(fp), 'spearman_rho': rho,
						'best_inner': best['inner_score'], 'best_test_ba': best['test_ba'],
						'top1_inner_mean': fp.loc[fp['top1'], 'inner_score'].mean(),
						'top1_test_ba': m.loc[r['task'], 'point_estimate'] if r['task'] in m.index else np.nan,
						'pool_test_ba_median': fp['test_ba'].median()})
	s = pd.DataFrame(summary)
	s['optimism_best'] = s['best_inner'] - s['best_test_ba']
	s['optimism_top1'] = s['top1_inner_mean'] - s['top1_test_ba']
	key = 'spearman_rho' if args.order == 'rho' else 'n_patients'
	s = s.sort_values(key, ascending=False).reset_index(drop=True)

	n = len(s)
	ncol = 6
	nrow = int(np.ceil(n / ncol))
	fig = plt.figure(figsize=(fc.WIDTH['double'], 1.45 * nrow + 2.2))
	gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1] * nrow + [1.25], hspace=0.8, wspace=0.35)

	for k, r in s.iterrows():
		ax = fig.add_subplot(gs[k // ncol, k % ncol])
		fp = pools[r['task']]
		rest = fp[~fp['top1']]
		ax.scatter(rest['inner_score'], rest['test_ba'], s=1.5, color=fc.C['light'], lw=0, rasterized=True)
		sel = fp[fp['top1']]
		ax.scatter(sel['inner_score'], sel['test_ba'], s=3, color=fc.C['primary'], lw=0, rasterized=True)
		lo = min(0.3, fp['inner_score'].min(), fp['test_ba'].min())
		ax.plot([0, 1], [0, 1], color=fc.C['grey'], lw=0.5, ls='--')
		ax.axhline(0.5, color=fc.C['grey'], lw=0.4, ls=':')
		ax.set_xlim(max(0.3, fp['inner_score'].min() - 0.02), min(1.0, fp['inner_score'].max() + 0.03))
		ax.set_ylim(0.2, 1.0)
		ax.set_title(r['label'].replace(' (n=', '\n(n='), fontsize=6.2, pad=2, linespacing=1.1)
		ax.text(0.03, 0.97, f'ρ = {r["spearman_rho"]:.2f}', transform=ax.transAxes, va='top', fontsize=5.8)
		ax.tick_params(labelsize=5.5)
		if k % ncol == 0:
			ax.set_ylabel('Held-out BA', fontsize=6)
		if k // ncol == nrow - 1 or k + ncol >= n:
			ax.set_xlabel('Inner BA', fontsize=6)
		if k == 0:
			fc.panel_label(ax, 'a', x=-0.45, y=1.12)

	ax = fig.add_subplot(gs[nrow, :])
	x = np.arange(n)
	ax.bar(x - 0.18, s['optimism_best'], width=0.34, color=fc.C['light'], edgecolor=fc.C['grey'], lw=0.5, label='single best pipeline by inner score')
	ax.bar(x + 0.18, s['optimism_top1'], width=0.34, color=fc.C['primary'], label='top1 ensemble (inner score = mean inner score of its non-Perceptron members)')
	ax.axhline(0, color='black', lw=0.6)
	ax.set_xticks(x)
	ax.set_xticklabels(s['label'], rotation=30, ha='right', fontsize=6)
	ax.set_ylabel('Optimism\n(inner − held-out BA)')
	ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1.0, 0.97), ncol=2)
	fc.panel_label(ax, 'b', x=-0.06, y=1.02)

	handles = [Line2D([], [], marker='o', ls='', color=fc.C['light'], ms=3, label='completed non-Perceptron pipelines (held-out values descriptive only)'),
			   Line2D([], [], marker='o', ls='', color=fc.C['primary'], ms=3, label='top1 members (non-Perceptron)'),
			   Line2D([], [], color=fc.C['grey'], ls='--', lw=0.6, label='inner = held-out')]
	fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))

	fc.save(fig, cfg, args.name, s)


if __name__ == '__main__':
	main()
