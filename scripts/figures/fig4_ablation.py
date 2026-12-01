#!/usr/bin/env python3
"""
Figure 4 - What the search adds: selection strategies compared on the existing pipeline pool.

Held-out balanced accuracy, one row per task (dot chart): the pool median (held-out) (median held-out
balanced accuracy of all completed pipelines of the task; a descriptive reference, not a configuration
chosen in advance; one value per task, no resampling), a pre-specified default pipeline (z-score + Lasso + L2 logistic regression,
no resampling), the single best pipeline by inner score, the one-SE model (rule v1) and the
top1 (primary)/top5/top10 ensembles. Rows sorted by the improvement of top1 over the pool median
(largest at the top), which is written at the right of each row.

The search-budget panel (formerly 4a) is now a supplementary figure with one panel per dataset:
figS4_search_budget.py.

The held-out values of non-selected pipelines are DESCRIPTIVE (computed after selection, never used
for it). Pipelines with a Perceptron classifier (3 of the 15 classifier variants, about 20% of the
pipelines) are not shown: they produce no native probabilities, and the full-pool export stores
held-out probabilities only. They take part in the search and in the selected models normally
(their probabilities are calibrated within the training set), so Figure 2, Figure S1 (calibration) and
the tables include them. Adding them here would require refitting thousands of pipelines per task for a
descriptive analysis.

Source: full_pool_validation_predictions.tsv (+ ptid, table_pred) of each task;
<prior_correction>/recalibration_metrics.tsv (raw) for the ensembles and the one-SE model.

Usage: python fig4_ablation.py -c figures_config.json
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import figcommon as fc

DEFAULT_PIPELINE = 'scaler__none__Lasso__LogisticRegression_l2'
STRATEGIES = [  # key, label
	('random', 'Pool median\n(held-out)'),
	('default', 'Default\npipeline'),
	('best', 'Best single\n(inner)'),
	('one-se-v1', 'One-SE\n(v1)'),
	('top1', 'top1'),
	('top5', 'top5'),
	('top10', 'top10'),
]


def plot_strategies(ax_b, strat):

	'''Dot chart of the held-out BA of each strategy, one row per task.'''

	# one row per task, sorted by the improvement of top1 over the pool median
	strat['improvement'] = strat['top1'] - strat['random']
	d = strat.sort_values('improvement', ascending=True).reset_index(drop=True)   # largest at the top
	y = np.arange(len(d))
	ax_b.hlines(y, d[['random', 'top1']].min(axis=1), d[['random', 'top1']].max(axis=1), color=fc.C['sky'], lw=2.2, alpha=0.35, zorder=1)
	ax_b.axvline(0.5, color=fc.C['grey'], lw=0.6, ls='--', zorder=0)
	styles = {  # key: marker, size, face, edge, z
		'random': ('o', 16, 'white', fc.C['grey'], 2), 'default': ('s', 13, fc.C['light'], fc.C['grey'], 2),
		'best': ('^', 16, fc.C['light'], fc.C['grey'], 2), 'one-se-v1': ('D', 12, fc.C['light'], fc.C['grey'], 2),
		'top10': ('o', 10, fc.C['sky'], fc.C['sky'], 3), 'top5': ('o', 10, 'white', fc.C['sky'], 3),
		'top1': ('o', 30, fc.C['primary'], 'white', 4)}
	names = dict(STRATEGIES)
	for k, (mk, sz, fcol, ecol, z) in styles.items():
		ax_b.scatter(d[k], y, marker=mk, s=sz, facecolor=fcol, edgecolor=ecol, linewidth=0.6, zorder=z,
					 label=names[k].replace('\n', ' ') + (' (primary)' if k == 'top1' else ''))
	for i, v in enumerate(d['improvement']):
		ax_b.text(1.005, i, f'{v:+.2f}', transform=ax_b.get_yaxis_transform(), va='center', fontsize=5.6,
				  color=fc.C['primary'] if v > 0 else fc.C['red'])
	ax_b.text(1.005, len(d) - 0.35, 'top1 −\npool median', transform=ax_b.get_yaxis_transform(), va='bottom', fontsize=5.2, color=fc.C['grey'])
	ax_b.set_yticks(y)
	ax_b.set_yticklabels([fc.task_label(r) for _, r in d.iterrows()], fontsize=6)
	ax_b.set_ylim(-0.6, len(d) - 0.4)
	ax_b.set_xlabel('Held-out balanced accuracy')
	ax_b.grid(axis='y', color=fc.C['light'], lw=0.3)
	ax_b.set_axisbelow(True)
	ax_b.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.45, -0.14), ncol=4, fontsize=5.5,
				handletextpad=0.2, columnspacing=0.8)

	return strat


def main():

	ap = argparse.ArgumentParser()
	ap.add_argument('-c', '--config', default='figures_config.json')
	args = ap.parse_args()

	cfg = fc.load_config(args.config)
	fc.setup_style()
	t = fc.add_run_counts(cfg, fc.tasks(cfg))

	m = pd.read_csv(os.path.join(cfg['prior_correction'], 'recalibration_metrics.tsv'), sep='\t')
	m = m[(m['version'] == 'raw') & (m['metric'] == 'balanced_accuracy')]

	strat = []
	for _, r in t.iterrows():
		fp = fc.full_pool(r['outdir'])
		row = {'task': r['task'], 'short_name': r['short_name'], 'n_train_run': r.get('n_train_run'), 'n_test_run': r.get('n_test_run'),
			   'random': fp['test_ba'].median(),
			   'default': fp.loc[fp['label'] == DEFAULT_PIPELINE, 'test_ba'].mean(),
			   'best': fp.loc[fp['inner_score'].idxmax(), 'test_ba']}
		for crit in ('one-se-v1', 'top1', 'top5', 'top10'):
			v = m[(m['task'] == r['task']) & (m['criterion'] == crit)]['point_estimate']
			row[crit] = float(v.iloc[0]) if len(v) else np.nan
		strat.append(row)
	strat = pd.DataFrame(strat)

	fig, ax_b = plt.subplots(figsize=(fc.WIDTH['onehalf'], 3.4))

	strat = plot_strategies(ax_b, strat)

	keys = [k for k, _ in STRATEGIES]
	strat_long = strat.melt(id_vars=['task', 'short_name', 'improvement'], value_vars=keys, var_name='strategy', value_name='heldout_ba')
	fc.save(fig, cfg, 'fig4_ablation', strat_long)


if __name__ == '__main__':
	main()
