#!/usr/bin/env python3
"""
Supplementary Figure S3 - Optimism of the selected models versus training-set size.

Optimism = inner score (training CV) minus held-out balanced accuracy, for the single best pipeline
by inner score and for the top1 ensemble (as in Figure 3b), against the number of training patients
(and, in b, against the number of training patients of the minority class). The two points of
a task share the same x and are joined by a gray line. (c) The three quantities together: held-out
balanced accuracy of the top1 ensemble against the number of training patients, color = optimism of
the top1 ensemble (inner score - held-out BA) on a diverging scale centered on 0 (red: inner score above
the held-out value; blue: below), one point per task. Spearman's rho across the tasks;
12 tasks, so the trends are descriptive.

Source: <out>/fig3_selection_bias.source_data.tsv (run fig3_selection_bias.py first);
task_metadata (training size); <prior_correction>/tasks.tsv (training positives).

Usage: python figS3_optimism_size.py -c figures_config.json
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import figcommon as fc


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	f3 = os.path.join(cfg['out'], 'fig3_selection_bias.source_data.tsv')
	if not os.path.exists(f3):
		sys.exit(f'ERROR: {f3} not found - run fig3_selection_bias.py first')
	s = pd.read_csv(f3, sep='\t')
	pc = pd.read_csv(os.path.join(cfg['prior_correction'], 'tasks.tsv'), sep='\t')
	pc['n_train'] = pc['n_train_neg'] + pc['n_train_pos']
	pc['n_minority'] = pc[['n_train_neg', 'n_train_pos']].min(axis=1)
	d = s.merge(pc[['task', 'n_train', 'n_minority']], on='task')

	fig = plt.figure(figsize=(fc.WIDTH['double'], 5.6))
	gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.42)
	g_top = gs[0].subgridspec(1, 2, wspace=0.08)
	g_bot = gs[1].subgridspec(1, 3, width_ratios=[0.22, 1, 0.3])
	ax_a = fig.add_subplot(g_top[0, 0])
	axes = [ax_a, fig.add_subplot(g_top[0, 1], sharey=ax_a)]
	plt.setp(axes[1].get_yticklabels(), visible=False)
	src, labelled = [], []
	for ax, xcol, xlab, letter in ((axes[0], 'n_train', 'Training patients (log scale)', 'a'),
								   (axes[1], 'n_minority', 'Training patients in the minority class (log scale)', 'b')):
		ax.vlines(d[xcol], d[['optimism_best', 'optimism_top1']].min(axis=1), d[['optimism_best', 'optimism_top1']].max(axis=1),
				  color=fc.C['light'], lw=0.8, zorder=1)
		for col, color, mk, lab in (('optimism_best', fc.C['grey'], 'o', 'single best pipeline by inner score'),
									('optimism_top1', fc.C['primary'], 'D', 'top1 ensemble')):
			rho, p = spearmanr(d[xcol], d[col])
			ax.scatter(d[xcol], d[col], s=14, marker=mk, edgecolors=color,
					   lw=0.8, label=f'{lab} (ρ = {rho:.2f})', zorder=3, facecolors='white' if col == 'optimism_best' else color)
			src.append({'x': xcol, 'y': col, 'spearman_rho': rho, 'p_value': p, 'n_tasks': len(d)})
		ax.axhline(0, color='black', lw=0.5)
		ax.set_xscale('log')
		ticks = [v for v in (10, 20, 50, 100, 200, 500, 1000, 2000) if d[xcol].min() / 1.3 <= v <= d[xcol].max() * 2.6]
		ax.set_xticks(ticks)
		ax.set_xticklabels([str(v) for v in ticks])
		ax.xaxis.set_minor_locator(plt.NullLocator())
		ax.set_xlim(d[xcol].min() / 1.3, d[xcol].max() * 2.6)
		ax.set_xlabel(xlab)
		labelled.append((ax, xcol))
		ax.legend(frameon=False, fontsize=5.5, loc='upper right')
		fc.panel_label(ax, letter, x=-0.12 if letter == 'a' else -0.04)
	lo = min(d['optimism_best'].min(), d['optimism_top1'].min())
	hi = max(d['optimism_best'].max(), d['optimism_top1'].max())
	axes[0].set_ylim(lo - 0.04, hi + 0.08)
	for ax, xcol in labelled:
		obst = np.vstack([np.column_stack([d[xcol], d['optimism_top1']]), np.column_stack([d[xcol], d['optimism_best']])])
		fc.repel_labels(ax, d[xcol].values, d['optimism_top1'].values, d['short_name'].tolist(), fontsize=4.8, color=fc.C['primary'],
						obstacles=obst)
	axes[0].set_ylabel('Optimism (inner − held-out BA)')

	# (c) held-out BA of the top1 vs training size, color = optimism of the top1
	ax_c = fig.add_subplot(g_bot[0, 1])
	# diverging scale centered on 0: red = optimistic (inner > held-out), blue = pessimistic
	lim = float(np.nanmax(np.abs(d['optimism_top1'])))
	sc = ax_c.scatter(d['n_train'], d['top1_test_ba'], c=d['optimism_top1'], cmap='RdBu_r', norm=mcolors.TwoSlopeNorm(0, -lim, lim),
					  s=30, edgecolors=fc.C['grey'], lw=0.5, zorder=3)
	rho, p = spearmanr(d['n_train'], d['top1_test_ba'])
	src.append({'x': 'n_train', 'y': 'top1_test_ba', 'spearman_rho': rho, 'p_value': p, 'n_tasks': len(d)})
	ax_c.axhline(0.5, color=fc.C['grey'], lw=0.5, ls=':')
	ax_c.set_xscale('log')
	ticks = [v for v in (50, 100, 200, 500, 1000, 2000) if d['n_train'].min() / 1.3 <= v <= d['n_train'].max() * 1.6]
	ax_c.set_xticks(ticks)
	ax_c.set_xticklabels([str(v) for v in ticks])
	ax_c.xaxis.set_minor_locator(plt.NullLocator())
	ax_c.set_xlim(d['n_train'].min() / 1.3, d['n_train'].max() * 1.6)
	ax_c.set_ylim(min(0.45, d['top1_test_ba'].min() - 0.03), max(0.9, d['top1_test_ba'].max() + 0.05))
	ax_c.set_xlabel('Training patients (log scale)')
	ax_c.set_ylabel('Held-out BA of the top1 ensemble')
	ax_c.text(0.03, 0.97, f'ρ = {rho:.2f}', transform=ax_c.transAxes, va='top', fontsize=5.8)
	cb = fig.colorbar(sc, ax=ax_c, fraction=0.04, pad=0.02)
	cb.set_label('Optimism of the top1\n(inner − held-out BA)', fontsize=5.8)
	cb.ax.tick_params(labelsize=5.2)
	fc.panel_label(ax_c, 'c', x=-0.12)
	fc.repel_labels(ax_c, d['n_train'].values, d['top1_test_ba'].values, d['short_name'].tolist(), fontsize=4.8, color='black')

	out = d[['task', 'short_name', 'n_train', 'n_minority', 'optimism_best', 'optimism_top1', 'top1_test_ba']]
	fc.save(fig, cfg, 'figS3_optimism_size', pd.concat([out, pd.DataFrame(src)], ignore_index=True))


if __name__ == '__main__':
	main()
