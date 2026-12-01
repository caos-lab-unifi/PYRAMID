#!/usr/bin/env python3
"""
Figure 2 - Held-out performance of the selected models, one row per task.

Forest plot of ROC-AUC and balanced accuracy on the held-out test set (used once), with
patient-level bootstrap 95% CI: top1 ensemble (primary result) and the one-SE model (rule v1),
with the one-SE rule v2 as a small sensitivity marker. Tasks are sorted by held-out size.

Source: <prior_correction>/recalibration_metrics.tsv, version "raw" (= NESTOR's own metrics,
checked by prior_correction.py against clinical_metrics_summary.tsv), and the held-out labels of
each task (tables/top1/outer_fold_0/table_pred.tsv).

Usage: python fig2_performance.py -c figures_config.json
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figcommon as fc

SERIES = [  # criterion in the metrics file, legend label, color, marker, offset, size
	('top1', 'top1 ensemble (primary)', fc.C['primary'], 'o', 0.0, 4.0),
	('one-se-v1', 'one-SE, rule v1', fc.C['secondary'], 'D', 0.22, 3.2),
	('one-se', 'one-SE, rule v2 (sensitivity)', fc.C['tertiary'], 's', -0.22, 2.6),
]
METRICS = [('roc_auc', 'ROC-AUC'), ('balanced_accuracy', 'Balanced accuracy')]


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	t = fc.tasks(cfg)

	m = pd.read_csv(os.path.join(cfg['prior_correction'], 'recalibration_metrics.tsv'), sep='\t')
	m = m[m['version'] == 'raw']

	rows = []
	for _, r in t.iterrows():
		_, y = fc.test_labels(r['outdir'])
		rows.append({'task': r['task'], 'n_test': len(y), 'n_pos': int(y.sum())})
	info = t.merge(pd.DataFrame(rows), on='task').sort_values('n_test', ascending=True).reset_index(drop=True)
	info['ylabel'] = [f'{s}  (n={n}, {p} pos.)' for s, n, p in zip(info['short_name'], info['n_test'], info['n_pos'])]

	fig, axes = plt.subplots(1, 2, figsize=(fc.WIDTH['double'], 0.27 * len(info) + 0.9), sharey=True)
	source = []

	for ax, (metric, title) in zip(axes, METRICS):

		for crit, _, color, marker, off, size in SERIES:
			for i, r in info.iterrows():
				v = m[(m['task'] == r['task']) & (m['criterion'] == crit) & (m['metric'] == metric)]
				if v.empty:
					continue
				pe, lo, hi = v[['point_estimate', 'ci_lower_95', 'ci_upper_95']].iloc[0]
				ax.errorbar(pe, i + off, xerr=[[pe - lo], [hi - pe]], fmt=marker, color=color, ms=size,
							mfc=color if crit == 'top1' else 'white', mew=0.8, elinewidth=0.8 if crit == 'top1' else 0.6,
							capsize=0, zorder=3 if crit == 'top1' else 2)
				source.append({'task': r['task'], 'criterion': crit, 'metric': metric, 'point_estimate': pe,
							   'ci_lower_95': lo, 'ci_upper_95': hi, 'n_test': r['n_test'], 'n_pos': r['n_pos']})

		ax.axvline(0.5, color=fc.C['grey'], lw=0.6, ls='--', zorder=1)
		for i in range(len(info)):
			if i % 2 == 0:
				ax.axhspan(i - 0.5, i + 0.5, color='#F4F4F4', zorder=0, lw=0)
		ax.set_xlim(0, 1.0)
		ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
		ax.set_xlabel(title)
		ax.set_ylim(-0.6, len(info) - 0.4)

	axes[0].set_yticks(range(len(info)))
	axes[0].set_yticklabels(info['ylabel'])
	axes[1].tick_params(axis='y', length=0)

	handles = [Line2D([], [], color=c, marker=mk, ls='', ms=s, mfc=c if crit == 'top1' else 'white', label=lab)
			   for crit, lab, c, mk, _, s in SERIES]
	handles.append(Line2D([], [], color=fc.C['grey'], ls='--', lw=0.6, label='chance (0.5)'))
	fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.55, -0.02))
	fig.subplots_adjust(bottom=0.16, wspace=0.10)

	fc.save(fig, cfg, 'fig2_performance', pd.DataFrame(source))


if __name__ == '__main__':
	main()
