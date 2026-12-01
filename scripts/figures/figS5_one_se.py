#!/usr/bin/env python3
"""
Supplementary Figure S5 - One-SE rule: v1 (fewest features, primary) versus v2 (classifier
complexity class, then features; sensitivity analysis).

Both rules pick from the same one-SE band (pipelines whose inner score is within one SE of the best).
(a) Size of the band (number of pipelines within one SE of the best); (b) number of features of the
model chosen by each rule; (c) held-out ROC-AUC and (d) balanced accuracy with patient bootstrap 95% CI.
Band size and number of features are different quantities and have separate axes.

Source: ensemble_export.one-se-band.tsv and ensemble_export.one-se.tsv of each task (v1 is the band
row with the fewest features, ties by inner score then label, as in scripts/prior_correction.py);
<prior_correction>/recalibration_metrics.tsv (raw) for the metrics.

Usage: python figS5_one_se.py -c figures_config.json
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import figcommon as fc
from calibration_helpers import load_prior_correction

RULES = [('one-se-v1', 'v1 (fewest features)', fc.C['secondary'], 'D'), ('one-se', 'v2 (complexity, then features)', fc.C['tertiary'], 's')]


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	pc = load_prior_correction()
	t = fc.tasks(cfg)
	m = pd.read_csv(os.path.join(cfg['prior_correction'], 'recalibration_metrics.tsv'), sep='\t')
	m = m[m['version'] == 'raw'].set_index(['task', 'criterion', 'metric'])

	rows = []
	for _, r in t.iterrows():
		band = pd.read_csv(os.path.join(r['outdir'], 'ensemble_export.one-se-band.tsv'), sep='\t')
		usable = [x for _, x in band.iterrows() if isinstance(x['prob'], str) and x['prob'].strip()]
		v1 = sorted(usable, key=pc.V1_KEY)[0]
		v2 = pd.read_csv(os.path.join(r['outdir'], 'ensemble_export.one-se.tsv'), sep='\t').iloc[0]
		for crit, mod in (('one-se-v1', v1), ('one-se', v2)):
			row = {'task': r['task'], 'short_name': r['short_name'], 'band_size': len(band), 'rule': crit, 'label': mod['label'],
				   'classifier': mod['ML'], 'n_features': int(mod['n_features_prediction']), 'inner_score': mod['inner_score']}
			for metric in ('roc_auc', 'balanced_accuracy'):
				key = (r['task'], crit, metric)
				row.update({f'{metric}': m.loc[key, 'point_estimate'] if key in m.index else np.nan,
							f'{metric}_lo': m.loc[key, 'ci_lower_95'] if key in m.index else np.nan,
							f'{metric}_hi': m.loc[key, 'ci_upper_95'] if key in m.index else np.nan})
			rows.append(row)
	d = pd.DataFrame(rows)
	order = d.drop_duplicates('task').sort_values('band_size')['task'].tolist()
	pos = {k: i for i, k in enumerate(order)}
	names = d.drop_duplicates('task').set_index('task')['short_name']

	fig, axes = plt.subplots(1, 4, figsize=(fc.WIDTH['double'], 0.24 * len(order) + 1.1), sharey=True,
							 gridspec_kw={'width_ratios': [0.75, 0.75, 1, 1], 'wspace': 0.18})
	for i in range(len(order)):
		for ax in axes:
			if i % 2 == 0:
				ax.axhspan(i - 0.5, i + 0.5, color='#F4F4F4', zorder=0, lw=0)

	# (a) band size: pipelines within one SE of the best
	ax = axes[0]
	b = d.drop_duplicates('task')
	ax.barh([pos[k] for k in b['task']], b['band_size'], height=0.55, color=fc.C['grey'], alpha=0.6, zorder=2)
	for _, x in b.iterrows():
		ax.text(x['band_size'] * 1.15, pos[x['task']], f"{int(x['band_size'])}", va='center', fontsize=5.5, color=fc.C['grey'])
	ax.set_xscale('log')
	ax.set_xlim(0.8, b['band_size'].max() * 6)
	ax.set_xlabel('One-SE band size\n(pipelines, log)')
	ax.set_yticks(range(len(order)))
	ax.set_yticklabels([names[k] for k in order])
	fc.panel_label(ax, 'a', x=-0.75, y=1.0)

	# (b) features of the model chosen by each rule
	ax = axes[1]
	for (crit, lab, color, mk), off in zip(RULES, (0.15, -0.15)):
		s = d[d['rule'] == crit]
		ax.scatter(s['n_features'], [pos[k] + off for k in s['task']], marker=mk, s=12, color=color, zorder=3)
	ax.set_xscale('log')
	ax.set_xlabel('Features of the\nchosen model (log)')
	ax.tick_params(axis='y', length=0)
	fc.panel_label(ax, 'b', x=-0.05, y=1.0)

	for ax, metric, xlab, letter in ((axes[2], 'roc_auc', 'ROC-AUC (held-out)', 'c'), (axes[3], 'balanced_accuracy', 'Balanced accuracy (held-out)', 'd')):
		for (crit, lab, color, mk), off in zip(RULES, (0.15, -0.15)):
			s = d[d['rule'] == crit]
			for _, x in s.iterrows():
				y = pos[x['task']] + off
				ax.plot([x[f'{metric}_lo'], x[f'{metric}_hi']], [y, y], color=color, lw=0.8)
				ax.plot(x[metric], y, mk, color=color, ms=3.2)
		ax.axvline(0.5, color=fc.C['grey'], lw=0.6, ls='--')
		ax.set_xlabel(xlab)
		ax.set_xlim(0.2, 1.0)
		ax.tick_params(axis='y', length=0)
		fc.panel_label(ax, letter, x=-0.05, y=1.0)
	from matplotlib.lines import Line2D
	handles = [Line2D([], [], marker=mk, ls='-', lw=0.8, color=color, ms=3.5, label=f'one-SE {lab}') for _, lab, color, mk in RULES]
	fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.62, 0.99))
	axes[0].set_ylim(-0.6, len(order) - 0.4)

	fc.save(fig, cfg, 'figS5_one_se', d)


if __name__ == '__main__':
	main()
