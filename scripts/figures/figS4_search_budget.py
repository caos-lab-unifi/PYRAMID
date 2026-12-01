#!/usr/bin/env python3
"""
Supplementary Figure S4 - Search budget, one panel per dataset (formerly Figure 4a).

Smaller searches are simulated from the existing pool: for a budget of k pipelines drawn at random
(B repetitions per budget), three quantities are computed on each draw:

  - the inner score of the pipeline with the best inner score among the k (training CV only);
  - the held-out balanced accuracy of that same pipeline;
  - the held-out balanced accuracy of the ensemble of that search, i.e. the average of the
    probabilities of the top 1% of the k pipelines by inner score (ceil(0.01 k) members, as the
    top1 criterion of NESTOR). With few pipelines the ensemble is a single pipeline (the best one);
    with the whole pool it is the top1 ensemble of the study.

Lines: median over the draws; bands: interquartile range. Up to 100 pipelines the ensemble has a
single member and its curve coincides with that of the best pipeline (it is drawn underneath). The dotted line is the median held-out
balanced accuracy of the pipeline pool of the task. The ensemble has no inner score, so only its held-out
curve is shown.

The held-out values are DESCRIPTIVE (computed after selection, never used for it). Pipelines
with a Perceptron classifier (3 of the 15 classifier variants, about 20% of the pool) are excluded:
they produce no native probabilities and the full-pool export stores held-out probabilities only
(adding them would require refitting thousands of pipelines per task). The simulated pool is
therefore smaller, so the top 1% has fewer members, and where the top1 of the study includes
Perceptron pipelines (with probabilities calibrated within the training set) other pipelines take
their place. The star at the right end of each panel is the held-out
balanced accuracy of the actual top1 ensemble of the study (as in Figure 4), for reference.

Source: full_pool_validation_predictions.tsv (+ ptid, table_pred) of each task;
<prior_correction>/recalibration_metrics.tsv (raw) for the actual top1.

Usage: python figS4_search_budget.py -c figures_config.json [--reps 500]
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import figcommon as fc

BUDGETS = [5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000]
SEED = 1234
TOP_FRACTION = 0.01


def budget_curves(fp, P, y, reps, rng):

	'''Per budget: median and IQR over the draws of the three quantities.'''

	inner, test = fp['inner_score'].values, fp['test_ba'].values
	n = len(fp)
	rows = []

	for k in sorted(set(min(b, n) for b in BUDGETS) | {n}):
		draws = reps if k < n else 1
		gi, gt, ge = np.empty(draws), np.empty(draws), np.empty(draws)
		for b in range(draws):
			idx = rng.choice(n, size=k, replace=False) if k < n else np.arange(n)
			order = idx[np.argsort(-inner[idx], kind='stable')]
			gi[b], gt[b] = inner[order[0]], test[order[0]]
			m = max(1, int(np.ceil(TOP_FRACTION * k)))
			ge[b] = fc.balanced_accuracy(y, P[order[:m]].mean(axis=0, keepdims=True))[0]
		for name, v in (('inner_best', gi), ('test_best', gt), ('test_ensemble', ge)):
			rows.append({'k': k, 'full': k == n, 'quantity': name, 'median': np.median(v),
						 'q1': np.percentile(v, 25), 'q3': np.percentile(v, 75), 'n_members_ensemble': max(1, int(np.ceil(TOP_FRACTION * k)))})

	return pd.DataFrame(rows)


STYLE = {  # quantity: color, line style, line width, z-order, label (the ensemble is drawn below: up to
		   # 100 pipelines it has one member and coincides with the best pipeline)
	'test_ensemble': (fc.C['primary'], '-', 2.0, 2, 'Held-out BA of the ensemble (top 1% of the search)'),
	'inner_best': (fc.C['grey'], '--', 1.0, 3, 'Inner score of the best pipeline'),
	'test_best': (fc.C['red'], '-', 0.9, 4, 'Held-out BA of the best pipeline'),
}


def main():

	ap = argparse.ArgumentParser()
	ap.add_argument('-c', '--config', default='figures_config.json')
	ap.add_argument('--reps', type=int, default=500, help='random draws per budget [500]')
	args = ap.parse_args()

	cfg = fc.load_config(args.config)
	fc.setup_style()
	t = fc.add_run_counts(cfg, fc.tasks(cfg))
	rng = np.random.default_rng(SEED)
	m = pd.read_csv(os.path.join(cfg['prior_correction'], 'recalibration_metrics.tsv'), sep='\t')
	m = m[(m['version'] == 'raw') & (m['metric'] == 'balanced_accuracy') & (m['criterion'] == 'top1')]
	top1 = dict(zip(m['task'], m['point_estimate']))

	out = []
	for _, r in t.iterrows():
		fp, P, y = fc.full_pool(r['outdir'], probs=True)
		c = budget_curves(fp, P, y, args.reps, rng)
		c['task'], c['short_name'], c['median_pipeline_ba'] = r['task'], r['short_name'], float(np.median(fp['test_ba']))
		out.append(c)
	curves = pd.concat(out, ignore_index=True)

	ncol = 4
	nrow = int(np.ceil(len(t) / ncol))
	fig, axes = plt.subplots(nrow, ncol, figsize=(fc.WIDTH['double'], 1.85 * nrow + 0.5), sharex=True)
	axes = np.atleast_2d(axes)
	for i, (_, r) in enumerate(t.iterrows()):
		ax = axes[i // ncol, i % ncol]
		d = curves[curves['task'] == r['task']]
		for q, (color, ls, lw, z, lab) in STYLE.items():
			e = d[d['quantity'] == q].sort_values('k')
			ax.plot(e['k'], e['median'], ls, color=color, lw=lw, marker='o', ms=1.6, label=lab, zorder=z,
					alpha=0.75 if q == 'test_ensemble' else 1)
			ax.fill_between(e['k'], e['q1'], e['q3'], color=color, alpha=0.12, lw=0, zorder=1)
		ax.axhline(d['median_pipeline_ba'].iloc[0], color='black', lw=0.5, ls=':')
		if r['task'] in top1:
			ax.scatter([d['k'].max()], [top1[r['task']]], marker='*', s=55, color=fc.C['primary'], edgecolor='white',
					   linewidth=0.5, zorder=6, clip_on=False)
		ax.set_xscale('log')
		ax.set_title(fc.task_label(r), fontsize=6.3)
		ax.tick_params(labelsize=5.5)
		if i % ncol == 0:
			ax.set_ylabel('Balanced accuracy', fontsize=6)
		if i // ncol == nrow - 1:
			ax.set_xlabel('Search budget (pipelines)', fontsize=6)
	for j in range(len(t), nrow * ncol):
		axes[j // ncol, j % ncol].axis('off')

	handles, labels = axes[0, 0].get_legend_handles_labels()
	order = [1, 2, 0]   # inner, best held-out, ensemble
	handles, labels = [handles[i] for i in order], [labels[i] for i in order]
	handles.append(plt.Line2D([], [], color='black', lw=0.5, ls=':'))
	labels.append('Median held-out BA of the pipeline pool')
	handles.append(plt.Line2D([], [], marker='*', ms=7, color=fc.C['primary'], markeredgecolor='white', lw=0))
	labels.append('Held-out BA of the top1 ensemble of the study')
	fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.01))
	fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.8, w_pad=0.6)
	full = curves[curves['full'] & (curves['quantity'] == 'test_ensemble')][['task', 'n_members_ensemble', 'median']].rename(columns={'median': 'ensemble_ba'})
	full['top1_study_ba'] = full['task'].map(top1)
	full['difference'] = full['ensemble_ba'] - full['top1_study_ba']
	print('held-out BA at the full budget: ensemble of the pool without Perceptron vs actual top1 of the study (star):')
	print(full.round(3).to_string(index=False))
	curves['top1_study_ba'] = curves['task'].map(top1)
	fc.save(fig, cfg, 'figS4_search_budget', curves)


if __name__ == '__main__':
	main()
