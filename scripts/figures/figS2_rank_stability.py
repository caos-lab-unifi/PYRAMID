#!/usr/bin/env python3
"""
Supplementary Figure S2 - Stability of the pipeline ranking across inner folds (training data only).

NESTOR ranks pipelines on the mean of the inner-fold scores. Here each inner fold is treated as an
independent small re-split of the training set: (a) Spearman correlation between the pipeline
rankings of every pair of inner folds; (b) overlap of the top 1% of pipelines of each single fold
with the top1 set (top 1% by the mean score): share of the top1 members recovered.
Low values mean that the choice of the top pipelines depends on how the training set is cut, which
is what the ensemble averages out. No test data and no new runs are used.

Source: <outdir>/candidate_pool.tsv (inner_scores_per_fold).

Usage: python figS2_rank_stability.py -c figures_config.json
"""

import os
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import figcommon as fc

TOP = 0.01
warnings.filterwarnings("ignore", category=PendingDeprecationWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


def fold_matrix(pool):

	'''pipelines x inner folds matrix of scores (rows with a different number of folds dropped).'''

	s = pool['inner_scores_per_fold'].astype(str).str.split(',')
	k = s.str.len().mode().iloc[0]
	keep = s.str.len() == k
	return np.array([[float(v) for v in x] for x in s[keep]]), keep.values


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	t = fc.tasks(cfg)

	rows, pairs = [], []
	for _, r in t.iterrows():
		pool = pd.read_csv(os.path.join(r['outdir'], 'candidate_pool.tsv'), sep='\t')
		m, keep = fold_matrix(pool)
		k = m.shape[1]
		rho = [spearmanr(m[:, i], m[:, j]).correlation for i, j in combinations(range(k), 2)]
		n_top = max(1, int(np.ceil(TOP * len(m))))
		top_mean = set(np.argsort(-m.mean(axis=1))[:n_top])
		rec = [len(top_mean & set(np.argsort(-m[:, i])[:n_top])) / n_top for i in range(k)]
		rows.append({'task': r['task'], 'short_name': r['short_name'], 'n_pipelines': len(m), 'n_inner_folds': k, 'n_top1': n_top,
					 'rho_median': np.median(rho), 'rho_q1': np.quantile(rho, 0.25), 'rho_q3': np.quantile(rho, 0.75),
					 'top1_recovered_median': np.median(rec), 'top1_recovered_q1': np.quantile(rec, 0.25),
					 'top1_recovered_q3': np.quantile(rec, 0.75)})
		pairs.append((r['short_name'], rho, rec))
	d = pd.DataFrame(rows).sort_values('rho_median').reset_index(drop=True)
	order = {s: i for i, s in enumerate(d['short_name'])}
	pairs.sort(key=lambda x: order[x[0]])

	fig, (a, b) = plt.subplots(1, 2, figsize=(fc.WIDTH['double'], 0.24 * len(d) + 1.0), sharey=True, gridspec_kw={'wspace': 0.08})
	for ax, idx, xlab in ((a, 1, 'Spearman ρ between inner-fold rankings'), (b, 2, 'Share of top1 recovered by a single fold')):
		data = [p[idx] for p in pairs]
		ax.boxplot(data, orientation='horizontal', widths=0.55, showfliers=False, patch_artist=True,
				   boxprops=dict(fc=fc.C['sky'], ec=fc.C['primary'], lw=0.6), medianprops=dict(color=fc.C['primary'], lw=1),
				   whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
		for i, v in enumerate(data):
			ax.scatter(v, np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), s=3, color=fc.C['grey'], lw=0, zorder=3)
		ax.set_xlabel(xlab)
		ax.set_xlim(-0.05 if idx == 2 else None, 1.02)
	a.set_yticks(range(1, len(d) + 1))
	a.set_yticklabels(d['short_name'])
	fc.panel_label(a, 'a', x=-0.3)
	fc.panel_label(b, 'b', x=-0.05)
	fc.save(fig, cfg, 'figS2_rank_stability', d)


if __name__ == '__main__':
	main()
