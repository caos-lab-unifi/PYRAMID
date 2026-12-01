#!/usr/bin/env python3
"""
Supplementary Figure S1 - Calibration of the top1 ensemble before and after post-hoc prior correction
(formerly main Figure 6, merged with the reliability curves of every task).

(a) Calibration intercept (calibration-in-the-large; 0 = ideal) and (b) Brier score, raw and
prior-corrected, with patient-level bootstrap 95% CI, one row per task (sorted by training prevalence).
(c) Reliability curves of every task, raw and corrected, with the number of test events and the
calibration intercept before -> after. Tasks with few test events give unstable curves.

Classification metrics are unchanged by design (threshold 0.5 on the raw probabilities).

Source: <prior_correction>/recalibration_metrics.tsv and tasks.tsv; ensemble_export.top1.tsv and
table_pred.tsv of each task (probabilities recomputed with scripts/prior_correction.py).

Usage: python figS1_calibration_all.py -c figures_config.json
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figcommon as fc
from calibration_helpers import load_prior_correction, reliability, dumbbell, XLIM_INTERCEPT

CRITERION = 'top1'


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	pc = load_prior_correction()
	t = fc.tasks(cfg)
	prev = pd.read_csv(os.path.join(cfg['prior_correction'], 'tasks.tsv'), sep='\t')[['task', 'pi_train']]
	mall = pd.read_csv(os.path.join(cfg['prior_correction'], 'recalibration_metrics.tsv'), sep='\t')
	m = mall[(mall['criterion'] == CRITERION) & (mall['metric'] == 'calibration_intercept')].set_index(['task', 'version'])['point_estimate']
	info = t.merge(prev, on='task').sort_values('pi_train').reset_index(drop=True)
	info['ylabel'] = [f'{s}  (train prev. {p:.2f})' for s, p in zip(info['short_name'], info['pi_train'])]

	ncol = 4
	nrow = int(np.ceil(len(info) / ncol))
	h_top, h_bot = 2.7, 1.95 * nrow + 0.2
	fig = plt.figure(figsize=(fc.WIDTH['double'], h_top + h_bot + 0.4))
	top, bot = fig.subfigures(2, 1, height_ratios=[h_top, h_bot + 0.4], hspace=0.02)

	# (a, b) intercept and Brier, raw vs corrected
	ax_a, ax_b = top.subplots(1, 2, sharey=True, gridspec_kw={'width_ratios': [1.15, 1], 'wspace': 0.08})
	top.subplots_adjust(left=0.27, right=0.98, bottom=0.2, top=0.93)
	src = dumbbell(ax_a, info, mall, 'calibration_intercept', XLIM_INTERCEPT)
	ax_a.axvline(0, color=fc.C['grey'], lw=0.6, ls='--')
	ax_a.set_xlim(*XLIM_INTERCEPT)
	ax_a.set_xlabel('Calibration intercept (0 = ideal)')
	ax_a.set_yticks(range(len(info)))
	ax_a.set_yticklabels(info['ylabel'], fontsize=6)
	fc.panel_label(ax_a, 'a', x=-0.75)
	src += dumbbell(ax_b, info, mall, 'brier_score')
	ax_b.set_xlabel('Brier score (lower = better)')
	ax_b.tick_params(axis='y', length=0)
	fc.panel_label(ax_b, 'b', x=-0.05)
	src = [dict(r, panel='a' if r['metric'] == 'calibration_intercept' else 'b') for r in src]

	# (c) reliability curves of every task
	axes = np.atleast_2d(bot.subplots(nrow, ncol))
	for k, r in info.iterrows():
		ax = axes[k // ncol, k % ncol]
		rows = pd.read_csv(os.path.join(r['outdir'], f'ensemble_export.{CRITERION}.tsv'), sep='\t')
		ptid, y = fc.test_labels(r['outdir'], CRITERION)
		p_raw, p_cor = pc.ensemble_probabilities(rows, pc.member_table(rows, float(r['pi_train'])), ptid)
		reliability(ax, y, p_raw, p_cor, r['short_name'], n_bins=10 if y.sum() >= 20 else 5)
		ir, ic = m.get((r['task'], 'raw'), np.nan), m.get((r['task'], 'corrected'), np.nan)
		ax.text(0.03, 0.97, f'events {int(y.sum())}/{len(y)}\nintercept {ir:+.2f} → {ic:+.2f}', transform=ax.transAxes,
				va='top', fontsize=5.3)
		ax.title.set_fontsize(6.5)
		ax.tick_params(labelsize=5.5)
		if k % ncol:
			ax.set_ylabel('')
		if k // ncol < nrow - 1 and k + ncol < len(info):
			ax.set_xlabel('')
		src.append({'panel': 'c', 'task': r['task'], 'n_test': len(y), 'n_events_test': int(y.sum()), 'intercept_raw': ir,
					'intercept_corrected': ic, 'mean_p_raw': float(np.mean(p_raw)), 'mean_p_corrected': float(np.mean(p_cor)),
					'observed_rate': float(np.mean(y))})
	for k in range(len(info), nrow * ncol):
		axes[k // ncol, k % ncol].set_visible(False)
	bot.subplots_adjust(left=0.07, right=0.98, bottom=0.1, top=0.95, wspace=0.35, hspace=0.55)
	fc.panel_label(axes[0, 0], 'c', x=-0.45, y=1.12)

	handles = [Line2D([], [], color=fc.C['grey'], marker='o', mfc='white', ls='--', ms=3.5, label='raw (as trained, resampled prevalence)'),
			   Line2D([], [], color=fc.C['secondary'], marker='o', ls='-', ms=3.5, label='prior-corrected (training prevalence)')]
	bot.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
	fc.save(fig, cfg, 'figS1_calibration_all', pd.DataFrame(src))


if __name__ == '__main__':
	main()
