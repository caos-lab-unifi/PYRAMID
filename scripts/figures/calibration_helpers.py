#!/usr/bin/env python3
"""
Helpers for the calibration figures (Figure S1) and Figure S5: loading scripts/prior_correction.py,
dumbbell plots of raw vs prior-corrected metrics, reliability curves.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figcommon as fc

CRITERION = 'top1'
XLIM_INTERCEPT = (-4, 4)
CURVE_TASKS = ['RADCURE', 'multiomics_dataset_of_paired_CT_image_and_plasma']


def load_prior_correction():

	here = os.path.dirname(os.path.abspath(__file__))
	for d in (here, os.path.dirname(here)):
		if os.path.exists(os.path.join(d, 'prior_correction.py')):
			sys.path.insert(0, d)
			import prior_correction
			return prior_correction
	sys.exit('ERROR: prior_correction.py not found next to this script or in its parent folder')


def dumbbell(ax, info, m, metric, xlim=None):

	rows = []

	for i, r in info.iterrows():
		v = m[(m['task'] == r['task']) & (m['criterion'] == CRITERION) & (m['metric'] == metric)].set_index('version')
		if not {'raw', 'corrected'} <= set(v.index):
			continue
		for version, color, off, mfc in (('raw', fc.C['grey'], 0.15, 'white'), ('corrected', fc.C['secondary'], -0.15, fc.C['secondary'])):
			pe, lo, hi = v.loc[version, ['point_estimate', 'ci_lower_95', 'ci_upper_95']]
			lo_c, hi_c = (max(lo, xlim[0]), min(hi, xlim[1])) if xlim else (lo, hi)
			pe_c = min(max(pe, xlim[0]), xlim[1]) if xlim else pe
			ax.plot([lo_c, hi_c], [i + off] * 2, color=color, lw=0.8, zorder=2)
			ax.plot(pe_c, i + off, 'o', color=color, mfc=mfc, ms=3.5, mew=0.8, zorder=3)
			if xlim and (lo < xlim[0] or hi > xlim[1]):
				for edge, cond in ((xlim[0], lo < xlim[0]), (xlim[1], hi > xlim[1])):
					if cond:
						ax.annotate('', xy=(edge, i + off), xytext=(edge - 0.35 * np.sign(edge), i + off),
									arrowprops=dict(arrowstyle='->', color=color, lw=0.7))
			rows.append({'task': r['task'], 'metric': metric, 'version': version, 'point_estimate': pe,
						 'ci_lower_95': lo, 'ci_upper_95': hi})
		if i % 2 == 0:
			ax.axhspan(i - 0.5, i + 0.5, color='#F4F4F4', zorder=0, lw=0)

	ax.set_ylim(-0.6, len(info) - 0.4)

	return rows


def reliability(ax, y, p_raw, p_cor, title, n_bins=10):

	for p, color, style, mfc, lab in ((p_raw, fc.C['grey'], '--', 'white', 'raw'), (p_cor, fc.C['secondary'], '-', fc.C['secondary'], 'corrected')):
		edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
		idx = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, len(edges) - 2)
		xs = np.array([p[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()])
		ys = np.array([y[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()])
		ax.plot(xs, ys, style, color=color, marker='o', ms=3, mfc=mfc, mew=0.8, lw=0.9, label=lab)

	ax.plot([0, 1], [0, 1], color=fc.C['light'], lw=0.8, zorder=0)
	ax.set_xlim(0, 1)
	ax.set_ylim(0, 1)
	ax.set_aspect('equal')
	ax.set_xlabel('Predicted probability')
	ax.set_ylabel('Observed proportion')
	ax.set_title(title)
