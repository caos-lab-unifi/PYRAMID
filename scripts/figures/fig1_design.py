#!/usr/bin/env python3
"""
Figure 1 - Study design.

(a) Method. Top: PYRAMID (schematic) - inputs, the pipeline steps with the number of options searched
(the standalone modules DaTrax, SLIC, FS and HyPerTune implement the same steps), the NESTOR search
used in this study (classification) and NESTOR_SURV (survival), the selection and evaluation stage,
the other modules of the framework and VIEWER, the interactive explorer of the results. Bottom: zoom on NESTOR, with selection on training data only. Each dataset is split once into a training
set and a held-out test set, which stays locked (RADCURE and UCSF-PDGM use the training/test partition
of the original source; the other 9 tasks use a stratified 70/30 split, fixed seed). The design is a
fixed test set plus a repeated inner cross-validation of the training set.
The label-free Spearman prefilter is computed once on the training set, before the inner CV, and
applied unchanged to the inner folds and to the test set. Everything else that learns from data -
transformation, class-imbalance resampling, feature selection and classifier - is fitted inside each
inner-CV fold on the training part of that fold only. Inner scores rank the candidate pipelines; a
selection criterion (top1 ensemble; one-SE) picks the model(s), which are refitted on the whole
training set and frozen. Only then are the selected models evaluated on the test set (held-out evaluation
after selection; held-out values of non-selected pipelines are descriptive only): discrimination
with patient bootstrap CIs, calibration with post-hoc prior correction, and survival with NESTOR_SURV.

(b) The 12 tasks: tumor, modality/sequence, label, training and test size and training prevalence.

Source of (b): task_metadata (task.csv), <prior_correction>/tasks.tsv (training positives) and the
held-out labels of each task (test positives).

Usage: python fig1_design.py -c figures_config.json
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Wedge, Arc, Polygon

import figcommon as fc

W, H_P, H_A, H_B, GAP = fc.WIDTH['double'], 3.05, 3.85, 2.25, 0.15
H = H_P + GAP + H_A + GAP + H_B          # ~9.45 in: within an Elsevier full page (240 mm)
BLUE, BLUE_L, BLUE_LL = '#0072B2', '#9CC8E6', '#E6F1F9'
ORANGE, ORANGE_L, ORANGE_LL = '#D55E00', '#F2B48A', '#FDF0E6'
INK = '#333333'
CLASS_COLOR = {'Histological': '#009E73', 'Molecular': '#CC79A7', 'Clinical Outcome (binary)': '#E69F00'}


# ------------------------------------------------------------------ drawing helpers (inches)

# Layout coordinates are written for a 1.38-7.33 in wide flow and stretched to the full panel width
# (positions and box widths only; circles, padlocks and fonts keep their size).
X0, K = 0.08, (W - 0.08 - 0.08) / 5.95


def X(x):

	return X0 + (x - 1.38) * K


def rbox(ax, x, y, w, h, fc_, ec='none', lw=0.8, r=0.06, ls='-', z=2):

	ax.add_patch(FancyBboxPatch((X(x), y), w * K, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc_, ec=ec, lw=lw, ls=ls, zorder=z))


def label(ax, x, y, s, fs=6, color=INK, bold=False, ha='center', va='center', italic=False, z=5):

	ax.text(X(x), y, s, fontsize=fs, color=color, ha=ha, va=va, fontweight='bold' if bold else 'normal',
			style='italic' if italic else 'normal', linespacing=1.2, zorder=z)


def arrow(ax, a, b, color=INK, lw=1.0, ls='-', rad=0.0, ms=8, z=4):

	a, b = (X(a[0]), a[1]), (X(b[0]), b[1])
	ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=color, ls=ls,
								 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0, zorder=z))


def padlock(ax, x, y, s=0.16, color=ORANGE, open_=False):

	'''Padlock centered at (x, y), body width s.'''

	x = X(x)

	ax.add_patch(FancyBboxPatch((x - s / 2, y - s * 0.45), s, s * 0.75, boxstyle=f'round,pad=0,rounding_size={s * 0.12}',
								fc=color, ec='none', zorder=6))
	cx = x + (s * 0.35 if open_ else 0)
	ax.add_patch(Arc((cx, y + s * 0.30), s * 0.62, s * 0.75, theta1=0, theta2=180, lw=1.6, color=color, zorder=6))
	ax.plot([cx - s * 0.31, cx - s * 0.31], [y + s * 0.30, y + s * (0.30 if open_ else 0.25)], color=color, lw=1.6, zorder=6)
	ax.plot([cx + s * 0.31, cx + s * 0.31], [y + s * 0.30, y + s * 0.20], color=color, lw=1.6, zorder=6)
	ax.add_patch(Circle((x, y - s * 0.08), s * 0.09, fc='white', ec='none', zorder=7))


def snowflake(ax, x, y, r=0.1, color=BLUE):

	x = X(x)

	for k in range(3):
		a = np.pi / 3 * k
		ax.plot([x - r * np.cos(a), x + r * np.cos(a)], [y - r * np.sin(a), y + r * np.sin(a)], color=color, lw=1.2, zorder=6,
				solid_capstyle='round')


def inset(fig, x, y, w, h):

	'''Axes at (x, y, w, h) inches of panel a.'''

	return fig.add_axes([X(x) / W, (H_B + GAP + y) / H, w * K / W, h / H])


# ------------------------------------------------------------------ panel a: PYRAMID

GREEN, GREEN_LL = '#009E73', '#E5F5EF'
GREY, GREY_L, GREY_LL = '#7F7F7F', '#D9D9D9', '#F4F4F4'
PURPLE = '#8E44AD'
STEPS = [('DaTrax', 'transformation (9)', ['none', 'z-score', 'min-max', 'z-score + min-max', 'robust', 'Yeo-Johnson', 'Box-Cox', 'quantile (2 variants)']),
		 ('SLIC', 'class imbalance (8)', ['none', 'SMOTE', 'ADASYN', 'SMOTETomek', 'SMOTEEN', 'AllKNN', 'CNN', 'RENN']),
		 ('FS', 'feature selection (12)', ['ANOVA, mutual info.', 'Lasso, elastic net', 'RFECV: LR (4 variants)', 'RFECV: Perceptron, SVM', 'feature clustering', 'consensus']),
		 ('Classifier', 'model family (15)', ['logistic regression (3)', 'perceptron (3)', 'SVM (4 kernels)', 'random forest', 'gradient boosting', 'decision tree', 'KNN, naive Bayes']),
		 ('HyPerTune', 'hyperparameters', ['grid / random search', 'inside the inner CV', 'per pipeline'])]


def panel_pyramid(fig):

	ax = fig.add_axes([0, (H_B + GAP + H_A + GAP) / H, 1, H_P / H])
	ax.set_xlim(0, W)
	ax.set_ylim(0, H_P)
	ax.axis('off')
	ax.patch.set_alpha(0)

	def box(x, y, w, h, fc_, ec='none', lw=0.8, r=0.05, z=2):
		ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc_, ec=ec, lw=lw, zorder=z))

	def txt(x, y, s, fs=5.2, c=INK, b=False, ha='left', it=False):
		ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va='center', fontweight='bold' if b else 'normal',
				style='italic' if it else 'normal', zorder=6, linespacing=1.15)

	def arr(a, b, c=INK, lw=0.9, ms=7):
		ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, zorder=4))

	txt(0.30, 2.93, 'PYRAMID', fs=9, b=True)
	txt(1.15, 2.93, 'PYthon Radiomics And Machine learnIng Data analysis  —  open-source, selection on training data only', fs=6.3)

	# inputs
	ix, iy, iw, ih = 0.08, 0.92, 1.10, 1.83
	box(ix, iy, iw, ih, BLUE_LL, ec=BLUE, lw=1.0, r=0.06, z=1)
	txt(ix + 0.08, iy + ih - 0.14, 'Inputs (per dataset)', fs=6.2, b=True)
	items = [('Radiomic features', 'PyRadiomics (RadiomicsHub,\nin-house or published)'),
			 ('Labels', 'histological, molecular,\nclinical outcome, survival'),
			 ('Train/test split', 'single split, source- or\nstratified 70/30; test locked')]
	yy = iy + ih - 0.32
	for h_, s_ in items:
		box(ix + 0.06, yy - 0.40, iw - 0.12, 0.44, 'white', ec=BLUE, lw=0.6, r=0.04)
		txt(ix + 0.11, yy - 0.06, h_, fs=5.4, b=True)
		txt(ix + 0.11, yy - 0.25, s_, fs=4.5)
		yy -= 0.5

	# other modules
	box(0.08, 0.05, 1.10, 0.80, 'white', ec=GREY, lw=0.6, r=0.05, z=1)
	txt(0.15, 0.73, 'Also in PYRAMID', fs=5.6, b=True, c=GREY)
	txt(0.15, 0.48, 'PILOT, PILOT_SURV: one pre-\nspecified pipeline, same design', fs=4.4)
	txt(0.15, 0.20, 'DaTrax, SLIC, FS, HyPerTune,\nPREDICT, ENSEMBLE standalone', fs=4.4)

	# pipeline steps
	sx0, sw, sg, sy, sh = 1.35, 0.87, 0.09, 1.30, 1.45
	for k, (m, sub, opts) in enumerate(STEPS):
		x = sx0 + k * (sw + sg)
		box(x, sy, sw, sh, 'white', ec=INK, lw=0.8, r=0.05, z=1)
		txt(x + 0.07, sy + sh - 0.12, m, fs=6.4, b=True)
		txt(x + 0.07, sy + sh - 0.25, sub, fs=4.7, c=GREY)
		for i, o in enumerate(opts):
			yc = sy + sh - 0.40 - i * 0.13
			box(x + 0.06, yc - 0.055, sw - 0.12, 0.11, 'white', ec=GREY, lw=0.5, r=0.03, z=3)
			txt(x + 0.10, yc, o, fs=4.4)
		if k < len(STEPS) - 1:
			arr((x + sw + 0.01, sy + sh / 2), (x + sw + sg - 0.01, sy + sh / 2), c=GREY, lw=0.8, ms=6)
	txt(sx0 + 2 * (sw + sg) + 0.07, sy + 0.14, 'after a label-free\nSpearman prefilter', fs=4.4, c=GREY, it=True)
	arr((ix + iw + 0.02, sy + sh / 2), (sx0 - 0.02, sy + sh / 2), lw=1.1, ms=8)

	# NESTOR and NESTOR_SURV side by side (NESTOR is zoomed in below)
	nx, ny, nw, nh = 1.35, 0.05, 2.20, 1.13
	box(nx, ny, nw, nh, BLUE_LL, ec=BLUE, lw=1.4, r=0.05)
	txt(nx + 0.08, ny + nh - 0.15, 'NESTOR', fs=7.5, b=True, c=BLUE)
	txt(nx + 0.08, ny + nh - 0.36, 'pipeline search on training data\n\u2014 this study (zoom below)', fs=5.2, c=BLUE, it=True)
	txt(nx + 0.08, ny + 0.30, '12,960 pipelines per dataset\n(9 \u00d7 8 \u00d7 12 \u00d7 15, tuned hyperparameters);\ndownstream steps refitted in each inner fold;\nSpearman prefilter fixed on training data', fs=4.8)
	# the steps combine into the search: a bracket under the step boxes, one arrow into NESTOR
	xs_c = [sx0 + k * (sw + sg) + sw / 2 for k in range(len(STEPS))]
	yb = sy - 0.06
	ax.plot([xs_c[0], xs_c[-1]], [yb, yb], color=PURPLE, lw=0.7, zorder=4)
	for xc in xs_c:
		ax.plot([xc, xc], [sy, yb], color=PURPLE, lw=0.7, zorder=4)
	arr((nx + nw / 2, yb), (nx + nw / 2, ny + nh + 0.02), c=PURPLE, lw=0.9, ms=6)

	gx, gy, gw, gh = 3.65, 0.05, 1.65, 1.13
	box(gx, gy, gw, gh, GREEN_LL, ec=GREEN, lw=1.2, r=0.05)
	txt(gx + 0.08, gy + gh - 0.15, 'NESTOR_SURV', fs=6.8, b=True, c=GREEN)
	txt(gx + 0.08, gy + gh - 0.36, 'survival branch,\nsame design', fs=5.2, c=GREEN, it=True)
	txt(gx + 0.08, gy + 0.30, '225 pipelines: 9 transf. \u00d7\n5 selectors \u00d7 5 survival models;\ninner C-index; archetype risk groups', fs=4.6)

	# selection and evaluation
	ex, ey, ew_, eh = 5.45, 0.05, W - 5.45 - 0.08, 1.13
	box(ex, ey, ew_, eh, GREY_LL, ec=INK, lw=0.8, r=0.05, z=1)
	txt(ex + 0.08, ey + eh - 0.12, 'Selection and evaluation', fs=6.0, b=True)
	rows = [('Rank by inner score (BA; C-index for survival)', False),
			('ENSEMBLE: top1 (primary), top5, top10; one-SE', True),
			('Refit on the whole training set, freeze', False),
			('PREDICT: held-out evaluation after selection', True),
			('Components and features (training only)', False)]
	for i, (s_, hl) in enumerate(rows):
		yc = ey + eh - 0.32 - i * 0.165
		box(ex + 0.06, yc - 0.068, ew_ - 0.12, 0.136, ORANGE_LL if hl else 'white', ec=ORANGE if hl else GREY, lw=0.6, r=0.03, z=2)
		txt(ex + 0.10, yc, s_, fs=4.4, b=hl)
	arr((gx + gw + 0.02, gy + gh / 2), (ex - 0.02, gy + gh / 2), lw=1.1, ms=8)

	# VIEWER: interactive explorer of the results, fed by the selection and evaluation stage
	vx = sx0 + len(STEPS) * (sw + sg) + 0.08
	vw = W - 0.08 - vx
	box(vx, sy, vw, sh, GREY_LL, ec=INK, lw=0.8, r=0.05, z=1)
	txt(vx + 0.07, sy + sh - 0.12, 'VIEWER', fs=6.4, b=True)
	txt(vx + 0.07, sy + sh - 0.25, 'results explorer', fs=4.7, c=GREY)
	for i, o in enumerate(['interactive, in the browser', 'every pipeline + selected', 'filters by component',
						   'curves, metrics, calibration', 'confusion matrices, features']):
		yc = sy + sh - 0.40 - i * 0.13
		box(vx + 0.06, yc - 0.055, vw - 0.12, 0.11, 'white', ec=GREY, lw=0.5, r=0.03, z=3)
		txt(vx + 0.10, yc, o, fs=4.4)
	txt(vx + 0.07, sy + 0.14, 'aggregate results only,\nno patient data; shareable', fs=4.4, c=GREY, it=True)
	arr((vx + vw / 2, ey + eh + 0.02), (vx + vw / 2, sy - 0.02), lw=1.0, ms=7)

	ax.text(0.0, 0.985, 'a', transform=ax.transAxes, fontsize=9, fontweight='bold', va='top', ha='left')

	# zoom: from the bottom edge of the NESTOR box to the top of the NESTOR detail below
	y_top = (H_B + GAP + H_A + GAP + ny) / H
	y_bot = (H_B + GAP + 3.45) / H
	pts = [(nx / W, y_top), ((nx + nw) / W, y_top), (X(7.33) / W, y_bot), (X(1.38) / W, y_bot)]
	fig.add_artist(Polygon(pts, closed=True, transform=fig.transFigure, fc=BLUE_LL, ec='none', alpha=0.55, zorder=-1))
	for (xa, ya), (xb, yb) in ((pts[0], pts[3]), (pts[1], pts[2])):
		fig.add_artist(plt.Line2D([xa, xb], [ya, yb], transform=fig.transFigure, color=BLUE, lw=0.6, ls=(0, (3, 2)), zorder=-1))


# ------------------------------------------------------------------ panel b: NESTOR

def panel_a(fig):

	ax = fig.add_axes([0, (H_B + GAP) / H, 1, H_A / H])
	ax.set_xlim(0, W)
	ax.set_ylim(0, H_A)
	ax.axis('off')
	ax.patch.set_alpha(0)
	rng = np.random.default_rng(7)

	# lanes
	ax.text(0.85, 3.68, 'NESTOR', fontsize=9, fontweight='bold', color=BLUE, va='center', ha='left')
	ax.text(1.62, 3.68, 'pipeline search on training data', fontsize=6.5, color=INK, va='center', ha='left')
	rbox(ax, 1.38, 1.62, 5.95, 1.83, BLUE_LL, r=0.12, z=0)
	rbox(ax, 1.38, 0.86, 5.95, 0.62, ORANGE_LL, r=0.12, z=0)
	label(ax, 1.48, 3.33, 'TRAINING SET ONLY', fs=6, color=BLUE, bold=True, ha='left')
	label(ax, 1.48, 1.36, 'HELD-OUT TEST SET', fs=6, color=ORANGE, bold=True, ha='left')

	# locked test set
	rbox(ax, 1.62, 0.95, 0.88, 0.36, ORANGE_L, r=0.06)
	label(ax, 2.06, 1.13, 'Test set', fs=6.5, bold=True)
	padlock(ax, 2.68, 1.12, s=0.17)
	arrow(ax, (2.85, 1.13), (6.15, 1.13), color=ORANGE, lw=1.0, ls=(0, (4, 3)))
	label(ax, 4.45, 1.25, 'locked until the model is frozen', fs=5.5, color=ORANGE, italic=True, va='bottom')
	label(ax, 4.45, 1.01, 'non-selected pipelines: descriptive only', fs=5.0, color=ORANGE, italic=True, va='top')

	# label-free prefilter
	rbox(ax, 1.62, 2.30, 0.80, 0.52, 'white', ec=BLUE, lw=0.8)
	label(ax, 2.02, 2.56, 'Spearman\nprefilter (fixed\non training data)', fs=5.6)
	arrow(ax, (2.42, 2.56), (2.62, 2.56), color=BLUE)

	# pipeline chips + inner CV
	chips = ['Transform', 'Resample', 'Select', 'Classify']
	cw, x0 = 0.40, 2.66
	for i, c in enumerate(chips):
		rbox(ax, x0 + i * (cw + 0.04), 3.02, cw, 0.22, BLUE, r=0.05)
		label(ax, x0 + i * (cw + 0.04) + cw / 2, 3.13, c, fs=5.4, color='white', bold=True)
		if i:
			arrow(ax, (x0 + i * (cw + 0.04) - 0.04, 3.13), (x0 + i * (cw + 0.04), 3.13), color=BLUE, lw=0.7, ms=4)
	label(ax, 3.47, 2.90, 'downstream steps refitted in every fold', fs=5.3, color=BLUE, italic=True)
	k, sw, sh = 5, 0.31, 0.13
	for row in range(k):
		for col in range(k):
			ax.add_patch(Rectangle((X(2.70 + col * (sw + 0.02)), 2.62 - row * (sh + 0.05)), sw * K, sh,
								   fc=BLUE if col == row else BLUE_L, ec='white', lw=0.4, zorder=3))
	label(ax, 2.70, 1.74, 'inner k-fold CV:', fs=5.3, ha='left')
	ax.add_patch(Rectangle((X(3.42), 1.695), 0.09, 0.09, fc=BLUE_L, zorder=4))
	label(ax, 3.54, 1.74, 'fit', fs=5.3, ha='left')
	ax.add_patch(Rectangle((X(3.76), 1.695), 0.09, 0.09, fc=BLUE, zorder=4))
	label(ax, 3.88, 1.74, 'score', fs=5.3, ha='left')
	arrow(ax, (4.32, 2.30), (4.52, 2.30), color=BLUE)

	# candidate pool: dot grid colored by inner score, top 1% ringed
	nr, nc = 9, 12
	score = rng.beta(4, 4, size=nr * nc)
	top = np.argsort(score)[-3:]
	cmap = plt.get_cmap('Blues')
	for i in range(nr * nc):
		r_, c_ = divmod(i, nc)
		cx, cy = X(4.60 + c_ * 0.085), 2.72 - r_ * 0.11
		ax.add_patch(Circle((cx, cy), 0.032, fc=cmap(0.2 + 0.75 * score[i]), ec=ORANGE if i in top else 'none', lw=1.1, zorder=4))
	label(ax, 5.07, 3.13, 'Candidate pipelines', fs=6, bold=True)
	label(ax, 5.07, 2.95, 'ranked by inner score', fs=5.3)
	label(ax, 5.07, 1.74, 'all combinations of the 4 steps', fs=5.3)

	# selection
	arrow(ax, (5.62, 2.30), (5.82, 2.30), color=BLUE)
	rbox(ax, 5.86, 2.40, 1.36, 0.46, BLUE, r=0.06)
	label(ax, 6.54, 2.69, 'top1 ensemble', fs=6.2, color='white', bold=True)
	label(ax, 6.54, 2.51, 'mean probability', fs=5.3, color='white')
	rbox(ax, 5.86, 1.86, 1.36, 0.40, 'white', ec=BLUE, lw=0.8, r=0.06)
	label(ax, 6.54, 2.10, 'one-SE model', fs=6, bold=True, color=BLUE)
	label(ax, 6.54, 1.95, 'rule v1 (v2 sensitivity)', fs=5.2, color=BLUE)
	label(ax, 6.54, 3.13, 'Selection & refit', fs=6, bold=True)
	label(ax, 6.54, 2.96, 'whole training set → frozen', fs=5.3)
	snowflake(ax, 7.24, 2.965, r=0.06)

	# single use of the test set
	rbox(ax, 6.18, 0.95, 1.04, 0.36, ORANGE, r=0.06)
	label(ax, 6.60, 1.195, 'Predict after\nselection', fs=5.6, color='white', bold=True)
	label(ax, 6.60, 1.015, 'selected models', fs=4.8, color='white')
	padlock(ax, 7.07, 1.13, s=0.14, color='white', open_=True)
	arrow(ax, (6.70, 1.86), (6.70, 1.31), color=INK)

	# outputs with glyphs
	outs = [(1.75, 'Discrimination', 'ROC-AUC, BA\npatient bootstrap CI'),
			(3.62, 'Calibration', 'post-hoc prior correction\n(training prevalence)'),
			(5.49, 'Survival', 'NESTOR_SURV: c-index,\ntd-AUC, risk groups')]
	ax.plot([X(2.65), X(6.70)], [0.80, 0.80], color=INK, lw=0.8, zorder=3)
	ax.plot([X(6.70), X(6.70)], [0.95, 0.80], color=INK, lw=0.8, zorder=3)
	for x, title, sub in outs:
		arrow(ax, (x + 0.90 - 0.01, 0.80), (x + 0.90 - 0.01, 0.68), color=INK, lw=0.8, ms=6)
		rbox(ax, x, 0.03, 1.80, 0.65, 'white', ec=ORANGE_L, lw=0.8, r=0.06)
		label(ax, x + 1.17, 0.50, title, fs=6.2, bold=True)
		label(ax, x + 1.17, 0.24, sub, fs=5.1)
		g = inset(fig, x + 0.10, 0.09, 0.50, 0.52)
		g.set_xticks([])
		g.set_yticks([])
		for sp in ('top', 'right'):
			g.spines[sp].set_visible(False)
		for sp in ('left', 'bottom'):
			g.spines[sp].set_linewidth(0.5)
		if title == 'Discrimination':
			for j, (pe, lo, hi) in enumerate(((0.76, 0.70, 0.81), (0.70, 0.60, 0.80), (0.64, 0.50, 0.78))):
				g.plot([lo, hi], [j, j], color=BLUE, lw=1)
				g.plot(pe, j, 'o', color=BLUE, ms=2.5)
			g.axvline(0.5, color='grey', lw=0.5, ls='--')
			g.set_xlim(0.45, 0.85)
			g.set_ylim(-0.6, 2.6)
		elif title == 'Calibration':
			xx = np.linspace(0, 1, 30)
			g.plot([0, 1], [0, 1], color='grey', lw=0.5, ls='--')
			g.plot(xx, xx ** 1.9, color=fc.C['grey'], lw=1)
			g.plot(xx, xx ** 1.1, color=ORANGE, lw=1.2)
		else:
			tt = np.linspace(0, 5, 60)
			g.step(tt, np.exp(-0.06 * tt), color=BLUE, lw=1)
			g.step(tt, np.exp(-0.22 * tt), color=ORANGE, lw=1)
			g.set_ylim(0.2, 1.02)



# ------------------------------------------------------------------ panel b

def panel_b(fig, cfg):

	t = fc.tasks(cfg)
	pc = pd.read_csv(os.path.join(cfg['prior_correction'], 'tasks.tsv'), sep='\t').set_index('task')
	rows = []
	for _, r in t.iterrows():
		try:
			_, y = fc.test_labels(r['outdir'])
			n_test, pos_test = len(y), int(y.sum())
		except (OSError, ValueError):
			n_test, pos_test = r.get('n_test_meta', np.nan), np.nan
		# patients actually used by NESTOR (after dropping missing labels), not the size declared in task.csv
		n_train = int(pc.loc[r['task'], ['n_train_neg', 'n_train_pos']].sum()) if r['task'] in pc.index else int(r['n_train'])
		rows.append({'task': r['task'], 'short_name': r['short_name'], 'tumor': r.get('tumor', ''),
					 'modality': r.get('modality', ''), 'sequence': r.get('sequence', ''), 'label_class': r.get('label_class', ''),
					 'endpoint': r.get('endpoint', ''), 'source': r.get('source', ''), 'n_train': n_train, 'n_test': n_test,
					 'pos_train': int(pc.loc[r['task'], 'n_train_pos']) if r['task'] in pc.index else np.nan, 'pos_test': pos_test})
	d = pd.DataFrame(rows)
	d['n_total'] = d['n_train'] + d['n_test']
	d = d.sort_values('n_total', ascending=False).reset_index(drop=True)
	n = len(d)

	top = H_B / H
	ax = fig.add_axes([0.0, 0.0, 0.69, top * 0.88])
	axb = fig.add_axes([0.715, 0.0, 0.27, top * 0.88], sharey=ax)
	ax.set_xlim(0, 1)
	ax.set_ylim(n - 0.5, -0.9)
	ax.axis('off')

	cols = [(0.03, 'Dataset'), (0.185, 'Tumor'), (0.455, 'Imaging'), (0.555, 'Source'), (0.68, 'Label')]
	for x, h in cols:
		ax.text(x, -0.85, h, fontsize=6, fontweight='bold', va='center', ha='left')
	ax.text(1.0, -0.85, 'Train. prev.', fontsize=6, fontweight='bold', va='center', ha='right')
	for i, r in d.iterrows():
		if i % 2 == 0:
			ax.add_patch(Rectangle((0.02, i - 0.5), 0.99, 1, fc='#F4F4F4', ec='none', zorder=0, clip_on=False))
			axb.add_patch(Rectangle((0, i - 0.5), 1, 1, transform=axb.get_yaxis_transform(), fc='#F4F4F4', ec='none', zorder=0))
		ax.text(0.03, i, r['short_name'], fontsize=5.8, va='center', fontweight='bold')
		ax.text(0.185, i, r['tumor'], fontsize=5.7, va='center')
		ax.text(0.555, i, r['source'] if isinstance(r['source'], str) else '', fontsize=5.7, va='center')
		img = r['modality'] if r['modality'] == 'CT' or r['sequence'] in ('', r['modality']) or pd.isna(r['sequence']) else f"{r['modality']} {r['sequence']}"
		mc = fc.MODALITY_COLOR.get(r['modality'], '#BBBBBB')
		ax.text(0.495, i, f' {img} ', fontsize=5.4, va='center', ha='center', color='white', fontweight='bold',
				bbox=dict(boxstyle='round,pad=0.25,rounding_size=0.5', fc=mc, ec='none'))
		ax.plot(0.688, i, 'o', ms=3.6, color=CLASS_COLOR.get(r['label_class'], '#999999'))
		ax.text(0.70, i, r['endpoint'], fontsize=5.6, va='center')
		ax.text(1.0, i, f"{r['pos_train'] / r['n_train']:.0%}" if pd.notna(r['pos_train']) else '', fontsize=5.7, va='center', ha='right')

	h = 0.34
	axb.barh(np.arange(n) - h / 2, d['n_train'], height=h, color=BLUE, label='training')
	axb.barh(np.arange(n) + h / 2, d['n_test'], height=h, color=ORANGE, label='held-out test')
	for i, r in d.iterrows():
		axb.text(r['n_train'] * 1.08, i - h / 2, f"{r['n_train']}", fontsize=5.2, va='center', color=BLUE)
		axb.text(r['n_test'] * 1.08, i + h / 2, f"{r['n_test']}", fontsize=5.2, va='center', color=ORANGE)
	axb.set_xscale('log')
	axb.set_xlim(15, 6000)
	axb.set_xlabel('Patients (log scale)')
	axb.tick_params(axis='y', left=False, labelleft=False)
	axb.spines['left'].set_visible(False)
	axb.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.0, 1.13), ncol=2, fontsize=5.8, handlelength=1)

	handles = [plt.Line2D([], [], marker='o', ls='', ms=3.6, color=c, label=l.replace(' (binary)', '')) for l, c in CLASS_COLOR.items()]
	ax.legend(handles=handles, frameon=False, loc='upper left', bbox_to_anchor=(0.6, 0.0), ncol=3, fontsize=5.6,
			  handletextpad=0.2, columnspacing=0.8)
	ax.text(0.0, -0.95, 'b', fontsize=9, fontweight='bold', va='bottom', transform=ax.transData)

	return d


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	fig = plt.figure(figsize=(W, H))
	panel_pyramid(fig)
	panel_a(fig)
	d = panel_b(fig, cfg)
	fc.save(fig, cfg, 'fig1_design', d)


if __name__ == '__main__':
	main()
