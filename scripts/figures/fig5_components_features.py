#!/usr/bin/env python3
"""
Figure 5 - Pipeline components of the best pipelines, within each task.

For every task (row) and every component value (column: transformation, class-imbalance
sampler, feature selection, classifier), the probability of superiority PS = P(inner score of a
pipeline that uses the component > inner score of one that does not), from the Mann-Whitney U
statistic on the mean inner scores (0.5 = no effect; ties count 1/2). Training data only.
Asterisk: effect consistent across the inner folds - PS computed separately on each inner fold's
scores, two-sided Wilcoxon signed-rank test of the fold-wise PS against 0.5, Benjamini-Hochberg
over all cells (q < 0.05). The fold, not the pipeline, is the unit of the test: pipelines share
patients, folds and components and are not independent, so a pipeline-level p-value would be
significant almost everywhere. The asterisks indicate exploratory consistency across correlated folds
(9 inner folds from 3 repeats on the same patients), not strong evidence. Tasks of the same cohort are
adjacent.

Columns are ordered within each module from the most depleted to the most enriched component (mean
PS across tasks), and CT and MRI tasks are separated.

The enrichment of feature classes and image types among the features selected by the top1
pipelines (previously panels b-c) is in Figure S6, panels e-f (second plate, figS6_feature_enrichment.*,
written by figS6_feature_recurrence.py), which
imports the functions below (selected_feature_table, available_features, enrichment_panels).

Cross-task patterns are exploratory: modality is confounded with tumor, endpoint, cohort size and
feature source.

Source: <outdir>/candidate_pool.tsv of each task.

Usage: python fig5_components_features.py -c figures_config.json
"""

import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from scipy.stats import fisher_exact, rankdata, wilcoxon

import figcommon as fc

INK_DARK = '#222222'
AXES = [('transformation', 'Transformation'), ('sampling', 'Sampler'), ('FS', 'Feature selection'), ('ML', 'Classifier')]
FEATURE_CLASSES = ['shape', 'firstorder', 'glcm', 'glrlm', 'glszm', 'gldm', 'ngtdm']
CLASS_COLORS = ['#0072B2', '#56B4E9', '#009E73', '#E69F00', '#D55E00', '#CC79A7', '#F0E442', '#BBBBBB']
WAVELET_BANDS = ['LLL', 'LLH', 'LHL', 'LHH', 'HLL', 'HLH', 'HHL', 'HHH']
SHORT = {'LogisticRegression': 'LR', 'SupportVectorMachine': 'SVM', 'RandomForestClassifier': 'RF',
		 'GradientBoost': 'GB', 'KNeighborsClassifier': 'kNN', 'DecisionTreeClassifier': 'DT',
		 'GaussianNB': 'NB', 'Perceptron': 'Perc', 'elasticnet': 'EN', 'quantile-': 'q-', 'Agglomerative': 'Aggl.'}


def short(v):

	for a, b in SHORT.items():
		v = v.replace(a, b)
	return v


def prob_superiority(scores, mask):

	'''P(score[mask] > score[~mask]) with ties counted 1/2 (Mann-Whitney U / (n1 n0)).'''

	n1, n0 = mask.sum(), (~mask).sum()
	if n1 == 0 or n0 == 0:
		return np.nan
	r = rankdata(scores)
	return (r[mask].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fold_matrix(pool):

	'''pipelines x inner folds scores (rows with the modal number of folds), and the row mask.'''

	s = pool['inner_scores_per_fold'].astype(str).str.split(',')
	k = s.str.len().mode().iloc[0]
	keep = (s.str.len() == k).values
	return np.array([[float(v) for v in x] for x in s[keep]]), keep


def component_stats(pool):

	'''{(axis, value): (PS on the mean inner score, fold-wise Wilcoxon p, number of folds)} for one task.'''

	pool = pool.dropna(subset=['inner_score']).reset_index(drop=True)
	F, keep = fold_matrix(pool)
	sub = pool[keep].reset_index(drop=True)
	out = {}
	for axis, _ in AXES:
		for v in pool[axis].dropna().unique():
			ps = prob_superiority(pool['inner_score'].values, (pool[axis] == v).values)
			m = (sub[axis] == v).values
			d = np.array([prob_superiority(F[:, j], m) for j in range(F.shape[1])]) - 0.5
			d = d[np.isfinite(d)]
			p = 1.0 if len(d) == 0 or np.allclose(d, 0) else wilcoxon(d, alternative='two-sided').pvalue
			out[(axis, v)] = (ps, p, len(d))
	return out


def bh(p):

	'''Benjamini-Hochberg adjusted p-values (NaN kept).'''

	p = np.asarray(p, float)
	q = np.full_like(p, np.nan)
	ok = np.isfinite(p)
	pv = p[ok]
	o = np.argsort(pv)
	r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
	r = np.minimum.accumulate(r[::-1])[::-1]
	qq = np.empty_like(pv)
	qq[o] = np.minimum(r, 1)
	q[ok] = qq
	return q


def image_setting(prefix):

	'''Image type with its filter setting: 'original', 'wavelet-LLH', 'LoG 3' (sigma, mm), 'other'.'''

	p = prefix.lower()
	if p == 'original':
		return 'original'
	m = re.match(r'wavelet[.\-_]?([lh]{3})$', p)
	if m:
		return 'wavelet-' + m.group(1).upper()
	m = re.match(r'log[.\-_]sigma[.\-_](\d+)[.\-_](\d+)', p)
	if m:
		v = float(f'{m.group(1)}.{m.group(2)}')
		return f'LoG {v:g}'
	return 'other'


def image_order(cats):

	'''original, wavelet sub-bands (fixed order), LoG by sigma, other.'''

	key = {'original': (0, 0)}
	key.update({f'wavelet-{b}': (1, i) for i, b in enumerate(WAVELET_BANDS)})
	def k(c):
		if c in key:
			return key[c]
		if c.startswith('LoG '):
			return (2, float(c.split()[1]))
		return (3, 0)
	return sorted(cats, key=k)


def parse_feature(name):

	'''(image type with filter setting, feature class) of a PyRadiomics feature name; ('other', 'other') otherwise.'''

	parts = name.split('_')
	if len(parts) < 3:
		return 'other', 'other'
	img = image_setting(parts[0])
	cls = parts[1].lower()
	cls = cls if cls in FEATURE_CLASSES else 'other'
	return img, cls


def selected_feature_table(outdir):

	'''One row per (top1 pipeline, selected feature); None if the files are missing.'''

	base = os.path.join(outdir, 'tables', 'top1', 'outer_fold_0', 'feature_selection')
	if not os.path.isdir(base):
		return None
	rows = []
	for label in pd.read_csv(os.path.join(outdir, 'ensemble_export.top1.tsv'), sep='\t')['label']:
		f = os.path.join(base, label, 'selected_features.tsv')
		if not os.path.exists(f):
			continue
		d = pd.read_csv(f, sep='\t')
		d = d[d['selected'].astype(str).str.lower() == 'true'] if 'selected' in d.columns else d
		for feat in d['feature']:
			img, cls = parse_feature(str(feat))
			rows.append({'pipeline': label, 'feature': feat, 'image_type': img, 'feature_class': cls})
	return pd.DataFrame(rows) if rows else None


def available_features(outdir):

	"""Name, image type and class of the features available to selection (train.filtered.tsv), or None."""

	f = os.path.join(outdir, 'train.filtered.tsv')
	if not os.path.exists(f):
		return None
	cols = pd.read_csv(f, sep='\t', nrows=0).columns[1:-1]          # minus ptid and label
	return pd.DataFrame([dict(zip(('feature', 'image_type', 'feature_class'), (str(c),) + parse_feature(str(c)))) for c in cols])


def fisher_distinct(sel, av, col, cat):

	'''Two-sided Fisher test on distinct features: selected vs available-not-selected, category vs rest.
	Returns (p, log odds ratio direction sign) or (nan, 0).'''

	s_feats = set(sel['feature'].astype(str))
	a = av.drop_duplicates('feature')
	is_c = (a[col] == cat).values
	is_s = a['feature'].isin(s_feats).values
	t = [[int((is_s & is_c).sum()), int((is_s & ~is_c).sum())], [int((~is_s & is_c).sum()), int((~is_s & ~is_c).sum())]]
	if t[0][0] + t[1][0] == 0 or t[0][0] + t[0][1] == 0:
		return np.nan, 0
	_, p = fisher_exact(t, alternative='two-sided')
	exp = (t[0][0] + t[0][1]) * (t[0][0] + t[1][0]) / max(sum(map(sum, t)), 1)
	return p, int(np.sign(t[0][0] - exp))


def with_gap(t):

	"""Row order with an empty separator row between CT and MRI tasks: list of task names or None."""

	rows = list(t['task'])
	if 'modality' in t.columns:
		mods = list(t['modality'])
		for i in range(1, len(mods)):
			if mods[i] != mods[i - 1]:
				return rows[:i] + [None] + rows[i:]
	return rows


def heat(ax, mat, rows, names, mods, cmap, norm, xlabels, annot=None, stars=None, fs_x=5.3, rot=90, fs_y=6, fs_star=6.5):

	# vector cells (pcolormesh, not imshow) so that the PDF stays sharp at any zoom; cell (i, j) is
	# centered on (j, i) with the first row at the top, as with imshow
	nr, nc = mat.shape
	im = ax.pcolormesh(np.arange(nc + 1) - 0.5, np.arange(nr + 1) - 0.5, np.ma.masked_invalid(mat), cmap=cmap, norm=norm,
					   shading='flat', edgecolors='face', linewidth=0.05, antialiased=False)
	ax.set_xlim(-0.5, nc - 0.5)
	ax.set_ylim(nr - 0.5, -0.5)
	ax.set_yticks(range(len(rows)))
	ax.set_yticklabels(['' if r is None else f'{names[r]}  [{mods.get(r, "")}]' for r in rows], fontsize=fs_y)
	ax.set_xticks(range(len(xlabels)))
	ax.set_xticklabels(xlabels, rotation=rot, fontsize=fs_x, ha='right' if rot not in (0, 90) else 'center',
					   rotation_mode='anchor' if rot not in (0, 90) else 'default')
	ax.tick_params(length=0)
	for sp in ax.spines.values():
		sp.set_visible(False)
	if annot is not None:
		for i in range(mat.shape[0]):
			for j in range(mat.shape[1]):
				if np.isfinite(annot[i, j]):
					ax.text(j, i, f'{annot[i, j]:.0f}', ha='center', va='center', fontsize=4.8,
							color='white' if np.isfinite(mat[i, j]) and abs(norm(mat[i, j]) - 0.5) > 0.35 else '#222222')
	if stars is not None:
		for i, j in zip(*np.where(stars)):
			ax.text(j, i + 0.08, '*', ha='center', va='center', fontsize=fs_star,
					color='white' if abs(norm(mat[i, j]) - 0.5) > 0.3 else INK_DARK)
	return im


def task_rows(t):

	'''Tasks sorted by modality, cohort and name; short names, modality and row order with a CT/MRI gap.'''

	sort_cols = [c for c in ('modality', 'cohort', 'short_name') if c in t.columns]
	t = t.sort_values(sort_cols).reset_index(drop=True)
	names = t.set_index('task')['short_name'].to_dict()
	mods = t.set_index('task')['modality'].to_dict() if 'modality' in t.columns else {}
	return t, names, mods, with_gap(t)


def load_feature_tables(t):

	'''Selected (top1) and available features of every task: (feats, avail, missing short names).'''

	feats, avail, missing = {}, {}, []
	for _, r in t.iterrows():
		ft, av = selected_feature_table(r['outdir']), available_features(r['outdir'])
		if ft is None or av is None:
			missing.append(r['short_name'])
		else:
			feats[r['task']], avail[r['task']] = ft, av
	return feats, avail, missing


def enrichment_panels(fig, axes, rows, names, mods, feats, avail, letters=('c', 'd')):

	'''Enrichment of feature classes and image types among the top1-selected features (Figure S6e-f):
	log2(share among the (pipeline, feature) pairs of the top1 / share among the features available
	after the prefilter); asterisk = two-sided Fisher on distinct features, BH per panel, shown only if
	the direction agrees with the color. Returns the source-data rows.'''

	src = []
	rows_f = [r for r in rows if r is None or r in feats]
	if rows_f and rows_f[0] is None:
		rows_f = rows_f[1:]
	img_cats = image_order({c for k in avail for c in avail[k]['image_type'].unique()})
	specs = (('feature_class', FEATURE_CLASSES + ['other'], 'Feature class', letters[0], False),
			 ('image_type', img_cats, 'Image type and filter setting (shape features excluded)', letters[1], True))
	for k_, (col, cats, title, letter, drop_shape) in enumerate(specs):
		E = np.full((len(rows_f), len(cats)), np.nan)
		O = np.full_like(E, np.nan)
		P = np.full_like(E, np.nan)
		D = np.zeros(E.shape, dtype=int)
		recs = []
		for i, k in enumerate(rows_f):
			if k is None:
				continue
			sel, av = feats[k], avail[k]
			if drop_shape:
				sel, av = sel[sel['feature_class'] != 'shape'], av[av['feature_class'] != 'shape']
			for j, c in enumerate(cats):
				o, e = (sel[col] == c).mean(), (av[col] == c).mean()
				if e > 0:
					O[i, j] = 100 * o
					E[i, j] = np.log2(max(o, 1e-3) / e)
					P[i, j], D[i, j] = fisher_distinct(sel, av, col, c)
				recs.append((i, j, {'panel': letter, 'task': k, 'axis': col, 'value': c, 'observed_share': o, 'available_share': e,
									'log2_enrichment': E[i, j], 'p_fisher_distinct': P[i, j], 'direction_distinct': D[i, j]}))
		Q = np.full_like(P, np.nan)
		okp = np.isfinite(P)
		Q[okp] = bh(P[okp])
		for i, j, rec in recs:
			rec['q_bh'] = Q[i, j]
			src.append(rec)
		agree = np.sign(np.nan_to_num(E)) == D
		stars_m = (Q < 0.05) & agree
		print(f'panel {letter}: cells {int(okp.sum())}, q < 0.05: {int((Q < 0.05).sum())}, '
			  f'starred (direction agrees with the color): {int(stars_m.sum())}')
		keep = ~np.all(np.isnan(E), axis=0)
		E, O, cats_k, stars_m = E[:, keep], O[:, keep], [c for c, kk in zip(cats, keep) if kk], stars_m[:, keep]
		axb = axes[k_]
		limb = max(1.0, min(3, np.nanmax(np.abs(E)))) if np.isfinite(E).any() else 1   # at least +-1 (2-fold)
		normb = TwoSlopeNorm(0, -limb, limb)
		labels = [c.replace('wavelet-', 'wav ') if col == 'image_type' else c for c in cats_k]
		imb = heat(axb, np.clip(E, -limb, limb), rows_f, names, mods, 'RdBu_r', normb, labels, annot=O, rot=45, stars=stars_m)
		if k_:
			axb.set_yticklabels([])
		axb.set_title(title, fontsize=7)
		cbb = fig.colorbar(imb, ax=axb, fraction=0.04, pad=0.02)
		cbb.set_label('log2 (selected / available)\n* Fisher, distinct features (q < 0.05)', fontsize=5.5)
		cbb.ax.tick_params(labelsize=5)
		fc.panel_label(axb, letter, x=-0.55 if k_ == 0 else -0.08, y=1.1)
	return src


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	t, names, mods, rows = task_rows(fc.tasks(cfg))

	effects = {}
	for _, r in t.iterrows():
		pool = pd.read_csv(os.path.join(r['outdir'], 'candidate_pool.tsv'), sep='\t')
		effects[r['task']] = component_stats(pool)

	# columns ordered within each module by mean PS across tasks (depleted -> enriched)
	nan3 = (np.nan, np.nan, 0)
	cols = []
	for axis, _ in AXES:
		vals = sorted({v for e in effects.values() for (a, v) in e if a == axis})
		vals.sort(key=lambda v: np.nanmean([effects[k].get((axis, v), nan3)[0] for k in effects]))
		cols += [(axis, v) for v in vals]
	get = lambda k, c, i: np.nan if k is None else effects[k].get(c, nan3)[i]
	mat = np.array([[get(k, c, 0) for c in cols] for k in rows])
	pm = np.array([[get(k, c, 1) for c in cols] for k in rows])
	qm = np.full(pm.shape, np.nan)
	ok = np.isfinite(pm)
	qm[ok] = bh(pm[ok])

	h_a = 0.25 * len(rows) + 1.5
	fig, ax = plt.subplots(figsize=(fc.WIDTH['double'], h_a + 0.5))
	lim = min(0.5, np.nanmax(np.abs(mat - 0.5))) if np.isfinite(mat).any() else 0.5
	norm_a = TwoSlopeNorm(0.5, 0.5 - lim, 0.5 + lim)
	im = heat(ax, mat, rows, names, mods, 'RdBu_r', norm_a, [short(v) for _, v in cols], stars=qm < 0.05,
			  fs_x=7, fs_y=7.2, fs_star=8.5)
	start = 0
	for axis, title in AXES:
		n = sum(1 for a, _ in cols if a == axis)
		ax.text(start + n / 2 - 0.5, -0.9, title, ha='center', va='bottom', fontsize=8, fontweight='bold')
		if start:
			ax.axvline(start - 0.5, color='white', lw=2)
		start += n
	cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
	cb.set_label('P(inner score with > without)\n* exploratory consistency across the 9\ncorrelated inner folds (q < 0.05)', fontsize=7)
	cb.ax.tick_params(labelsize=6.5)
	src = [{'task': k, 'axis': a, 'value': v, 'prob_superiority': mat[i, j], 'p_folds': pm[i, j], 'q_bh': qm[i, j]}
		   for i, k in enumerate(rows) if k is not None for j, (a, v) in enumerate(cols)]
	print(f'cells {int(np.isfinite(mat).sum())}, q < 0.05: {int((qm < 0.05).sum())}; PS range {np.nanmin(mat):.2f}-{np.nanmax(mat):.2f}')
	fc.save(fig, cfg, 'fig5_components_features', pd.DataFrame(src))


if __name__ == '__main__':
	main()
