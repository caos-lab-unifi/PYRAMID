#!/usr/bin/env python3
"""
Supplementary Figure S6 + Table S5 - Radiomic features of the selected models: recurrence, size,
stability and enrichment.

Two plates: figS6_feature_recurrence.pdf/.png (panels a-d) and figS6_feature_enrichment.pdf/.png
(panels e-f); the panel letters are those of the single figure.

For each task, every feature selected by at least one top1 pipeline gets a recurrence = share of the
top1 members that selected it. (a) Distribution of the recurrence of the selected features per task;
diamond = recurrence expected by chance (mean number of features per member / features available:
the recurrence of any feature if every member picked its features at random); members that use many
features overlap a lot by chance alone;
(b) features available after the label-free Spearman prefilter (outline), distinct features selected
by at least one top1 pipeline (light) and by at least half of them (dark); label = features selected by
at least half of the members / features available (share). In most tasks the top1 pipelines, taken
together, use every available feature, so the share is relative to the whole feature space. A few features chosen by most members = a stable radiomic signature; many features each
chosen by few members = the ensemble averages over different signatures.

(c) Number of features used by each member of the top1, top5 and top10 ensembles, as a share of the
features available after the prefilter (boxes: median and interquartile range, whiskers 5th-95th
percentile), and by the one-SE model (single pipeline, diamond). (d) Stability of feature selection
across the members of each ensemble: index of Nogueira, Sechidis and Brown (JMLR 2018), with 95%
confidence interval from its asymptotic variance. The index is corrected for chance and allows
subsets of different sizes: 1 = all members select the same features, 0 = agreement expected for
random subsets of the same sizes. The one-SE model is a single pipeline and has no stability.

(e, f) Enrichment of feature classes (c) and image types (d) among the features selected by the top1
pipelines (formerly Figure 5b-c): log2 of (share among all (pipeline, selected feature) pairs of the
top1) / (share among the features available to selection, after the label-free Spearman prefilter),
which accounts for the number of features of each kind (e: feature class, f: image type). Image
types are split by filter setting:
original, each of the 8 wavelet sub-bands (3D), each LoG sigma, other filters; only the settings
present in the data are shown. Shape features exist only for the original image and are excluded
from (f). Numbers in the cells: observed share (%). Asterisk: two-sided Fisher's exact test
(hypergeometric) on the DISTINCT features selected by the top1 pipelines (each feature counted once)
versus the features available to selection, Benjamini-Hochberg over the cells of the panel, q < 0.05,
shown only when the direction agrees with the color. The distinct feature, not the (pipeline,
feature) pair, is the unit: the same features recur in many pipelines, and counting pairs would make
almost every cell significant. The test is approximate: it assumes the features are exchangeable
draws, whereas radiomic features are correlated (reduced, not removed, by the prefilter).

Table S5 (tableS5_top_features.tsv/.xlsx): the 10 most recurrent features of each task with their
image type and feature class.

Source: ensemble_export.<criterion>.tsv, tables/<criterion>/outer_fold_0/feature_selection/<pipeline>/
selected_features.tsv (criterion = top1, top5, top10, one-se) and train.filtered.tsv (features available after the prefilter) of each task.

Writes figS6_feature_recurrence.* (a-d), figS6_feature_enrichment.* (e-f), each with its source_data.tsv.

Usage: python figS6_feature_recurrence.py -c figures_config.json
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import figcommon as fc
from fig5_components_features import selected_feature_table, available_features, task_rows, load_feature_tables, enrichment_panels

TOP_N = 10
ENSEMBLES = [('top1', fc.C['primary']), ('top5', fc.C['sky']), ('top10', fc.C['light'])]


def member_feature_sets(outdir, criterion):

	'''Selected features of each member of a selected model (outer fold 0): list of sets.'''

	f = os.path.join(outdir, f'ensemble_export.{criterion}.tsv')
	if not os.path.exists(f):
		return []
	ex = pd.read_csv(f, sep='\t')
	if 'outer_fold' in ex.columns:
		ex = ex[ex['outer_fold'] == 0]
	base = os.path.join(outdir, 'tables', criterion, 'outer_fold_0', 'feature_selection')
	sets = []
	for label in ex['label']:
		p = os.path.join(base, label, 'selected_features.tsv')
		if os.path.exists(p):
			d = pd.read_csv(p, sep='\t')
			if 'selected' in d.columns:
				d = d[d['selected'].astype(str).str.lower() == 'true']
			sets.append(set(d['feature'].astype(str)))
	return sets


def nogueira_stability(sets, universe):

	'''Stability index of Nogueira, Sechidis and Brown (JMLR 2018) and its 95% CI from the asymptotic
	variance given in the same paper. (nan, nan, nan) with fewer than 2 members.'''

	M, d = len(sets), len(universe)
	if M < 2 or d == 0:
		return np.nan, np.nan, np.nan
	idx = {f: i for i, f in enumerate(universe)}
	Z = np.zeros((M, d))
	for i, s in enumerate(sets):
		Z[i, [idx[f] for f in s if f in idx]] = 1
	p = Z.mean(axis=0)
	kbar = p.sum()
	k = Z.sum(axis=1)
	den = (kbar / d) * (1 - kbar / d)
	if den == 0:
		return np.nan, np.nan, np.nan
	stab = 1 - M / (M - 1) * np.mean(p * (1 - p)) / den
	phi = ((Z @ p) / d - k * kbar / d ** 2 + stab / 2 * (2 * k * kbar / d ** 2 - k / d - kbar / d + 1)) / den
	se = np.sqrt(4 / (M - 1) ** 2 * np.sum((phi - phi.mean()) ** 2))
	return stab, stab - 1.96 * se, stab + 1.96 * se


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	t = fc.tasks(cfg)

	rec, top, summ, sizes = {}, [], [], []
	for _, r in t.iterrows():
		ft = selected_feature_table(r['outdir'])
		if ft is None:
			print(f'note: no selected features for {r["short_name"]} - skipped')
			continue
		n_members = ft['pipeline'].nunique()
		g = ft.groupby('feature').agg(n=('pipeline', 'nunique'), image_type=('image_type', 'first'), feature_class=('feature_class', 'first'))
		g['recurrence'] = g['n'] / n_members
		g = g.sort_values(['recurrence', 'feature'], ascending=[False, True])
		rec[r['task']] = g['recurrence'].values
		av = available_features(r['outdir'])
		n_av = len(av) if av is not None else len(g)
		for crit in [c for c, _ in ENSEMBLES] + ['one-se']:
			sets = member_feature_sets(r['outdir'], crit)
			if not sets:
				continue
			universe = sorted((set(av['feature']) if av is not None else set()).union(*sets))
			pct = 100 * np.array([len(x) for x in sets]) / len(universe)
			st, lo, hi = nogueira_stability(sets, universe)
			sizes.append({'task': r['task'], 'short_name': r['short_name'], 'criterion': crit, 'n_members': len(sets),
						  'pct_features_median': np.median(pct), 'pct_features_q1': np.percentile(pct, 25),
						  'pct_features_q3': np.percentile(pct, 75), 'pct_features_p05': np.percentile(pct, 5),
						  'pct_features_p95': np.percentile(pct, 95), 'nogueira': st, 'nogueira_ci_low': lo,
						  'nogueira_ci_high': hi, 'pcts': pct})
		summ.append({'task': r['task'], 'short_name': r['short_name'], 'n_members_with_features': n_members, 'n_distinct_features': len(g),
					 'n_features_available': len(av) if av is not None else np.nan,
					 'n_features_ge50': int((g['recurrence'] >= 0.5).sum()), 'max_recurrence': g['recurrence'].max(),
					 'median_recurrence': g['recurrence'].median(),
					 'chance_recurrence': ft.groupby('pipeline').size().mean() / n_av})
		for rank, (feat, x) in enumerate(g.head(TOP_N).iterrows(), 1):
			top.append({'task': r['task'], 'short_name': r['short_name'], 'rank': rank, 'feature': feat, 'image_type': x['image_type'],
						'feature_class': x['feature_class'], 'n_members': int(x['n']), 'n_members_total': n_members,
						'recurrence': round(x['recurrence'], 3)})
	s = pd.DataFrame(summ).sort_values('median_recurrence').reset_index(drop=True)
	sz = pd.DataFrame(sizes)

	te, names, mods, rows = task_rows(t)
	feats, avail, missing = load_feature_tables(te)
	h_top, h_mid, h_bot = 0.24 * len(s) + 1.0, 0.45 * len(s) + 0.9, 0.2 * len(rows) + 1.3
	# plate 1: panels a-d; plate 2 (figS6_feature_enrichment): panels e-f
	fig = plt.figure(figsize=(fc.WIDTH['double'], h_top + h_mid + 0.8))
	gs = fig.add_gridspec(2, 1, height_ratios=[h_top, h_mid], hspace=0.6)
	g_top = gs[0].subgridspec(1, 2, width_ratios=[1.7, 1], wspace=0.08)
	g_mid = gs[1].subgridspec(1, 2, width_ratios=[1.7, 1], wspace=0.08)
	a = fig.add_subplot(g_top[0, 0])
	b = fig.add_subplot(g_top[0, 1], sharey=a)
	data = [rec[k] for k in s['task']]
	a.boxplot(data, orientation='horizontal', widths=0.55, showfliers=False, patch_artist=True,
			  boxprops=dict(fc=fc.C['sky'], ec=fc.C['primary'], lw=0.6), medianprops=dict(color=fc.C['primary'], lw=1),
			  whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
	for i, v in enumerate(data):
		a.scatter(v, np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-0.16, 0.16, len(v)), s=2, color=fc.C['grey'], lw=0,
				  zorder=3, rasterized=True)
	a.axvline(0.5, color=fc.C['red'], lw=0.6, ls='--')
	a.scatter(s['chance_recurrence'], np.arange(1, len(s) + 1), marker='D', s=12, facecolor='white', edgecolor='black', lw=0.7, zorder=5,
			  label='expected by chance')
	a.legend(frameon=False, fontsize=5.5, loc='lower right', bbox_to_anchor=(1.0, 1.0), handletextpad=0.3, borderaxespad=0.1)
	a.set_xlim(0, 1.02)
	a.set_xlabel('Recurrence\n(share of top1 members selecting the feature)')
	a.set_yticks(range(1, len(s) + 1))
	a.set_yticklabels(s['short_name'])
	fc.panel_label(a, 'a', x=-0.38)

	yy = np.arange(1, len(s) + 1)
	b.barh(yy, s['n_features_available'], color='white', edgecolor=fc.C['grey'], lw=0.6, height=0.6, label='available after prefilter')
	b.barh(yy, s['n_distinct_features'], color=fc.C['sky'], alpha=0.45, height=0.6, label='selected by ≥ 1 member')
	b.barh(yy, s['n_features_ge50'], color=fc.C['primary'], height=0.6, label='selected by ≥ 50% of members')
	for i, (_, x) in enumerate(s.iterrows(), 1):
		tot = x['n_features_available'] if np.isfinite(x['n_features_available']) else x['n_distinct_features']
		b.text(tot * 1.02 + 2, i, f"{int(x['n_features_ge50'])} / {int(tot)} ({100 * x['n_features_ge50'] / tot:.0f}%)",
			   va='center', fontsize=5.3)
	b.set_xlim(0, np.nanmax(s['n_features_available'].fillna(s['n_distinct_features'])) * 1.45)
	b.set_xlabel('Features')
	b.legend(frameon=False, fontsize=5.3, loc='upper center', bbox_to_anchor=(0.45, -0.3), ncol=1, handlelength=1.2)
	b.tick_params(axis='y', length=0, labelleft=False)
	fc.panel_label(b, 'b', x=-0.05)

	# (c) features per member as share of available, (d) Nogueira stability; same task order as (a)
	c = fig.add_subplot(g_mid[0, 0])
	d = fig.add_subplot(g_mid[0, 1], sharey=c)
	offs = {'top1': 0.25, 'top5': 0.0, 'top10': -0.25}
	for i, task in enumerate(s['task'], 1):
		for crit, color in ENSEMBLES:
			e = sz[(sz['task'] == task) & (sz['criterion'] == crit)]
			if e.empty:
				continue
			e = e.iloc[0]
			c.boxplot([e['pcts']], positions=[i + offs[crit]], orientation="horizontal", widths=0.22, showfliers=False,
					  whis=(5, 95), patch_artist=True, boxprops=dict(fc=color, ec=fc.C['grey'], lw=0.5),
					  medianprops=dict(color='black', lw=0.8), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
			if np.isfinite(e['nogueira']):
				d.errorbar(e['nogueira'], i + offs[crit], xerr=[[e['nogueira'] - e['nogueira_ci_low']], [e['nogueira_ci_high'] - e['nogueira']]],
						   fmt='o', ms=3, color=color, mec=fc.C['grey'], mew=0.4, ecolor=fc.C['grey'], elinewidth=0.6, capsize=0)
		e = sz[(sz['task'] == task) & (sz['criterion'] == 'one-se')]
		if not e.empty:
			c.scatter(e['pct_features_median'], [i], marker='D', s=12, facecolor=fc.C['red'], edgecolor='white', lw=0.4, zorder=5)
	c.set_yticks(range(1, len(s) + 1))
	c.set_yticklabels(s['short_name'])
	c.set_ylim(0.5, len(s) + 0.5)
	c.set_xlim(0, 100)
	c.set_xlabel('Features per member\n(% of the features available after the prefilter)')
	fc.panel_label(c, 'c', x=-0.38)
	d.axvline(0, color=fc.C['grey'], lw=0.6, ls='--')
	d.set_xlim(min(-0.05, np.nanmin(sz['nogueira_ci_low']) - 0.02), max(0.5, np.nanmax(sz['nogueira_ci_high']) + 0.05))
	d.set_xlabel('Selection stability (Nogueira index)\n0 = chance, 1 = identical subsets')
	d.tick_params(axis='y', length=0, labelleft=False)
	fc.panel_label(d, 'd', x=-0.05)
	handles = [plt.Rectangle((0, 0), 1, 1, fc=color, ec=fc.C['grey'], lw=0.5, label=crit) for crit, color in ENSEMBLES]
	handles.append(plt.Line2D([], [], marker='D', ls='', ms=4, mfc=fc.C['red'], mec='white', label='one-SE (single pipeline)'))
	c.legend(handles=handles, frameon=False, fontsize=5.5, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=4, handlelength=1.2,
			 columnspacing=1.0, borderaxespad=0.1)

	fc.save(fig, cfg, 'figS6_feature_recurrence', pd.concat([s.assign(panel='a-b'), sz.drop(columns='pcts').assign(panel='c-d')],
															 ignore_index=True))

	fig2 = plt.figure(figsize=(fc.WIDTH['double'], h_bot + 0.6))
	g_bot = fig2.add_gridspec(1, 2, width_ratios=[1, 1.45], wspace=0.35)
	enr = enrichment_panels(fig2, [fig2.add_subplot(g_bot[0, 0]), fig2.add_subplot(g_bot[0, 1])], rows, names, mods, feats, avail,
							letters=('e', 'f'))
	if missing:
		print(f'note: selected_features.tsv or train.filtered.tsv not found for {", ".join(missing)} - left out of panels e and f')
	fc.save(fig2, cfg, 'figS6_feature_enrichment', pd.DataFrame(enr))
	fc.save_table(cfg, 'tableS5_top_features', pd.DataFrame(top))


if __name__ == '__main__':
	main()
