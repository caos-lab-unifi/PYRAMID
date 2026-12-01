#!/usr/bin/env python3
"""
Supplementary Tables S1-S6 as PDF (one file per table, A4, same style as Figure 1b), built from the
TSVs written by tables_supplementary.py and figS6_feature_recurrence.py (run those first).

S1 datasets · S2 search space (pipeline steps, classifier grids, run settings) · S3 all held-out
metrics (one row per task x criterion; page S3b: clinical reference for binary RADCURE, if available) ·
S4 patients, data audit and computational accounting · S5 most recurrent features · S6 inner-metric sensitivity (if Figure S8 was run) ·
S7/S7b comparison with published results (if tables_external.py was run).
Long tables continue on the next page with the header repeated.

Usage: python tables_pdf.py -c figures_config.json
"""

import os
import sys
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

import figcommon as fc

A4_LAND, A4_PORT = (11.69, 8.27), (8.27, 11.69)
STRIPE, INK, HEAD = '#F4F4F4', '#222222', '#0072B2'
MARGIN = 0.55


def fmt(v, nd=None):

	if v is None or (isinstance(v, float) and np.isnan(v)):
		return ''
	if isinstance(v, (int, np.integer)):
		return f'{v:,}'.replace(',', ' ')
	if isinstance(v, (float, np.floating)):
		if nd is not None:
			return f'{v:.{nd}f}'
		return f'{int(v):,}'.replace(',', ' ') if float(v).is_integer() else f'{v:.3g}'
	return str(v)


def render(path, title, df, widths, page=A4_LAND, fontsize=7, caption=None, aligns=None, group_col=None, pdf=None):

	'''
	df: strings only. widths: relative column widths. aligns: 'l'/'r'/'c' per column.
	group_col: rows with the same value in this column share the stripe color.
	'''

	cols = list(df.columns)
	aligns = aligns or ['l'] * len(cols)
	pw, ph = page
	usable_w = pw - 2 * MARGIN
	wcol = np.array(widths, float) / np.sum(widths) * usable_w
	char_w = fontsize * 0.56 / 72                                      # inches per character (body)
	char_wh = fontsize * 0.64 / 72                                     # header is bold
	line_h = fontsize * 1.35 / 72
	pad = 0.05

	def wrap(text, w, cw=None):
		n = max(4, int((w - 2 * pad) / (cw or char_w)))
		return [l for part in str(text).split('\n') for l in (textwrap.wrap(part, n, break_long_words=True) or [''])] or ['']

	head = [wrap(c, w, char_wh) for c, w in zip(cols, wcol)]
	head_h = max(len(h) for h in head) * line_h + 2 * pad
	rows = [[wrap(str(v), w) for v, w in zip(r, wcol)] for r in df.itertuples(index=False)]
	row_h = [max(len(c) for c in r) * line_h + 2 * pad for r in rows]

	if group_col is not None:
		g = df[group_col].tolist()
		stripe, k = [], 0
		for i in range(len(g)):
			if i and g[i] != g[i - 1]:
				k += 1
			stripe.append(k % 2 == 0)
	else:
		stripe = [i % 2 == 0 for i in range(len(rows))]

	cap_lines = textwrap.wrap(caption, int(usable_w / (6.5 * 0.5 / 72))) if caption else []
	top_space = 0.75
	bottom_space = 0.45 + len(cap_lines) * 6.5 * 1.4 / 72

	own = pdf is None
	pdf = PdfPages(path) if own else pdf
	if True:
		i, pg = 0, 1
		while i < len(rows) or (i == 0 and not rows):
			fig = plt.figure(figsize=page)
			ax = fig.add_axes([0, 0, 1, 1])
			ax.set_xlim(0, pw)
			ax.set_ylim(ph, 0)
			ax.axis('off')
			ax.text(MARGIN, 0.45, title + ('' if pg == 1 else ' (continued)'), fontsize=10, fontweight='bold', color=INK, va='center')
			y = top_space
			x = MARGIN
			for c, w, h, a in zip(cols, wcol, head, aligns):
				tx = {'l': x + pad, 'r': x + w - pad, 'c': x + w / 2}[a]
				ax.text(tx, y + pad, '\n'.join(h), fontsize=fontsize, fontweight='bold', color=HEAD, va='top',
						ha={'l': 'left', 'r': 'right', 'c': 'center'}[a], linespacing=1.2)
				x += w
			y += head_h
			ax.plot([MARGIN, pw - MARGIN], [y, y], color=INK, lw=0.6)
			while i < len(rows) and y + row_h[i] <= ph - bottom_space:
				if stripe[i]:
					ax.add_patch(Rectangle((MARGIN, y), usable_w, row_h[i], fc=STRIPE, ec='none', zorder=0))
				x = MARGIN
				for cell, w, a in zip(rows[i], wcol, aligns):
					tx = {'l': x + pad, 'r': x + w - pad, 'c': x + w / 2}[a]
					ax.text(tx, y + pad, '\n'.join(cell), fontsize=fontsize, color=INK, va='top',
							ha={'l': 'left', 'r': 'right', 'c': 'center'}[a], linespacing=1.2)
					x += w
				y += row_h[i]
				i += 1
			ax.plot([MARGIN, pw - MARGIN], [y, y], color=INK, lw=0.6)
			if cap_lines and i >= len(rows):
				ax.text(MARGIN, y + 0.15, '\n'.join(cap_lines), fontsize=6.5, color='#555555', va='top', linespacing=1.3)
			ax.text(pw - MARGIN, ph - 0.3, f'{pg}', fontsize=7, color='#8C8C8C', ha='right')
			pdf.savefig(fig)
			plt.close(fig)
			pg += 1
			if not rows:
				break
	if own:
		pdf.close()
		print(f'wrote {path} ({pg - 1} page(s))')


def need(cfg, name):

	f = os.path.join(cfg['out'], name + '.tsv')
	if not os.path.exists(f):
		sys.exit(f'ERROR: {f} not found - run tables_supplementary.py and figS6_feature_recurrence.py first')
	return pd.read_csv(f, sep='\t')


def main():

	cfg = fc.load_config(fc.config_arg())
	out = cfg['out']
	plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})

	# ---- S1 datasets
	d = need(cfg, 'tableS1_datasets')
	pct = lambda p, n, q: '' if pd.isna(p) or p == '' else f'{int(float(p))} ({float(q):.0f}%)'
	t = pd.DataFrame({
		'Dataset': d['Dataset'], 'Tumor': d['Tumor'], 'Imaging': d['Imaging'], 'ROI': d['ROI'], 'Source': d['Source'],
		'Label class': d['Label class'].str.replace(' (binary)', '', regex=False), 'Label': d['Label'],
		'Positive class': d['Positive class'],
		'Training (n)': d['Training (n)'].map(fmt), 'Training positives': [pct(p, n, q) for p, n, q in zip(d['Training positives'], d['Training (n)'], d['Training prevalence (%)'])],
		'Test (n)': d['Test (n)'].map(fmt), 'Test positives': [pct(p, n, q) for p, n, q in zip(d['Test positives'], d['Test (n)'], d['Test prevalence (%)'])],
	}).fillna('')
	render(os.path.join(out, 'tableS1_datasets.pdf'), 'Supplementary Table S1. Datasets', t,
		   [1.25, 1.6, 0.75, 0.95, 1.0, 0.95, 1.45, 1.4, 1.1, 0.85, 0.8, 0.85], aligns=list('llllllllrrrr'),
		   caption='Training and test sizes are the patients used by NESTOR (after removing patients without the label); '
				   'positives = patients in the positive class, with the prevalence in brackets. Each dataset is split once: '
				   'RADCURE and UCSF-PDGM (Glioma IDH1, MGMT) use the training/test partition provided by the original source '
				   '(TCIA RADCURE-challenge; BraTS21 Segmentation Cohort); the other 9 tasks use a stratified 70/30 split '
				   '(fixed seed).')

	# ---- S2 search space
	s = need(cfg, 'tableS2_search_space')
	a = s[s['part'].str.startswith('a')]
	ta = pd.DataFrame({'Step': a['axis'].str.replace('sampling', 'class-imbalance sampler'), 'Value': a['value'],
					   'Pipelines declared': a['n_declared'].map(fmt), 'Completed': a['n_completed'].map(fmt),
					   'Failed': a['n_failed'].map(fmt), 'Failure reasons': a['failure_reasons'].fillna('').str.replace('_', ' ')})
	b = s[s['part'].str.startswith('b')]
	tb = pd.DataFrame({'Classifier': b['axis'], 'Hyperparameter': b['value'], 'Grid': (b['grid'] if 'grid' in b.columns else pd.Series('', index=b.index)).fillna('').str.replace('"', '')})
	c = s[s['part'].str.startswith('c')]
	import re
	lines = [re.sub(r'^\[[^\]]*\]\[[^\]]*\]\s*', '', str(v)).strip() for v in c['value'].fillna('')]
	lines = [re.sub(r'^Outer CV: [^;]*;\s*', '', l) for l in lines
			 if l and not l.startswith(('Outer fold', 'Criterion', 'Fixed external validation mode: --outer', 'Spearman prefilter: removed')) and 'AUC =' not in l]
	tc = pd.DataFrame({'Run settings (identical for every task, from the NESTOR log)': lines})
	path = os.path.join(out, 'tableS2_search_space.pdf')
	with PdfPages(path) as pdf:
		render(path, 'Supplementary Table S2a. Search space: pipeline steps (summed over the 12 tasks)', ta, [1.4, 1.3, 1.0, 0.9, 0.8, 4.2],
			   aligns=list('llrrrl'), group_col='Step', pdf=pdf)
		render(path, 'Supplementary Table S2b. Classifier hyperparameter grids', tb, [2.2, 1.6, 5.0], group_col='Classifier', pdf=pdf)
		render(path, 'Supplementary Table S2c. Run settings', tc, [1], pdf=pdf)
	print(f'wrote {path}')

	# ---- S3 metrics: one row per task x criterion
	m = need(cfg, 'tableS3_metrics')
	keep = [('roc_auc', 'ROC-AUC', 'raw'), ('pr_auc', 'PR-AUC', 'raw'), ('balanced_accuracy', 'BA', 'raw'), ('sensitivity', 'Sensitivity', 'raw'),
			('specificity', 'Specificity', 'raw'), ('brier_score', 'Brier raw', 'raw'), ('brier_score', 'Brier corrected', 'corr'),
			('calibration_intercept', 'Intercept raw', 'raw'), ('calibration_intercept', 'Intercept corrected', 'corr')]
	m['criterion'] = m['criterion'].replace({'one-se': 'one-SE v2', 'one-se-v1': 'one-SE v1'})
	order = ['top1', 'top5', 'top10', 'one-SE v1', 'one-SE v2']
	rows = []
	names = need(cfg, 'tableS1_datasets')['Dataset'].tolist()
	for ds in names:
		for crit in order:
			sub = m[(m['short_name'] == ds) & (m['criterion'] == crit)].set_index('metric')
			if sub.empty:
				continue
			row = {'Dataset': ds, 'Criterion': crit}
			for met, lab, ver in keep:
				col = 'raw [95% CI]' if ver == 'raw' else 'prior-corrected [95% CI]'
				v = sub.loc[met, col] if met in sub.index else ''
				row[lab] = '' if pd.isna(v) else str(v).replace(' [', '\n[')
			rows.append(row)
	t3 = pd.DataFrame(rows)
	path = os.path.join(out, 'tableS3_metrics.pdf')
	pdf3 = PdfPages(path)
	render(path, 'Supplementary Table S3. Held-out metrics per task and selection criterion', t3,
		   [1.25, 0.8] + [1] * len(keep), aligns=['l', 'l'] + ['c'] * len(keep), fontsize=6.3, group_col='Dataset', pdf=pdf3,
		   caption='Point estimate and patient bootstrap 95% CI (2,000 resamples) on the held-out test set. Threshold-dependent metrics at 0.5 on '
				   'the probabilities as trained (identical to NESTOR); Brier score and calibration intercept also after post-hoc prior '
				   'correction to the training prevalence. ROC-AUC and PR-AUC are computed on raw probabilities; for ensembles whose '
				   'members have different effective prevalences the correction can slightly change them (corrected values in the TSV '
				   'version). Primary criterion: top1; '
				   'one-SE rule v1 = fewest features, v2 = classifier complexity then features (sensitivity analysis). '
				   'For models calibrated with CalibratedClassifierCV, probabilities are on the training-prevalence scale; at the '
				   'pre-specified threshold of 0.5, the one-SE models of NSCLC EGFR and NSCLC KRAS predict no positive case '
				   '(sensitivity 0, balanced accuracy 0.500). Confidence intervals of the calibration intercept (and of the calibration '
				   'slope, in the TSV version of this table) are unstable in tasks with few test events (Glioma IDH1, NSCLC EGFR, and '
				   'NSCLC KRAS) and should not be interpreted.')
	f3b = os.path.join(out, 'tableS3b_clinical_reference.tsv')
	if os.path.exists(f3b):
		b = pd.read_csv(f3b, sep='\t')
		names = {'clinical': 'Clinical (logistic, challenge covariates)', 'radiomics_top1': 'Radiomics (NESTOR top1)',
				 'radiomics_top1 - clinical': 'Difference: radiomics - clinical'}
		mets = [('roc_auc', 'ROC-AUC'), ('pr_auc', 'PR-AUC (average precision)'), ('brier_score', 'Brier score')]
		rows = []
		for mod in [m for m in names if m in set(b['model'])]:
			sub = b[b['model'] == mod].set_index('metric')
			row = {'Model': names[mod]}
			for k, lab in mets:
				if k in sub.index:
					r = sub.loc[k]
					v = fc.fmt_ci(r['estimate'], r['ci_lower_95'], r['ci_upper_95'], nd=3)
					row[lab] = v + (f" (p = {r['bootstrap_p']:.2f})" if pd.notna(r['bootstrap_p']) else '')
			rows.append(row)
		ev = b.loc[b['model'] == 'clinical', ['n_patients', 'n_events']].iloc[0]
		render(path, 'Supplementary Table S3b. RADCURE 2-year death: radiomics versus the clinical reference model', pd.DataFrame(rows),
			   [2.2, 1.6, 1.6, 1.6], aligns=list('lccc'), pdf=pdf3,
			   caption=f'Held-out test set: {int(ev["n_patients"])} patients, {int(ev["n_events"])} deaths within 2 years. Clinical model: '
					   'logistic regression on the covariates of the RADCURE challenge baseline (age, sex, T and N stage grouped, HPV status; '
					   'missing values as their own category), fitted on the same training patients used by NESTOR. Radiomics: top1 ensemble, '
					   'probabilities after prior correction for the Brier score. Patient bootstrap 95% CI (2,000 resamples); the difference '
					   'uses the same resamples for both models (paired), two-sided bootstrap p. The CIs come from this bootstrap, paired with '
					   'the clinical model, so they can differ slightly from those of Table S3; the point estimates of ROC-AUC and Brier score '
					   'coincide with Table S3. PR-AUC is here the average precision, whereas Table S3 reports the area under the '
					   'precision-recall curve (trapezoidal rule), hence the small difference in the radiomics point estimate.')
	pdf3.close()
	print(f'wrote {path}')

	# ---- S4 accounting
	acc = need(cfg, 'tableS4_accounting')
	acc = acc[acc['task'] != 'environment']   # older tables listed the software environment here
	t4 = pd.DataFrame({'Dataset': acc['short_name'], 'Features after prefilter': acc['features_after_prefilter'].map(fmt),
					   'Removed by prefilter': acc['features_removed_by_prefilter'].map(fmt), 'Pipelines declared': acc['pipelines_declared'].map(fmt),
					   'Completed': acc['pipelines_completed'].map(fmt), 'Failed': acc['pipelines_failed'].map(fmt),
					   'top1': acc['n_top1'].map(fmt), 'top5': acc['n_top5'].map(fmt), 'top10': acc['n_top10'].map(fmt),
					   'One-SE band': acc['n_one-se-band'].map(fmt),
					   'Wall-clock (h)': [fmt(v, 2 if v < 1 else 1) for v in pd.to_numeric(acc['wall_clock_hours'], errors='coerce')]})
	import tables_supplementary as ts
	t4a = pd.DataFrame({'Dataset': acc['short_name'], 'Training (n)': acc['n_train'].map(fmt), 'Test (n)': acc['n_test'].map(fmt),
						'Unique patients (training)': acc['n_train_unique'].map(fmt), 'Unique patients (test)': acc['n_test_unique'].map(fmt),
						'Train/test overlap': acc['train_test_overlap'].map(fmt),
						'Excluded (reason)': [f'{fmt(n)}' + ('' if int(n) == 0 else f' ({ts.readable_reasons(t)})')
											  for n, t in zip(acc['n_dropped'], acc['dropped_reasons'])],
						'Identical feature rows (training)': acc['train_rows_identical_features'].map(fmt),
						'Identical feature rows (test)': acc['test_rows_identical_features'].map(fmt),
						'Test rows identical to a training row': acc['test_rows_identical_to_train'].map(fmt)})
	note = ts.shared_note(cfg)
	path = os.path.join(out, 'tableS4_accounting.pdf')
	pdf4 = PdfPages(path)
	render(path, 'Supplementary Table S4a. Patients analyzed and data audit', t4a,
		   [1.4, 0.8, 0.7, 0.9, 0.9, 0.9, 1.6, 0.9, 0.9, 1.0], aligns=['l'] + ['r'] * 4 + ['c', 'l'] + ['r'] * 3, pdf=pdf4,
		   caption='Patients actually analyzed by NESTOR (after the exclusions listed). Unique patients: distinct identifiers; '
				   'train/test overlap: identifiers present in both sets. Identical feature rows: patients whose radiomic feature '
				   'vector (all features of the input file, before the prefilter, values to 1e-10) equals that of another patient of the '
				   'same set, and test patients whose vector equals that of a training patient (a duplicated scan across the split).'
				   + (' Note. ' + note if note else ''))
	render(path, 'Supplementary Table S4b. Computational accounting', t4,
		   [1.4, 0.9, 0.9, 0.9, 0.9, 0.8, 0.6, 0.6, 0.6, 0.8, 0.8], aligns=['l'] + ['r'] * 10, pdf=pdf4,
		   caption='Pipelines per task = transformations x samplers x feature-selection methods x classifiers; failed = no hyperparameter '
				   'configuration produced a score on every inner fold (e.g. feature selection or sampler not applicable on a fold). '
				   'Size of each selection in pipelines. Wall-clock time with 20 threads.')
	pdf4.close()
	print(f'wrote {path} (S4a patients and data audit, S4b computational accounting)')

	# ---- S5 top features
	f = need(cfg, 'tableS5_top_features')
	t5 = pd.DataFrame({'Dataset': f['short_name'], 'Rank': f['rank'].map(fmt), 'Feature': f['feature'], 'Image type': f['image_type'],
					   'Class': f['feature_class'], 'Members selecting it': [f'{a} / {b}' for a, b in zip(f['n_members'], f['n_members_total'])],
					   'Recurrence': [fmt(v, 2) for v in f['recurrence']]})
	render(os.path.join(out, 'tableS5_top_features.pdf'), 'Supplementary Table S5. Most recurrent radiomic features in the top1 ensembles', t5,
		   [1.3, 0.45, 3.6, 0.8, 0.8, 1.0, 0.75], page=A4_PORT, aligns=list('lrlllrr'), fontsize=6.5, group_col='Dataset',
		   caption='For each task, the 10 features selected by the largest share of the top1 pipelines (recurrence = members selecting the '
				   'feature / members). Image type and class parsed from the PyRadiomics feature name.')


	# ---- S6 inner-metric sensitivity (written by figS8_metric_sensitivity.py)
	f6 = os.path.join(out, 'tableS6_metric_sensitivity.tsv')
	if os.path.exists(f6):
		m6 = pd.read_csv(f6, sep='\t')
		order = need(cfg, 'tableS1_datasets')['Dataset'].tolist()
		m6['o'] = m6['short_name'].map({n: i for i, n in enumerate(order)})
		m6 = m6.sort_values(['o', 'criterion'], key=lambda c: c.map({'top1': 0, 'top5': 1, 'top10': 2}) if c.name == 'criterion' else c)
		d3 = lambda v: f'{v:.3f}'
		dci = lambda e, l, h, p: f'{e:+.3f} [{l:+.3f}, {h:+.3f}]' + (f'\np = {p:.2f}' if p >= 0.01 else '\np < 0.01')
		t6 = pd.DataFrame({'Dataset': m6['short_name'], 'Criterion': m6['criterion'],
						   'AUC, selected by BA': m6['auc_sel_ba'].map(d3), 'AUC, selected by AUC': m6['auc_sel_auc'].map(d3),
						   'Δ AUC [95% CI]': [dci(*x) for x in zip(m6['d_auc'], m6['d_auc_lo'], m6['d_auc_hi'], m6['d_auc_p'])],
						   'BA, selected by BA': m6['ba_sel_ba'].map(d3), 'BA, selected by AUC': m6['ba_sel_auc'].map(d3),
						   'Δ BA [95% CI]': [dci(*x) for x in zip(m6['d_ba'], m6['d_ba_lo'], m6['d_ba_hi'], m6['d_ba_p'])],
						   'Members in common': [f'{a} / {b} / {c}' for a, b, c in zip(m6['n_common'], m6['n_members_ba'], m6['n_members_auc'])],
						   'Jaccard': m6['jaccard'].map(lambda v: f'{v:.2f}'),
						   'Spearman ρ inner ranks': m6['spearman_inner'].map(lambda v: f'{v:.2f}')})
		render(os.path.join(out, 'tableS6_metric_sensitivity.pdf'), 'Supplementary Table S6. Sensitivity to the inner selection metric', t6,
			   [1.25, 0.6, 0.8, 0.8, 1.5, 0.8, 0.8, 1.5, 1.0, 0.6, 0.8], aligns=['l', 'l'] + ['c'] * 9, fontsize=6.3, group_col='Dataset',
			   caption='Same battery run twice with a different inner-CV metric (used for feature selection, hyperparameter tuning and the inner score that defines the ensembles): balanced accuracy (BA, primary) or ROC-AUC; everything '
					   'else identical. Held-out metrics of the ensembles (BA at threshold 0.5); Δ = selected by AUC minus selected by BA, '
					   'patient bootstrap 95% CI with the same resamples for both (2,000), two-sided bootstrap p. Members in common = '
					   'shared / members selected by BA / by AUC. Spearman ρ between the inner-CV scores of all pipelines in the two runs '
					   '(training data only).')

	# ---- S7 / S7b comparison with published results (written by tables_external.py)
	f7, f7b = os.path.join(out, 'tableS7_autoradiomics_worc.tsv'), os.path.join(out, 'tableS7b_radcure_challenge.tsv')
	if os.path.exists(f7) and os.path.exists(f7b):
		path = os.path.join(out, 'tableS7_external_comparison.pdf')
		with PdfPages(path) as pdf:
			t7 = pd.read_csv(f7, sep='\t', dtype=str).drop(columns='task')
			render(path, 'Supplementary Table S7. WORC datasets: this study versus AutoRadiomics and WORC (descriptive)', t7,
				   [1.2, 1.1, 1.3, 1.1, 1.3, 1.1, 0.9], aligns=['l'] + ['c'] * 6, fontsize=7, pdf=pdf,
				   caption='Same patients, different splits: this study uses its fixed 70/30 split; AutoRadiomics (Woźnicki et al., Front Radiol '
						   '2022, Tables 1-2) an 80/20 split with 5-fold cross-validation on the training part; WORC (Starmans et al.) as quoted '
						   'by AutoRadiomics. Test AUC with bootstrap 95% CI. The test sets are not the same patients: the values are placed side '
						   'by side, not compared statistically.')
			t7b = pd.read_csv(f7b, sep='\t', dtype=str).fillna('')
			render(path, 'Supplementary Table S7b. RADCURE: this study versus the RADCURE challenge (descriptive)', t7b,
				   [3.2, 1.1, 1.4, 1.4, 1.9], aligns=['l', 'c', 'c', 'c', 'l'], fontsize=7, pdf=pdf,
				   caption='Challenge values from Kazmierski et al. (Cancer Res Commun 2023, doi:10.1158/2767-9764.CRC-22-0152; temporal test set, '
						   'n = 750, diagnosed 2016-2018). Submissions: Table 1 of the published article (best: rank 1; best imaging-only: rank 9, '
						   'two-stream 3D DenseNet without EMR features; best engineered-radiomics-only: rank 12). Baselines (clinical, radiomics, '
						   'volume): plotted only in Figure 2 of the published article; values from the results table of Figure 5e of the arXiv '
						   'preprint (arXiv:2101.11935). This study uses the same '
						   'temporal test set, restricted to the patients with radiomic features (survival, n = 715); for the binary 2-year '
						   'endpoint the patients censored before 2 years are excluded (n = 570), so the AUROC is not computed on the same '
						   'patients as in the challenge, while the C-index (Harrell) is nearly comparable. Clinical reference model: the '
						   'challenge baseline-clinical covariates (age, sex, T, N, HPV), fitted on our training set only. A combined '
						   'clinical + radiomic model was fitted for the survival endpoint only.')
		print(f'wrote {path} (2 pages)')


if __name__ == '__main__':
	main()
