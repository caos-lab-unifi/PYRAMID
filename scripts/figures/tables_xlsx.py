#!/usr/bin/env python3
"""
All Supplementary Tables in one Excel file, Supplementary_Tables.xlsx, built from the TSVs written by
tables_supplementary.py, figS6_feature_recurrence.py, figS8_metric_sensitivity.py and tables_external.py
(run those first; make_all.sh runs this script after them).

Sheet "Index" (sheet, description), then one sheet per table: S1, S2a, S2b, S2c, S3, S3b, S4a, S4b, S5,
S6, S7, S7b. In every table sheet: row 1 = title and notes in one wrapped cell, row 2 = header, data from
row 3, panes frozen below the header. Values are stored as numbers (point estimate and 95% CI in separate
columns) with the number of decimals of the PDF tables (two for wall-clock times under one hour).

Usage: python tables_xlsx.py -c figures_config.json
"""

import os
import re
import sys

import numpy as np
import pandas as pd

import figcommon as fc
import tables_supplementary as ts

OUT_NAME = 'Supplementary_Tables.xlsx'
P_FMT = '[<0.01]"< 0.01";0.00'          # bootstrap p: number, shown as "< 0.01" below 0.01
D3, D2, D0 = '0.000', '0.00', '0'
SIGNED3 = '+0.000;-0.000;0.000'
# stored values are rounded to the decimals shown (as in the PDF tables); p keeps 3 decimals for the "< 0.01" format
DECIMALS = {D3: 3, D2: 2, D0: None, '0.0': 1, SIGNED3: 3, P_FMT: 3}


def need(cfg, name, optional=False):

	f = os.path.join(cfg['out'], name + '.tsv')
	if not os.path.exists(f):
		if optional:
			return None
		sys.exit(f'ERROR: {f} not found - run make_all.sh (tables_supplementary.py, figS6_feature_recurrence.py, ...) first')
	return pd.read_csv(f, sep='\t')


CI_RE = re.compile(r'^\s*([-+]?[0-9.]+)\s*(?:\[\s*([-+]?[0-9.]+)\s*,\s*([-+]?[0-9.]+)\s*\])?\s*$')


def parse_ci(s):

	'''"0.755 [0.695, 0.814]" -> (0.755, 0.695, 0.814); "" / NaN -> (nan, nan, nan).'''

	if not isinstance(s, str) or not s.strip():
		return (np.nan, np.nan, np.nan)
	m = CI_RE.match(s)
	if not m:
		raise ValueError(f'cannot parse estimate [CI]: {s!r}')
	return tuple(float(x) if x is not None else np.nan for x in m.groups())


class Sheet:

	'''One table: id (sheet name), title, caption, DataFrame and per-column number formats.'''

	def __init__(self, sid, title, df, caption='', formats=None, cell_formats=None, widths=None):
		self.sid, self.title, self.df, self.caption = sid, title, df, caption
		self.formats = formats or {}             # column -> Excel number format
		self.cell_formats = cell_formats or {}   # (row index, column) -> format (overrides the column)
		self.widths = widths or {}


def ci_cols(df, name, values, fmt, formats):

	'''Add three numeric columns (estimate, 95% CI lower, 95% CI upper).'''

	est, lo, hi = zip(*values) if len(values) else ([], [], [])
	for suffix, v in (('', est), (' 95% CI lower', lo), (' 95% CI upper', hi)):
		df[name + suffix] = list(v)
		formats[name + suffix] = fmt


# ---------------------------------------------------------------- tables

def s1(cfg):

	d = need(cfg, 'tableS1_datasets')
	t = pd.DataFrame({'Dataset': d['Dataset'], 'Tumor': d['Tumor'], 'Imaging': d['Imaging'], 'ROI': d['ROI'], 'Source': d['Source'],
					  'Label class': d['Label class'].str.replace(' (binary)', '', regex=False), 'Label': d['Label'],
					  'Positive class': d['Positive class'],
					  'Training (n)': d['Training (n)'], 'Training positives (n)': d['Training positives'],
					  'Training prevalence (%)': 100 * d['Training positives'] / d['Training (n)'],
					  'Test (n)': d['Test (n)'], 'Test positives (n)': d['Test positives'],
					  'Test prevalence (%)': 100 * d['Test positives'] / d['Test (n)']})   # from the counts, as in Figure 1b
	f = {c: D0 for c in t.columns if c.endswith('(n)') or c.endswith('(%)')}
	return [Sheet('S1', 'Supplementary Table S1. Datasets', t, formats=f,
				  caption='Training and test sizes are the patients used by NESTOR (after removing patients without the label); '
						  'positives = patients in the positive class; prevalence = positives / patients (%). Each dataset is split once: '
						  'RADCURE and UCSF-PDGM (Glioma IDH1, MGMT) use the training/test partition provided by the original source '
						  '(TCIA RADCURE-challenge; BraTS21 Segmentation Cohort); the other 9 tasks use a stratified 70/30 split '
						  '(fixed seed).')]


def s2(cfg):

	s = need(cfg, 'tableS2_search_space')
	a = s[s['part'].str.startswith('a')]
	ta = pd.DataFrame({'Step': a['axis'].str.replace('sampling', 'class-imbalance sampler').values, 'Value': a['value'].values,
					   'Pipelines declared': a['n_declared'].values, 'Completed': a['n_completed'].values, 'Failed': a['n_failed'].values,
					   'Failure reasons': a['failure_reasons'].fillna('').str.replace('_', ' ').values})
	b = s[s['part'].str.startswith('b')]
	grid = b['grid'] if 'grid' in b.columns else pd.Series('', index=b.index)
	tb = pd.DataFrame({'Classifier': b['axis'].values, 'Hyperparameter': b['value'].values, 'Grid': grid.fillna('').str.replace('"', '').values})
	c = s[s['part'].str.startswith('c')]
	lines = [re.sub(r'^\[[^\]]*\]\[[^\]]*\]\s*', '', str(v)).strip() for v in c['value'].fillna('')]
	lines = [re.sub(r'^Outer CV: [^;]*;\s*', '', l) for l in lines
			 if l and not l.startswith(('Outer fold', 'Criterion', 'Fixed external validation mode: --outer', 'Spearman prefilter: removed')) and 'AUC =' not in l]
	# wording for the manuscript: no file names, no "nested" for the fixed-test-set design
	lines = [l.replace('(whole band exported: ensemble_export.one-se-band.tsv)', '(the whole band is exported)')
			  .replace('the nested search runs entirely within', 'the search runs entirely within')
			  .replace('the validation set is used exactly once, at the end, for a single held-out evaluation per selection criterion',
					   'the validation set is used only after selection, to evaluate each selection criterion and, for description '
					   'only, the non-selected pipelines') for l in lines]
	tc = pd.DataFrame({'Run settings (identical for every task, from the NESTOR log)': lines})
	n = ['Pipelines declared', 'Completed', 'Failed']
	return [Sheet('S2a', 'Supplementary Table S2a. Search space: pipeline steps (summed over the 12 tasks)', ta,
				  formats={c: D0 for c in n},
				  caption='Pipelines declared = pipelines containing the step value, summed over the 12 tasks; completed = pipelines '
						  'with a score on every inner fold; failed = no hyperparameter configuration produced a score on every inner fold.'),
			Sheet('S2b', 'Supplementary Table S2b. Classifier hyperparameter grids', tb,
				  caption='Hyperparameter values explored by the randomized search for each classifier.'),
			Sheet('S2c', 'Supplementary Table S2c. Run settings', tc,
				  caption='Settings of the NESTOR runs, identical for every task.', widths={tc.columns[0]: 140})]


S3_METRICS = [('roc_auc', 'ROC-AUC (raw)', 'raw'), ('roc_auc', 'ROC-AUC (corrected)', 'corr'),
			  ('pr_auc', 'PR-AUC (raw)', 'raw'), ('pr_auc', 'PR-AUC (corrected)', 'corr'),
			  ('balanced_accuracy', 'Balanced accuracy', 'raw'), ('sensitivity', 'Sensitivity', 'raw'), ('specificity', 'Specificity', 'raw'),
			  ('brier_score', 'Brier score (raw)', 'raw'), ('brier_score', 'Brier score (corrected)', 'corr'),
			  ('calibration_intercept', 'Calibration intercept (raw)', 'raw'), ('calibration_intercept', 'Calibration intercept (corrected)', 'corr'),
			  ('calibration_slope', 'Calibration slope (raw)', 'raw'), ('calibration_slope', 'Calibration slope (corrected)', 'corr')]


def s3(cfg):

	m = need(cfg, 'tableS3_metrics')
	m['criterion'] = m['criterion'].replace({'one-se': 'one-SE v2', 'one-se-v1': 'one-SE v1'})
	order = ['top1', 'top5', 'top10', 'one-SE v1', 'one-SE v2']
	keys = []
	for ds in need(cfg, 'tableS1_datasets')['Dataset']:
		for crit in order:
			if not m[(m['short_name'] == ds) & (m['criterion'] == crit)].empty:
				keys.append((ds, crit))
	t, f = pd.DataFrame({'Dataset': [k[0] for k in keys], 'Criterion': [k[1] for k in keys]}), {}
	idx = m.set_index(['short_name', 'criterion', 'metric'])
	for met, lab, ver in S3_METRICS:
		col = 'raw [95% CI]' if ver == 'raw' else 'prior-corrected [95% CI]'
		vals = [parse_ci(idx.loc[(ds, crit, met), col]) if (ds, crit, met) in idx.index else (np.nan,) * 3 for ds, crit in keys]
		ci_cols(t, lab, vals, D3, f)
	t3 = Sheet('S3', 'Supplementary Table S3. Held-out metrics per task and selection criterion', t, formats=f,
			   caption='Point estimate and patient bootstrap 95% CI (2,000 resamples) on the held-out test set. Threshold-dependent metrics at 0.5 on '
					   'the probabilities as trained (identical to NESTOR); raw = probabilities as trained, corrected = after post-hoc prior '
					   'correction to the training prevalence. ROC-AUC and PR-AUC are computed on raw probabilities; for ensembles whose '
					   'members have different effective prevalences the correction can slightly change them (corrected values in this table). '
					   'Primary criterion: top1; one-SE rule v1 = fewest features, v2 = classifier complexity then features (sensitivity analysis). '
					   'For Perceptron members, calibrated with sigmoid calibration within the training set, probabilities are on the '
					   'training-prevalence scale; at the '
					   'pre-specified threshold of 0.5, the one-SE models of NSCLC EGFR and NSCLC KRAS predict no positive case '
					   '(sensitivity 0, balanced accuracy 0.500). Confidence intervals of the calibration intercept (and of the calibration '
					   'slope) are unstable in tasks with few test events (Glioma IDH1, NSCLC EGFR, and NSCLC KRAS) and should not be interpreted.')
	out = [t3]
	b = need(cfg, 'tableS3b_clinical_reference', optional=True)
	if b is not None:
		names = {'clinical': 'Clinical (logistic, challenge covariates)', 'radiomics_top1': 'Radiomics (NESTOR top1)',
				 'radiomics_top1 - clinical': 'Difference: radiomics - clinical'}
		mods = [k for k in names if k in set(b['model'])]
		tb, fb = pd.DataFrame({'Model': [names[k] for k in mods]}), {}
		for met, lab in [('roc_auc', 'ROC-AUC'), ('pr_auc', 'PR-AUC (average precision)'), ('brier_score', 'Brier score')]:
			sub = b[b['metric'] == met].set_index('model')
			ci_cols(tb, lab, [tuple(sub.loc[k, ['estimate', 'ci_lower_95', 'ci_upper_95']]) if k in sub.index else (np.nan,) * 3 for k in mods], D3, fb)
			tb[lab + ' bootstrap p'] = [sub.loc[k, 'bootstrap_p'] if k in sub.index else np.nan for k in mods]
			fb[lab + ' bootstrap p'] = P_FMT
		ev = b.loc[b['model'] == 'clinical', ['n_patients', 'n_events']].iloc[0]
		out.append(Sheet('S3b', 'Supplementary Table S3b. RADCURE 2-year death: radiomics versus the clinical reference model', tb, formats=fb,
						 caption=f'Held-out test set: {int(ev["n_patients"])} patients, {int(ev["n_events"])} deaths within 2 years. Clinical model: '
								 'logistic regression on the covariates of the RADCURE challenge baseline (age, sex, T and N stage grouped, HPV status; '
								 'missing values as their own category), fitted on the same training patients used by NESTOR. Radiomics: top1 ensemble, '
								 'probabilities after prior correction for the Brier score. Patient bootstrap 95% CI (2,000 resamples); the difference '
								 'uses the same resamples for both models (paired), two-sided bootstrap p. The CIs come from this bootstrap, paired with '
								 'the clinical model, so they can differ slightly from those of Table S3; the point estimates of ROC-AUC and Brier score '
								 'coincide with Table S3. PR-AUC is here the average precision, whereas Table S3 reports the area under the '
								 'precision-recall curve (trapezoidal rule), hence the small difference in the radiomics point estimate.'))
	return out


def s4(cfg):

	acc = need(cfg, 'tableS4_accounting')
	acc = acc[acc['task'] != 'environment'].reset_index(drop=True)
	ta = pd.DataFrame({'Dataset': acc['short_name'], 'Training (n)': acc['n_train'], 'Test (n)': acc['n_test'],
					   'Unique patients (training)': acc['n_train_unique'], 'Unique patients (test)': acc['n_test_unique'],
					   'Train/test overlap': acc['train_test_overlap'], 'Excluded (n)': acc['n_dropped'],
					   'Exclusion reason': [ts.readable_reasons(r) if int(n) else '' for n, r in zip(acc['n_dropped'], acc['dropped_reasons'])],
					   'Identical feature rows (training)': acc['train_rows_identical_features'],
					   'Identical feature rows (test)': acc['test_rows_identical_features'],
					   'Test rows identical to a training row': acc['test_rows_identical_to_train']})
	note = ts.shared_note(cfg)
	tb = pd.DataFrame({'Dataset': acc['short_name'], 'Features after prefilter': acc['features_after_prefilter'],
					   'Removed by prefilter': acc['features_removed_by_prefilter'], 'Pipelines declared': acc['pipelines_declared'],
					   'Completed': acc['pipelines_completed'], 'Failed': acc['pipelines_failed'],
					   'top1': acc['n_top1'], 'top5': acc['n_top5'], 'top10': acc['n_top10'], 'One-SE band': acc['n_one-se-band'],
					   'Wall-clock (h)': pd.to_numeric(acc['wall_clock_hours'], errors='coerce')})
	hours = {(i, 'Wall-clock (h)'): (D2 if v < 1 else '0.0') for i, v in enumerate(tb['Wall-clock (h)']) if pd.notna(v)}
	return [Sheet('S4a', 'Supplementary Table S4a. Patients analyzed and data audit', ta,
				  formats={c: D0 for c in ta.columns if c not in ('Dataset', 'Exclusion reason')},
				  caption='Patients actually analyzed by NESTOR (after the exclusions listed). Unique patients: distinct identifiers; '
						  'train/test overlap: identifiers present in both sets. Identical feature rows: patients whose radiomic feature '
						  'vector (all features of the input file, before the prefilter, values to 1e-10) equals that of another patient of the '
						  'same set, and test patients whose vector equals that of a training patient (a duplicated scan across the split).'
						  + (' Note. ' + note if note else '')),
			Sheet('S4b', 'Supplementary Table S4b. Computational accounting', tb,
				  formats={c: D0 for c in tb.columns if c not in ('Dataset', 'Wall-clock (h)')}, cell_formats=hours,
				  caption='Pipelines per task = transformations x samplers x feature-selection methods x classifiers; failed = no hyperparameter '
						  'configuration produced a score on every inner fold (e.g. feature selection or sampler not applicable on a fold). '
						  'Size of each selection in pipelines. Wall-clock time with 20 threads.')]


def s5(cfg):

	f = need(cfg, 'tableS5_top_features')
	t = pd.DataFrame({'Dataset': f['short_name'], 'Rank': f['rank'], 'Feature': f['feature'], 'Image type': f['image_type'],
					  'Class': f['feature_class'], 'Members selecting it': f['n_members'], 'Members (top1)': f['n_members_total'],
					  'Recurrence': f['recurrence']})
	return [Sheet('S5', 'Supplementary Table S5. Most recurrent radiomic features in the top1 ensembles', t,
				  formats={'Rank': D0, 'Members selecting it': D0, 'Members (top1)': D0, 'Recurrence': D2},
				  caption='For each task, the 10 features selected by the largest share of the top1 pipelines (recurrence = members selecting the '
						  'feature / members). Image type and class parsed from the PyRadiomics feature name.')]


def s6(cfg):

	m6 = need(cfg, 'tableS6_metric_sensitivity', optional=True)
	if m6 is None:
		return []
	order = need(cfg, 'tableS1_datasets')['Dataset'].tolist()
	m6['o'] = m6['short_name'].map({n: i for i, n in enumerate(order)})
	m6['c'] = m6['criterion'].map({'top1': 0, 'top5': 1, 'top10': 2})
	m6 = m6.sort_values(['o', 'c']).reset_index(drop=True)
	t, f = pd.DataFrame({'Dataset': m6['short_name'], 'Criterion': m6['criterion']}), {}
	t['AUC, selected by BA'], t['AUC, selected by AUC'] = m6['auc_sel_ba'], m6['auc_sel_auc']
	ci_cols(t, 'Δ AUC', list(zip(m6['d_auc'], m6['d_auc_lo'], m6['d_auc_hi'])), SIGNED3, f)
	t['Δ AUC bootstrap p'] = m6['d_auc_p']
	t['BA, selected by BA'], t['BA, selected by AUC'] = m6['ba_sel_ba'], m6['ba_sel_auc']
	ci_cols(t, 'Δ BA', list(zip(m6['d_ba'], m6['d_ba_lo'], m6['d_ba_hi'])), SIGNED3, f)
	t['Δ BA bootstrap p'] = m6['d_ba_p']
	t['Members in common'], t['Members selected by BA'], t['Members selected by AUC'] = m6['n_common'], m6['n_members_ba'], m6['n_members_auc']
	t['Jaccard'], t['Spearman ρ inner ranks'] = m6['jaccard'], m6['spearman_inner']
	f.update({c: D3 for c in ['AUC, selected by BA', 'AUC, selected by AUC', 'BA, selected by BA', 'BA, selected by AUC']})
	f.update({'Δ AUC bootstrap p': P_FMT, 'Δ BA bootstrap p': P_FMT, 'Jaccard': D2, 'Spearman ρ inner ranks': D2,
			  'Members in common': D0, 'Members selected by BA': D0, 'Members selected by AUC': D0})
	return [Sheet('S6', 'Supplementary Table S6. Sensitivity to the inner selection metric', t, formats=f,
				  caption='Same battery run twice with a different inner-CV metric (used for feature selection, hyperparameter tuning and the inner score '
						  'that defines the ensembles): balanced accuracy (BA, primary) or ROC-AUC; everything else identical. Held-out metrics of '
						  'the ensembles (BA at threshold 0.5); Δ = selected by AUC minus selected by BA, patient bootstrap 95% CI with the same '
						  'resamples for both (2,000), two-sided bootstrap p. Spearman ρ between the inner-CV scores of all pipelines in the two runs '
						  '(training data only).')]


def split_n(s):

	'''"80 / 34" -> (80, 34).'''

	a, b = str(s).split('/')
	return int(a), int(b)


def s7(cfg):

	out = []
	t7 = need(cfg, 'tableS7_autoradiomics_worc', optional=True)
	if t7 is not None:
		t7 = t7.astype(str)
		t, f = pd.DataFrame({'Dataset': t7['Dataset']}), {}
		n = [split_n(v) for v in t7['NESTOR top1: n train / test']]
		t['NESTOR top1: training (n)'], t['NESTOR top1: test (n)'] = [a for a, _ in n], [b for _, b in n]
		ci_cols(t, 'NESTOR top1: test AUC', [parse_ci(v) for v in t7['NESTOR top1: test AUC [95% CI]']], D2, f)
		n = [split_n(v) for v in t7['AutoRadiomics: n train / test']]
		t['AutoRadiomics: training (n)'], t['AutoRadiomics: test (n)'] = [a for a, _ in n], [b for _, b in n]
		ci_cols(t, 'AutoRadiomics: test AUC', [parse_ci(v) for v in t7['AutoRadiomics: test AUC [95% CI]']], D2, f)
		cv = [tuple(float(x) for x in v.split('±')) for v in t7['AutoRadiomics: 5-fold CV AUC']]
		t['AutoRadiomics: 5-fold CV AUC (mean)'], t['AutoRadiomics: 5-fold CV AUC (SD)'] = [a for a, _ in cv], [b for _, b in cv]
		t['WORC (original) AUC'] = pd.to_numeric(t7['WORC (original)'], errors='coerce')
		f.update({c: D0 for c in t.columns if c.endswith('(n)')})
		f.update({'AutoRadiomics: 5-fold CV AUC (mean)': D2, 'AutoRadiomics: 5-fold CV AUC (SD)': D2, 'WORC (original) AUC': D2})
		out.append(Sheet('S7', 'Supplementary Table S7. WORC datasets: this study versus AutoRadiomics and WORC (descriptive)', t, formats=f,
						 caption='Same patients, different splits: this study uses its fixed 70/30 split; AutoRadiomics (Woźnicki et al., Front Radiol '
								 '2022, Tables 1-2) an 80/20 split with 5-fold cross-validation on the training part; WORC (Starmans et al.) as quoted '
								 'by AutoRadiomics. Test AUC with bootstrap 95% CI. The test sets are not the same patients: the values are placed side '
								 'by side, not compared statistically.'))
	t7b = need(cfg, 'tableS7b_radcure_challenge', optional=True)
	if t7b is not None:
		t7b = t7b.fillna('').astype(str)
		def ns(v, binary):
			m = re.match(r'^\s*(\d+)\s*(?:\(binary:\s*(\d+)\))?', v)
			return int(m.group(2) if binary and m.group(2) else m.group(1))
		t, f = pd.DataFrame({'Model': t7b['Model']}), {}
		auc = [parse_ci(v) if v and v != 'not computed' else (np.nan,) * 3 for v in t7b['AUROC 2-year death [95% CI]']]
		t['AUROC: test patients (n)'] = [ns(v, True) if not np.isnan(a[0]) else np.nan for v, a in zip(t7b['Test patients'], auc)]
		ci_cols(t, 'AUROC 2-year death', auc, D3, f)
		t['C-index: test patients (n)'] = [ns(v, False) for v in t7b['Test patients']]
		ci_cols(t, 'C-index', [parse_ci(v) for v in t7b['C-index [95% CI]']], D3, f)
		t['Source'] = t7b['Source']
		f.update({'AUROC: test patients (n)': D0, 'C-index: test patients (n)': D0})
		out.append(Sheet('S7b', 'Supplementary Table S7b. RADCURE: this study versus the RADCURE challenge (descriptive)', t, formats=f,
						 caption='Challenge values from Kazmierski et al. (Cancer Res Commun 2023, doi:10.1158/2767-9764.CRC-22-0152; temporal test set, '
								 'n = 750, diagnosed 2016-2018). Submissions: Table 1 of the published article (best: rank 1; best imaging-only: rank 9, '
								 'two-stream 3D DenseNet without EMR features; best engineered-radiomics-only: rank 12). Baselines (clinical, radiomics, '
								 'volume): plotted only in Figure 2 of the published article; values from the results table of Figure 5e of the arXiv '
								 'preprint (arXiv:2101.11935). This study uses the same temporal test set, restricted to the patients with radiomic '
								 'features (survival, n = 715); for the binary 2-year endpoint the patients censored before 2 years are excluded '
								 '(n = 570), so the AUROC is not computed on the same patients as in the challenge, while the C-index (Harrell) is '
								 'nearly comparable. Clinical reference model: the challenge baseline-clinical covariates (age, sex, T, N, HPV), fitted on '
								 'our training set only. A combined clinical + radiomic model was fitted for the survival endpoint only (no AUROC).'))
	return out


# ---------------------------------------------------------------- writer

def write(sheets, path):

	from openpyxl import Workbook
	from openpyxl.styles import Alignment, Font, PatternFill
	from openpyxl.utils import get_column_letter

	wb = Workbook()
	ix = wb.active
	ix.title = 'Index'
	ix.append(['sheet', 'description'])
	for c in ix[1]:
		c.font = Font(bold=True)
	for s in sheets:
		ix.append([s.sid, s.title])
	ix.column_dimensions['A'].width, ix.column_dimensions['B'].width = 10, 110
	ix.freeze_panes = 'A2'

	head_fill = PatternFill('solid', fgColor='DCE9F5')
	for s in sheets:
		ws = wb.create_sheet(s.sid)
		df = s.df.reset_index(drop=True)
		ncol = len(df.columns)
		widths = []
		for j, col in enumerate(df.columns, 1):
			vals = df[col]
			if col in s.widths:
				w = s.widths[col]
			elif pd.api.types.is_numeric_dtype(vals):
				w = max(9, min(18, max(len(x) for x in col.split()) + 3, len(col) * 0.55 + 2 if len(col) > 12 else len(col) + 3))
			else:
				w = max(10, min(60, int(vals.astype(str).str.len().max()) + 2))
			widths.append(w)
			ws.column_dimensions[get_column_letter(j)].width = w
		# row 1: title + notes in one wrapped cell across the table
		text = s.title + ('\n' + s.caption if s.caption else '')
		ws.cell(row=1, column=1, value=text).alignment = Alignment(wrap_text=True, vertical='top')
		ws.cell(row=1, column=1).font = Font(bold=False)
		# merge over the first columns up to ~130 characters, so the caption is readable without scrolling
		span, tot = 0, 0.0
		for w in widths:
			if span and tot + w > 130:
				break
			span, tot = span + 1, tot + w
		if span > 1:
			ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=span)
		chars_per_line = max(40, tot * 1.05)
		n_lines = 1 + (int(np.ceil(len(s.caption) / chars_per_line)) + 1 if s.caption else 0)
		ws.row_dimensions[1].height = min(409, 15 * n_lines + 6)
		# row 2: header
		for j, col in enumerate(df.columns, 1):
			c = ws.cell(row=2, column=j, value=col)
			c.font, c.fill = Font(bold=True), head_fill
			c.alignment = Alignment(wrap_text=True, vertical='center')
		ws.row_dimensions[2].height = 15 * max(1, int(np.ceil(max(len(c) / max(w, 1) for c, w in zip(df.columns, widths)))))
		# data from row 3, numbers as numbers
		for i, row in enumerate(df.itertuples(index=False)):
			for j, (col, v) in enumerate(zip(df.columns, row), 1):
				if isinstance(v, (float, np.floating)) and np.isnan(v):
					v = None
				elif isinstance(v, np.integer):
					v = int(v)
				elif isinstance(v, np.floating):
					v = float(v)
				fmt = s.cell_formats.get((i, col), s.formats.get(col))
				if isinstance(v, float) and DECIMALS.get(fmt) is not None:
					v = round(v, DECIMALS[fmt])
				c = ws.cell(row=i + 3, column=j, value=v)
				if fmt and v is not None and not isinstance(v, str):
					c.number_format = fmt
				if isinstance(v, str) and len(v) > 60:
					c.alignment = Alignment(wrap_text=True, vertical='top')
		ws.freeze_panes = 'A3'
	wb.save(path)


def main():

	cfg = fc.load_config(fc.config_arg())
	sheets = s1(cfg) + s2(cfg) + s3(cfg) + s4(cfg) + s5(cfg) + s6(cfg) + s7(cfg)
	for s in sheets:   # the captions refer to the tables in this file only
		for bad in ('TSV', 'tsv', ' version'):
			if bad in s.caption:
				sys.exit(f'ERROR: caption of {s.sid} contains "{bad}"')
	path = os.path.join(cfg['out'], OUT_NAME)
	write(sheets, path)
	print(f'wrote {path} ({len(sheets)} tables: {", ".join(s.sid for s in sheets)})')


if __name__ == '__main__':
	main()
