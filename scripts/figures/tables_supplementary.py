#!/usr/bin/env python3
"""
Supplementary Tables S1-S4 (S5 is written by figS6_feature_recurrence.py).

S1  Datasets (the full version of Figure 1b): tumor, imaging (modality, sequence), ROI, source,
    label class, label and positive class, training and test patients, positives and prevalence
    in each set.
S2  Search space. (a) Every value of the four pipeline steps, with the number of pipelines declared,
    completed and failed (summed over the 12 tasks) and the failure reasons; (b) hyperparameter grids
    of the classifiers (parameters JSON, if "parameters_json" is set); (c) run settings, read from
    the NESTOR log of the first task (CV scheme, search, FS grids, selection criteria, one-SE rule).
S3  All held-out metrics, per task and criterion: raw (as NESTOR reports them) and, for the
    probabilistic metrics, after prior correction; point estimate [patient bootstrap 95% CI].
S3b Clinical reference for the binary RADCURE task (2-year death): logistic model on the challenge
    covariates versus the radiomic top1 ensemble, same test patients, paired bootstrap
    (output of scripts/radcure_binary_clinical.py, config key "binary_clinical"; skipped if absent).
S4  Computational accounting per task: patients actually analyzed (training from
    <prior_correction>/tasks.tsv, test from the held-out predictions of the run, as in S1),
    data audit (from data_audit.py, run it first: unique identifiers, training/test overlap, patients
    excluded by NESTOR and why, identical feature rows within training, within test and test vs
    training; patients shared between tasks as a note), features before/after the label-free
    prefilter, pipelines declared/completed/failed, size of each selection, wall-clock hours
    (battery summary files). The .xlsx has readable headers and the note below the table.

Usage: python tables_supplementary.py -c figures_config.json
"""

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

import figcommon as fc

CRITERIA = ['top1', 'top5', 'top10', 'one-se-v1', 'one-se']
METRIC_ORDER = ['roc_auc', 'pr_auc', 'balanced_accuracy', 'sensitivity', 'specificity', 'PPV', 'NPV', 'F1', 'accuracy',
				'brier_score', 'log_loss', 'calibration_intercept', 'calibration_slope']
LOG_KEYS = ('Search space', 'Outer CV', 'Inner CV', 'Inner search', 'Feature selection grids', 'Consensus voters',
			'Selection criteria', 'one-se:', 'Spearman', 'Fixed external validation')


def nestor_log(outdir):

	'''<task>/results/<run>.log next to the output folder, if present.'''

	f = outdir.rstrip('/') + '.log'
	return f if os.path.exists(f) else None


def table_datasets(cfg, t):

	pc = pd.read_csv(os.path.join(cfg['prior_correction'], 'tasks.tsv'), sep='\t').set_index('task')
	rows = []
	for _, r in t.iterrows():
		try:
			_, y = fc.test_labels(r['outdir'])
			n_test, pos_test = len(y), int(y.sum())
		except (OSError, ValueError):
			n_test, pos_test = r.get('n_test_meta', np.nan), np.nan
		neg_tr, pos_tr = (pc.loc[r['task'], ['n_train_neg', 'n_train_pos']] if r['task'] in pc.index else (np.nan, np.nan))
		n_train = neg_tr + pos_tr
		g = lambda k: r.get(k, '') if pd.notna(r.get(k, '')) else ''
		rows.append({'Dataset': r['short_name'], 'Task (run name)': r['task'], 'Tumor': g('tumor'),
					 'Imaging': g('modality') + ('' if g('sequence') in ('', g('modality')) else f" {g('sequence')}"),
					 'ROI': g('roi'), 'Source': g('source'), 'Cohort': g('cohort'), 'Label class': g('label_class'), 'Label': g('endpoint'),
					 'Positive class': g('positive_class'),
					 'Training (n)': int(n_train) if pd.notna(n_train) else '', 'Training positives': int(pos_tr) if pd.notna(pos_tr) else '',
					 'Training prevalence (%)': round(100 * pos_tr / n_train, 1) if pd.notna(n_train) and n_train else '',
					 'Test (n)': n_test, 'Test positives': pos_test,
					 'Test prevalence (%)': round(100 * pos_test / n_test, 1) if pd.notna(pos_test) and n_test else ''})
	d = pd.DataFrame(rows)
	return d.sort_values('Training (n)', ascending=False, key=lambda c: pd.to_numeric(c, errors='coerce')).reset_index(drop=True)


def table_s1(cfg, t):

	ss, fails = [], []
	for _, r in t.iterrows():
		f = os.path.join(r['outdir'], 'search_space_effective.tsv')
		if os.path.exists(f):
			ss.append(pd.read_csv(f, sep='\t').assign(task=r['task']))
		f = os.path.join(r['outdir'], 'failures.tsv')
		if os.path.exists(f):
			fails.append(pd.read_csv(f, sep='\t').assign(task=r['task']))
	ss = pd.concat(ss)
	a = ss.groupby(['axis', 'value'], sort=False)[['n_declared', 'n_completed', 'n_failed']].sum().reset_index()
	if fails:
		fl = pd.concat(fails)
		reasons = {}
		for axis, col in (('transformation', 'transformation'), ('sampling', 'sampling'), ('FS', 'FS'), ('ML', 'ML')):
			for v, g in fl.groupby(col):
				reasons[(axis, v)] = '; '.join(f'{k} {n}' for k, n in g['reason'].value_counts().items())
		a['failure_reasons'] = [reasons.get((x, v), '') for x, v in zip(a['axis'], a['value'])]
	a['tasks'] = len(t)
	a.insert(0, 'part', 'a: pipeline steps')

	b = []
	pj = cfg.get('parameters_json')
	if pj and os.path.exists(pj):
		with open(pj) as f:
			params = json.load(f)
		for clf, grid in params.items():
			grids = grid if isinstance(grid, list) else [grid]
			for gi, g in enumerate(grids):
				for k, v in g.items():
					b.append({'part': 'b: classifier hyperparameters', 'axis': clf.replace('parameters_', ''),
							  'value': k.split('__')[-1], 'grid': json.dumps(v) if not isinstance(v, str) else v,
							  'sub_grid': gi + 1 if len(grids) > 1 else ''})
	else:
		print('note: "parameters_json" not set - Table S1b (hyperparameter grids) skipped')

	c = []
	log = nestor_log(t['outdir'].iloc[0])
	if log:
		with open(log, errors='replace') as f:
			for line in f:
				msg = re.sub(r'^\[[^\]]*\]\[[^\]]*\]\s*', '', line.strip())
				msg = re.sub(r'^\d{4}-\d\d-\d\d\S*\s+\S+\s+(\[\w+\]\s*)?', '', msg)
				if msg.startswith(('Outer fold', 'Criterion')) or 'AUC =' in msg:
					continue
				if any(k in msg for k in LOG_KEYS):
					c.append({'part': 'c: run settings (from the NESTOR log)', 'axis': '', 'value': msg})
		c = list({x['value']: x for x in c}.values())
	else:
		print(f'note: NESTOR log not found next to {t["outdir"].iloc[0]} - Table S1c skipped')

	return pd.concat([a, pd.DataFrame(b), pd.DataFrame(c)], ignore_index=True)


def table_s2(cfg, t):

	m = pd.read_csv(os.path.join(cfg['prior_correction'], 'recalibration_metrics.tsv'), sep='\t')
	m = m[m['version'].isin(['raw', 'corrected'])]
	m['value'] = [fc.fmt_ci(p, l, h) for p, l, h in zip(m['point_estimate'], m['ci_lower_95'], m['ci_upper_95'])]
	w = m.pivot_table(index=['task', 'criterion', 'metric'], columns='version', values='value', aggfunc='first').reset_index()
	w.columns.name = None
	w = w.rename(columns={'raw': 'raw [95% CI]', 'corrected': 'prior-corrected [95% CI]'})
	w['prior-corrected [95% CI]'] = w.get('prior-corrected [95% CI]', pd.Series(dtype=str)).fillna('')
	names = t.set_index('task')['short_name']
	w.insert(1, 'short_name', w['task'].map(names))
	w['criterion'] = pd.Categorical(w['criterion'], [c for c in CRITERIA if c in set(w['criterion'])] +
									sorted(set(w['criterion']) - set(CRITERIA)), ordered=True)
	w['metric'] = pd.Categorical(w['metric'], [x for x in METRIC_ORDER if x in set(w['metric'])] +
								 sorted(set(w['metric']) - set(METRIC_ORDER)), ordered=True)
	return w.sort_values(['short_name', 'criterion', 'metric']).reset_index(drop=True)


AUDIT_COLUMNS = ['n_train_unique', 'n_test_unique', 'train_test_overlap', 'n_dropped', 'dropped_reasons',
				 'train_rows_identical_features', 'test_rows_identical_features', 'test_rows_identical_to_train']

S4_HEADERS = {'task': 'Task (run name)', 'short_name': 'Dataset', 'n_train': 'Training (n)', 'n_test': 'Test (n)',
			  'n_train_unique': 'Unique patients (training)', 'n_test_unique': 'Unique patients (test)',
			  'train_test_overlap': 'Train/test overlap', 'n_dropped': 'Excluded (n)', 'dropped_reasons': 'Excluded (reason)',
			  'train_rows_identical_features': 'Identical feature rows (training)',
			  'test_rows_identical_features': 'Identical feature rows (test)',
			  'test_rows_identical_to_train': 'Test rows identical to a training row',
			  'features_after_prefilter': 'Features after prefilter', 'features_removed_by_prefilter': 'Removed by prefilter',
			  'pipelines_declared': 'Pipelines declared', 'pipelines_completed': 'Pipelines completed', 'pipelines_failed': 'Pipelines failed',
			  'n_top1': 'top1 (pipelines)', 'n_top5': 'top5 (pipelines)', 'n_top10': 'top10 (pipelines)', 'n_one-se-band': 'One-SE band (pipelines)',
			  'wall_clock_hours': 'Wall-clock (h)'}


def readable_reasons(text):

	'''"training/missing_label: 13" -> "training: missing label (13)"; "none" -> "none".'''

	if not isinstance(text, str) or text.strip() in ('', 'none'):
		return 'none'
	out = []
	for part in text.split(';'):
		m = re.match(r'\s*(\w+)/(\w+):\s*(\d+)', part)
		out.append(f'{m.group(1)}: {m.group(2).replace("_", " ")} ({m.group(3)})' if m else part.strip())
	return '; '.join(out)


def shared_note(cfg):

	'''Note on the patients shared between tasks, from data_audit_shared.tsv (None if no sharing).'''

	s = pd.read_csv(os.path.join(cfg['out'], 'data_audit_shared.tsv'), sep='\t')
	if s.empty:
		return None
	parts = [f"{r['task_a']} / {r['task_b']}: {int(r['n_shared'])} patients shared, {int(r['train_both'])} in training and "
			 f"{int(r['test_both'])} in test for both tasks, {int(r['train_a_test_b'])} in training for {r['task_a']} and in test for "
			 f"{r['task_b']}, {int(r['test_a_train_b'])} the other way round" for _, r in s.iterrows()]
	return ('Patients shared between tasks built on the same cohort: ' + '; '.join(parts) + '. Every task is modeled on its own, '
			'so a patient in training for one task and in test for the other does not leak information between tasks.')


def write_s4_xlsx(cfg, d):

	'''Table S4 as .xlsx with readable headers and the note on shared patients below the table.'''

	try:
		import openpyxl  # noqa: F401
	except ImportError:
		return
	x = d.copy()
	x['dropped_reasons'] = x['dropped_reasons'].map(readable_reasons)
	x = x.rename(columns=S4_HEADERS)
	note = shared_note(cfg)
	path = os.path.join(cfg['out'], 'tableS4_accounting.xlsx')
	with pd.ExcelWriter(path, engine='openpyxl') as w:
		x.to_excel(w, index=False, sheet_name='Table S4')
		if note:
			ws = w.sheets['Table S4']
			ws.cell(row=len(x) + 3, column=1, value='Note. ' + note)
	print(f'wrote {path} (readable headers, note on shared patients)')


def table_s3(cfg, t):

	t = fc.add_run_counts(cfg, t)   # patients analyzed by the run (task.csv may include patients NESTOR dropped)
	hours = {}
	for f in [cfg['battery']] + cfg.get('runtime_files', []):
		b = pd.read_csv(f, sep='\t')
		if 'hours' in b.columns:
			for _, r in b.iterrows():
				if str(r.get('outdir', '')).rstrip('/') in set(t['outdir'].str.rstrip('/')):
					hours[r['task']] = r['hours']

	rows = []
	for _, r in t.iterrows():
		o = r['outdir']
		tf = os.path.join(o, 'train.filtered.tsv')
		n_after = len(pd.read_csv(tf, sep='\t', nrows=0).columns) - 2 if os.path.exists(tf) else np.nan  # minus ptid, label
		rem = os.path.join(o, 'removed.spearman.txt')
		n_removed = sum(1 for line in open(rem) if line.strip()) if os.path.exists(rem) else np.nan
		f = os.path.join(o, 'search_space_effective.tsv')
		if os.path.exists(f):
			ss = pd.read_csv(f, sep='\t')
			decl = int(ss.loc[ss['axis'] == ss['axis'].iloc[0], 'n_declared'].sum())
		else:
			decl = np.nan
		pool = pd.read_csv(os.path.join(o, 'candidate_pool.tsv'), sep='\t', usecols=['label'])
		fails = os.path.join(o, 'failures.tsv')
		nf = len(pd.read_csv(fails, sep='\t')) if os.path.exists(fails) else 0
		n_tr = r.get('n_train_run', np.nan)
		row = {'task': r['task'], 'short_name': r['short_name'],
			   'n_train': int(n_tr) if pd.notna(n_tr) else r.get('n_train', np.nan),
			   'n_test': int(r['n_test_run']),
			   'features_after_prefilter': n_after,
			   'features_removed_by_prefilter': n_removed,
			   'pipelines_declared': decl, 'pipelines_completed': len(pool), 'pipelines_failed': nf}
		for crit in ('top1', 'top5', 'top10', 'one-se-band'):
			f = os.path.join(o, f'ensemble_export.{crit}.tsv')
			row[f'n_{crit}'] = len(pd.read_csv(f, sep='\t', usecols=['label'])) if os.path.exists(f) else np.nan
		row['wall_clock_hours'] = hours.get(r['task'], np.nan)
		rows.append(row)
	d = pd.DataFrame(rows)

	# data audit (data_audit.py): same patients, so the counts must agree
	f = os.path.join(cfg['out'], 'data_audit_tasks.tsv')
	if not os.path.exists(f):
		sys.exit(f'ERROR: {f} not found - run data_audit.py first')
	au = pd.read_csv(f, sep='\t').set_index('task')
	if not set(AUDIT_COLUMNS) <= set(au.columns):
		sys.exit(f'ERROR: {f} lacks {sorted(set(AUDIT_COLUMNS) - set(au.columns))} - rerun data_audit.py')
	for _, r in d.iterrows():
		a = au.loc[r['short_name']]
		if (int(a['n_train']), int(a['n_test'])) != (int(r['n_train']), int(r['n_test'])):
			sys.exit(f"ERROR: {r['short_name']}: data audit {int(a['n_train'])}/{int(a['n_test'])} vs run {int(r['n_train'])}/{int(r['n_test'])}")
	d = d.join(au[AUDIT_COLUMNS], on='short_name')
	first = ['task', 'short_name', 'n_train', 'n_test'] + AUDIT_COLUMNS
	d = d[first + [c for c in d.columns if c not in first]]
	return d


def table_s3b(cfg):

	'''Clinical vs radiomic top1 on the binary RADCURE task, or None if "binary_clinical" is not set.'''

	d = cfg.get('binary_clinical')
	if not d or not os.path.exists(os.path.join(d, 'binary_clinical_metrics.tsv')):
		print('note: "binary_clinical" not set or not found - Table S3b skipped')
		return None
	m = pd.read_csv(os.path.join(d, 'binary_clinical_metrics.tsv'), sep='\t')
	c = pd.read_csv(os.path.join(d, 'binary_clinical_comparison.tsv'), sep='\t')
	rows = []
	for _, r in m.iterrows():
		rows.append({'model': r['model'], 'metric': r['metric'], 'estimate': r['point_estimate'], 'ci_lower_95': r['ci_lower_95'],
					 'ci_upper_95': r['ci_upper_95'], 'bootstrap_p': np.nan, 'n_patients': r['n_patients'], 'n_events': r['n_events']})
	for _, r in c.iterrows():
		rows.append({'model': f"{r['model']} - {r['reference']}", 'metric': r['metric'], 'estimate': r['difference'],
					 'ci_lower_95': r['ci_lower_95'], 'ci_upper_95': r['ci_upper_95'], 'bootstrap_p': r['bootstrap_p'],
					 'n_patients': r['n_patients'], 'n_events': np.nan})
	return pd.DataFrame(rows)


def main():

	cfg = fc.load_config(fc.config_arg())
	t = fc.tasks(cfg)
	fc.save_table(cfg, 'tableS1_datasets', table_datasets(cfg, t))
	fc.save_table(cfg, 'tableS2_search_space', table_s1(cfg, t))
	fc.save_table(cfg, 'tableS3_metrics', table_s2(cfg, t))
	s3b = table_s3b(cfg)
	if s3b is not None:
		fc.save_table(cfg, 'tableS3b_clinical_reference', s3b)
	s4 = table_s3(cfg, t)
	fc.save_table(cfg, 'tableS4_accounting', s4)
	write_s4_xlsx(cfg, s4)


if __name__ == '__main__':
	main()
