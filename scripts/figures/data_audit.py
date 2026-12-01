#!/usr/bin/env python3
"""
Data audit of the battery (no model is run; reads the NESTOR output folders only).

For every task of figures_config.json:
  - training / test patients actually used, unique identifiers, duplicated identifiers;
  - patients present in both training and test (must be 0);
  - patients dropped by NESTOR and why (dropped_patients.tsv);
  - identical feature vectors (a duplicated scan under two identifiers), on all the radiomic
    features of the input files as NESTOR loaded them (before the prefilter), for the patients
    actually used: within training, within test, and test rows identical to a training row (the
    case that matters for leakage). The input files are those named in the NESTOR log ("training
    set: ... read from <file>"), searched in the task folder (results/ excluded) and accepted only
    if their number of rows and of features matches the log; set "audit_inputs" in
    figures_config.json ({"task": {"training": path, "validation": path}}) if a file is not found
    or is ambiguous.
No patient identifier is written or printed.
Across tasks: patients shared by two tasks, and whether a patient is in training for one
task and in test for the other (expected for tasks built on the same cohort, e.g. NSCLC
EGFR/KRAS, glioma IDH1/MGMT; harmless because every task is modeled on its own, but it
must be declared).

Writes data_audit_tasks.tsv and data_audit_shared.tsv in the "out" folder and prints both.

Usage: python data_audit.py -c figures_config.json
"""

import os
import re
import sys
from itertools import combinations

import pandas as pd

import figcommon as fc


def ids_train(outdir):

	f = os.path.join(outdir, 'train.filtered.tsv')
	d = pd.read_csv(f, sep='\t')
	return d.iloc[:, 0].astype(str).tolist(), d.iloc[:, 1:-1]          # ptid, features (last column = label)


def log_inputs(outdir):

	'''From the NESTOR log: {'training'|'validation': (file name, rows read, rows kept)} and the number of features loaded.'''

	f = outdir.rstrip('/') + '.log'
	sets, nfeat = {}, None
	if os.path.exists(f):
		for line in open(f, errors='replace'):
			m = re.search(r'\]\s*(training|validation) set: (\d+) row\(s\) read from (\S+), (\d+) kept', line)
			if m:
				sets[m.group(1)] = (m.group(3), int(m.group(2)), int(m.group(4)))
			m = re.search(r'Loaded dataset: \d+ samples, (\d+) features', line)
			if m:
				nfeat = int(m.group(1))
	return sets, nfeat


def load_features(path):

	'''Radiomic features as NESTOR reads them (ptid index, numeric columns, no diagnostics / extraction_ID).'''

	d = pd.read_csv(path, sep='\t', index_col='ptid')
	d.index = d.index.astype(str)
	d = d.drop(columns=[c for c in d.columns if 'extraction_ID' in c or 'diagnostics' in c])
	return d.select_dtypes(include=['number'])


def find_input(cfg, task, outdir, which, name, n_read, nfeat):

	'''Path of the training/validation feature file of a run: from "audit_inputs" in the config, else the unique
	file with that name in the task folder whose rows and features match the NESTOR log.'''

	given = cfg.get('audit_inputs', {}).get(task, {}).get(which)
	if given:
		return given
	root = os.path.dirname(os.path.dirname(outdir.rstrip('/')))      # <task>/results/<run> -> <task>
	cands = []
	for dp, dirs, files in os.walk(root):
		dirs[:] = [x for x in dirs if x != 'results']
		if name in files:
			cands.append(os.path.join(dp, name))
	ok = []
	for c in cands:
		try:
			d = load_features(c)
		except Exception:
			continue
		if len(d) == n_read and (nfeat is None or d.shape[1] == nfeat):
			ok.append(c)
	if len(ok) != 1:
		sys.exit(f'ERROR {task}: {len(ok)} candidate {which} file(s) "{name}" under {root} matching the log '
				 f'({n_read} rows, {nfeat} features): {ok or cands}. Set "audit_inputs" in figures_config.json.')
	return ok[0]


def identical_rows(Xtr, Xte):

	'''(training rows identical to another training row, test rows identical to another test row,
	test rows identical to at least one training row), on the same columns, values rounded to 1e-10.'''

	cols = list(Xtr.columns)
	if set(cols) != set(Xte.columns):
		raise ValueError('training and test feature files have different columns')
	h = lambda X: pd.util.hash_pandas_object(X[cols].round(10), index=False)
	htr, hte = h(Xtr), h(Xte)
	return int(htr.duplicated(keep=False).sum()), int(hte.duplicated(keep=False).sum()), int(hte.isin(set(htr)).sum())


def main():

	cfg = fc.load_config(fc.config_arg())
	t = fc.tasks(cfg)
	pd.set_option('display.width', 250)
	pd.set_option('display.max_columns', 30)

	rows, sets = [], {}
	for _, r in t.iterrows():
		o = r['outdir']
		tr, _ = ids_train(o)
		te, _ = fc.test_labels(o)
		te = [str(x) for x in te]
		sets_log, nfeat = log_inputs(o)
		if set(sets_log) != {'training', 'validation'}:
			sys.exit(f'ERROR {r["task"]}: training/validation lines not found in {o.rstrip("/")}.log; '
					 'set "audit_inputs" in figures_config.json')
		Xs = {}
		for which, ids in (('training', tr), ('validation', te)):
			name, n_read, _ = sets_log[which]
			X = load_features(find_input(cfg, r['task'], o, which, name, n_read, nfeat))
			missing = set(ids) - set(X.index)
			if missing:
				sys.exit(f'ERROR {r["task"]}: {len(missing)} {which} patient(s) of the run not in the input file')
			Xs[which] = X.loc[ids]
		dup_tr, dup_te, dup_tt = identical_rows(Xs['training'], Xs['validation'])
		drop = pd.read_csv(os.path.join(o, 'dropped_patients.tsv'), sep='\t') if os.path.exists(os.path.join(o, 'dropped_patients.tsv')) else pd.DataFrame(columns=['set', 'ptid', 'reason'])
		reasons = '; '.join(f'{s}/{k}: {n}' for (s, k), n in drop.groupby(['set', 'reason']).size().items()) or 'none'
		rows.append({'task': r['short_name'], 'n_train': len(tr), 'n_train_unique': len(set(tr)),
					 'n_test': len(te), 'n_test_unique': len(set(te)), 'train_test_overlap': len(set(tr) & set(te)),
					 'n_dropped': len(drop), 'dropped_reasons': reasons,
					 'train_rows_identical_features': dup_tr, 'test_rows_identical_features': dup_te,
					 'test_rows_identical_to_train': dup_tt})
		sets[r['short_name']] = (set(tr), set(te))
	d = pd.DataFrame(rows)

	shared = []
	for a, b in combinations(sets, 2):
		(ta, ea), (tb, eb) = sets[a], sets[b]
		n = len((ta | ea) & (tb | eb))
		if n == 0:
			continue
		shared.append({'task_a': a, 'task_b': b, 'n_shared': n,
					   'train_both': len(ta & tb), 'test_both': len(ea & eb),
					   'train_a_test_b': len(ta & eb), 'test_a_train_b': len(ea & tb)})
	s = pd.DataFrame(shared, columns=['task_a', 'task_b', 'n_shared', 'train_both', 'test_both', 'train_a_test_b', 'test_a_train_b'])

	d.to_csv(os.path.join(cfg['out'], 'data_audit_tasks.tsv'), sep='\t', index=False)
	s.to_csv(os.path.join(cfg['out'], 'data_audit_shared.tsv'), sep='\t', index=False)
	print(d.to_string(index=False))
	print()
	print(s.to_string(index=False) if len(s) else 'no patient shared between tasks')
	bad = d[(d['train_test_overlap'] > 0) | (d['n_train'] != d['n_train_unique']) | (d['n_test'] != d['n_test_unique'])
			| (d['train_rows_identical_features'] > 0) | (d['test_rows_identical_features'] > 0) | (d['test_rows_identical_to_train'] > 0)]
	print('\nCHECK:', 'OK - no duplicated identifiers, no train/test overlap, no identical feature rows (training, test, test vs training)'
		  if bad.empty else f'PROBLEM in {", ".join(bad["task"])}')
	print(f'wrote {cfg["out"]}/data_audit_tasks.tsv, data_audit_shared.tsv')


if __name__ == '__main__':
	main()
