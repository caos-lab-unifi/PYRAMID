#!/usr/bin/env python3
"""
Consistency check of the patient counts reported in the manuscript (run last, after the figures and tables).

For every task, the training and test patients must be the same in:
  - Table S1 (tableS1_datasets.tsv) and Table S4 (tableS4_accounting.tsv);
  - Figure 1b (fig1_design.source_data.tsv);
  - the data audit (data_audit_tasks.tsv, written by data_audit.py);
  - the run itself: <prior_correction>/tasks.tsv (training) and the held-out predictions (test);
  - the NESTOR log next to the output folder ("<set> set: ... N kept"), when present.
The dataset table (task_metadata, written by hand) is also compared and reported, without failing,
because it may legitimately include patients that NESTOR dropped (dropped_patients.tsv).

Exits with status 1 if any reported count differs from the run.

Usage: python check_counts.py -c figures_config.json
"""

import os
import re
import sys

import pandas as pd

import figcommon as fc


def kept_from_log(outdir):

	'''{'training': n, 'validation': n} from the NESTOR log ("... N kept"), or {} if absent.'''

	f = outdir.rstrip('/') + '.log'
	out = {}
	if os.path.exists(f):
		for line in open(f, errors='replace'):
			m = re.search(r'\]\s*(training|validation) set: \d+ row\(s\) read .*?, (\d+) kept', line)
			if m:
				out[m.group(1)] = int(m.group(2))
	return out


def read(cfg, name, key):

	f = os.path.join(cfg['out'], name)
	return pd.read_csv(f, sep='\t').set_index(key) if os.path.exists(f) else None


def main():

	cfg = fc.load_config(fc.config_arg())
	t = fc.add_run_counts(cfg, fc.tasks(cfg))
	s1 = read(cfg, 'tableS1_datasets.tsv', 'Task (run name)')
	s4 = read(cfg, 'tableS4_accounting.tsv', 'task')
	f1 = read(cfg, 'fig1_design.source_data.tsv', 'task')
	au = read(cfg, 'data_audit_tasks.tsv', 'task')     # indexed by short name

	rows, problems, notes = [], [], []
	for _, r in t.iterrows():
		task, short = r['task'], r['short_name']
		ref = {'train': int(r['n_train_run']), 'test': int(r['n_test_run'])}
		log = kept_from_log(r['outdir'])
		src = {
			'Table S1': (s1, task, 'Training (n)', 'Test (n)'),
			'Table S4': (s4, task, 'n_train', 'n_test'),
			'Fig 1b': (f1, task, 'n_train', 'n_test'),
			'data audit': (au, short, 'n_train', 'n_test'),
		}
		row = {'task': short, 'run train': ref['train'], 'run test': ref['test']}
		for name, (d, k, ctr, cte) in src.items():
			if d is None or k not in d.index:
				row[name] = 'missing'
				problems.append(f'{short}: {name} not found')
				continue
			v = (int(float(d.loc[k, ctr])), int(float(d.loc[k, cte])))
			row[name] = f'{v[0]}/{v[1]}'
			if v != (ref['train'], ref['test']):
				problems.append(f'{short}: {name} {v[0]}/{v[1]} vs run {ref["train"]}/{ref["test"]}')
		if log:
			v = (log.get('training'), log.get('validation'))
			row['NESTOR log'] = f'{v[0]}/{v[1]}'
			if v != (ref['train'], ref['test']):
				problems.append(f'{short}: NESTOR log {v[0]}/{v[1]} vs run {ref["train"]}/{ref["test"]}')
		else:
			row['NESTOR log'] = 'no log'
		meta = (r.get('n_train'), r.get('n_test_meta'))
		if all(pd.notna(x) for x in meta):
			meta = (int(meta[0]), int(meta[1]))
			row['task_metadata'] = f'{meta[0]}/{meta[1]}'
			if meta != (ref['train'], ref['test']):
				dp = os.path.join(r['outdir'], 'dropped_patients.tsv')
				nd = len(pd.read_csv(dp, sep='\t')) if os.path.exists(dp) else 0
				notes.append(f'{short}: task_metadata {meta[0]}/{meta[1]} vs run {ref["train"]}/{ref["test"]} '
							 f'({nd} patient(s) in dropped_patients.tsv)')
		rows.append(row)

	pd.set_option('display.width', 250)
	print(pd.DataFrame(rows).to_string(index=False))
	for n in notes:
		print('note:', n)
	if problems:
		print('\nCOUNT CHECK FAILED:')
		for p in problems:
			print('  ', p)
		sys.exit(1)
	print('\nCOUNT CHECK OK: training and test patients agree across Table S1, Table S4, Fig 1b, data audit and the runs')


if __name__ == '__main__':
	main()
