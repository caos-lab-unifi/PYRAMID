#!/usr/bin/env python3
"""
Clinical covariates of the RADCURE challenge "baseline-clinical" model (Kazmierski et al., Cancer Res
Commun 2023; github.com/bhklab/uhn-radcure-challenge): age, sex, T stage, N stage, HPV status.
As in the challenge, a missing categorical value becomes its own category ("missing") instead of
dropping the patient; Age stays numeric (patients without age are reported, not imputed).
T and N are grouped into their main categories (T1a/T1b -> T1, T4a/T4b -> T4, N2a-c -> N2,
N3a/b -> N3; Tis/T0/TX -> T0/Tis/TX), so that no level is sparse or present only in the test set.

Writes <name>.challenge.tsv next to each input (ptid + the five covariates only) and prints the
levels of each covariate in training and test.

Usage: python make_clinical_challenge.py training.clinical.tsv validation.clinical.tsv
"""

import os
import sys

import pandas as pd

COLUMNS = ['Age', 'Sex', 'T', 'N', 'HPV']
CATEGORICAL = ['Sex', 'T', 'N', 'HPV']


def group_t(v):

	v = str(v).strip()
	if v == 'missing':
		return v
	if v in ('Tis', 'T0', 'TX'):
		return 'T0/Tis/TX'
	return v[:2] if v[:2] in ('T1', 'T2', 'T3', 'T4') else v


def group_n(v):

	v = str(v).strip()
	return v[:2] if v[:2] in ('N0', 'N1', 'N2', 'N3') else v

out = {}
for path in sys.argv[1:]:
	d = pd.read_csv(path, sep='\t')
	miss = [c for c in ['ptid'] + COLUMNS if c not in d.columns]
	if miss:
		sys.exit(f'ERROR: {path}: missing column(s) {miss}')
	d = d[['ptid'] + COLUMNS].copy()
	for c in CATEGORICAL:
		d[c] = d[c].astype('string').str.strip().replace('', pd.NA).fillna('missing')
	d['T'] = d['T'].map(group_t)
	d['N'] = d['N'].map(group_n)
	d['Age'] = pd.to_numeric(d['Age'], errors='coerce')
	dst = os.path.splitext(path)[0] + '.challenge.tsv'
	d.to_csv(dst, sep='\t', index=False)
	out[os.path.basename(path)] = d
	print(f'wrote {dst}: {len(d)} patients, Age missing in {int(d["Age"].isna().sum())}')

for c in CATEGORICAL:
	print(f'\n{c}:')
	print(pd.concat({k: v[c].value_counts() for k, v in out.items()}, axis=1).fillna(0).astype(int).to_string())
