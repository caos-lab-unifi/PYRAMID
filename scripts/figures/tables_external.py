#!/usr/bin/env python3
"""
Supplementary Tables S7 and S7b - descriptive comparison with published results on the same data.

S7, WORC datasets: held-out ROC-AUC of the NESTOR top1 ensemble next to the values published by
AutoRadiomics (Woznicki et al., Front Radiol 2022; Table 2: fixed 80/20 split, 5-fold CV on the
training part, test AUC with bootstrap 95% CI) and the original WORC values those authors quote
(Starmans et al.). The splits differ (NESTOR: the fixed split of this study), so the numbers are
not paired and no test is made: the table only places the results next to each other.

S7b, RADCURE: our results next to the RADCURE challenge (Kazmierski et al.; temporal test set,
n = 750, diagnosed 2016-2018). Our test set is the same temporal test set, restricted to the
patients with radiomic features (survival, n = 715) and, for the binary 2-year endpoint, without
the patients censored before 2 years (n = 570): the binary AUCs are therefore not computed on the
same patients as the challenge, while the C-index is (nearly) comparable.

Published values are written below with their source; our values are read from the outputs:
<prior_correction>/recalibration_metrics.tsv (raw top1 metrics), <binary_clinical>/binary_clinical_metrics.tsv
(Table S3b), <out>/fig6_survival.source_data.tsv (run fig6_survival.py first)
and <nestor_surv>/tables/validation_metrics.tsv.

Writes tableS7_autoradiomics_worc.tsv/.xlsx and tableS7b_radcure_challenge.tsv/.xlsx.

Usage: python tables_external.py -c figures_config.json
"""

import os

import numpy as np
import pandas as pd

import figcommon as fc

# AutoRadiomics, Table 2 (test AUC [95% CI], 5-fold CV AUC mean +- SD) and Table 1 (training / test
# patients); WORC = the original values quoted in the AutoRadiomics Discussion.
AUTORADIOMICS = {  # task: (test AUC, CI low, CI high, CV mean, CV SD, n train, n test, WORC AUC)
	'WORC-lipo': (0.93, 0.77, 1.00, 0.86, 0.10, 91, 23, 0.83),
	'WORC-Desmoid': (0.90, 0.79, 0.98, 0.78, 0.05, 162, 41, 0.82),
	'WORC-liver': (0.67, 0.49, 0.84, 0.64, 0.11, 148, 38, 0.81),
	'WORC-GIST': (0.69, 0.53, 0.84, 0.68, 0.03, 196, 49, 0.77),
	'WORC-CRLM': (0.75, 0.43, 1.00, 0.68, 0.14, 61, 16, 0.68),
	'WORC-melanoma': (0.56, 0.29, 0.93, 0.59, 0.15, 76, 19, 0.51),
}

# RADCURE challenge (Kazmierski et al., Cancer Res Commun 2023, doi:10.1158/2767-9764.CRC-22-0152): AUROC of
# 2-year death and C-index on the 750 test patients. Submissions: Table 1 of the published article (best = rank 1;
# best imaging-only = rank 9, two-stream 3D DenseNet on the cropped tumor patch and a downsampled context patch,
# no EMR features; best engineered-radiomics-only = rank 12, fuzzy logistic regression / Cox model). The three
# baselines are not tabulated in the published article (only plotted in its Figure 2): their values come from the
# results table of Figure 5e of the arXiv preprint 2101.11935 (same test set).
CHALLENGE = [  # model, AUROC, CI, C-index, CI
	('Challenge: baseline-clinical (age, sex, T, N, HPV)', 0.739, (0.686, 0.792), 0.696, (0.644, 0.746)),
	('Challenge: baseline-radiomics (PyRadiomics, MRMR)', 0.712, (0.655, 0.769), 0.729, (0.675, 0.781)),
	('Challenge: baseline-volume', 0.713, (0.657, 0.767), 0.706, (0.653, 0.756)),
	('Challenge: best submission (clinical + volume, deep MTLR)', 0.823, (0.777, 0.866), 0.801, (0.757, 0.842)),
	('Challenge: best imaging-only submission (3D CNN)', 0.766, (0.718, 0.811), 0.748, (0.703, 0.790)),
	('Challenge: best engineered-radiomics-only submission (fuzzy LR / Cox)', 0.716, (0.655, 0.772), 0.695, (0.638, 0.749)),
]


def ci(pe, lo, hi, nd=3):

	if pe is None or (isinstance(pe, float) and np.isnan(pe)):
		return ''
	return f'{pe:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]'


def main():

	cfg = fc.load_config(fc.config_arg())
	t = fc.add_run_counts(cfg, fc.tasks(cfg))
	m = pd.read_csv(os.path.join(cfg['prior_correction'], 'recalibration_metrics.tsv'), sep='\t')
	m = m[(m['version'] == 'raw') & (m['criterion'] == 'top1')]

	def ours(task, metric):
		v = m[(m['task'] == task) & (m['metric'] == metric)]
		return tuple(v[['point_estimate', 'ci_lower_95', 'ci_upper_95']].iloc[0]) if len(v) else (np.nan,) * 3

	# ---- S7: WORC
	rows = []
	for _, r in t[t['task'].isin(AUTORADIOMICS)].iterrows():
		a = AUTORADIOMICS[r['task']]
		pe, lo, hi = ours(r['task'], 'roc_auc')
		rows.append({'task': r['task'], 'Dataset': r['short_name'],
					 'NESTOR top1: n train / test': f"{int(r['n_train_run'])} / {int(r['n_test_run'])}",
					 'NESTOR top1: test AUC [95% CI]': ci(pe, lo, hi, 2),
					 'AutoRadiomics: n train / test': f'{a[5]} / {a[6]}',
					 'AutoRadiomics: test AUC [95% CI]': ci(a[0], a[1], a[2], 2),
					 'AutoRadiomics: 5-fold CV AUC': f'{a[3]:.2f} ± {a[4]:.2f}',
					 'WORC (original)': f'{a[7]:.2f}'})
	s7 = pd.DataFrame(rows)
	s7['_o'] = s7['task'].map({k: i for i, k in enumerate(AUTORADIOMICS)})
	s7 = s7.sort_values('_o').drop(columns='_o').reset_index(drop=True)
	fc.save_table(cfg, 'tableS7_autoradiomics_worc', s7)

	# ---- S7b: RADCURE challenge
	rows = [{'Model': name, 'Test patients': 750, 'AUROC 2-year death [95% CI]': ci(auc, *auc_ci),
			 'C-index [95% CI]': ci(c, *c_ci), 'Source': 'Kazmierski et al.'} for name, auc, auc_ci, c, c_ci in CHALLENGE]

	pe, lo, hi = ours('RADCURE', 'roc_auc')
	sv = pd.read_csv(os.path.join(cfg['nestor_surv'], 'tables', 'validation_metrics.tsv'), sep='\t')
	sv = sv[(sv['model'] == 'radiomics_top1') & (sv['test_subset'] == 'all')].iloc[0]
	rows.append({'Model': 'This study: NESTOR top1 (radiomics only)', 'Test patients': f"{int(sv['n_patients'])} (binary: {int(t.loc[t['task'] == 'RADCURE', 'n_test_run'].iloc[0])})",
				 'AUROC 2-year death [95% CI]': ci(pe, lo, hi),
				 'C-index [95% CI]': ci(sv['c_harrell'], sv['c_harrell_ci_low'], sv['c_harrell_ci_high']),
				 'Source': 'NESTOR (binary), NESTOR_SURV (C-index)'})

	fb = os.path.join(cfg.get('binary_clinical', ''), 'binary_clinical_metrics.tsv')
	f6 = os.path.join(cfg['out'], 'fig6_survival.source_data.tsv')
	b = pd.read_csv(fb, sep='\t') if os.path.exists(fb) else None
	s6 = pd.read_csv(f6, sep='\t') if os.path.exists(f6) else None
	if s6 is not None:
		s6 = s6[(s6['panel'] == 'a') & (s6['metric'] == 'c_harrell')].set_index('model')
	for label, bin_model, surv_model in (('This study: clinical reference (same covariates as the challenge)', 'clinical', 'clinical'),
										 ('This study: clinical + radiomic score', None, 'clinical+radiomics_top1')):
		auc = ''
		if b is not None and bin_model:
			v = b[(b['model'] == bin_model) & (b['metric'] == 'roc_auc')]
			auc = ci(*v[['point_estimate', 'ci_lower_95', 'ci_upper_95']].iloc[0]) if len(v) else ''
		c = ''
		if s6 is not None and surv_model in s6.index:
			c = ci(*s6.loc[surv_model, ['point_estimate', 'ci_low', 'ci_high']])
		rows.append({'Model': label, 'Test patients': rows[-1]['Test patients'] if bin_model else str(int(sv['n_patients'])),
					 'AUROC 2-year death [95% CI]': auc or 'not computed', 'C-index [95% CI]': c,
					 'Source': 'Table S3b (AUROC), Figure 6 (C-index)' if bin_model else 'Figure 6 (C-index)'})
	s7b = pd.DataFrame(rows)
	fc.save_table(cfg, 'tableS7b_radcure_challenge', s7b)
	print(s7.drop(columns='task').to_string(index=False))
	print(s7b.drop(columns='Source').to_string(index=False))


if __name__ == '__main__':
	main()
