#!/usr/bin/env python3
"""
Figure 6 - Leakage-safe survival analysis on RADCURE (NESTOR_SURV): radiomics versus the clinical
reference model, and risk groups.

On the held-out test patients with radiomic features (missing clinical values coded as their own
category): clinical Cox model (the RADCURE challenge
baseline covariates: age, sex, T, N, HPV, fitted on our training set only), radiomic score alone and
clinical + radiomic score (one extra covariate), for the primary selection criterion.
(a) Harrell's and Uno's C-index and the time-dependent AUCs with patient bootstrap 95% CI;
(b) paired differences versus the clinical model (same bootstrap resamples): radiomics alone vs clinical
(can radiomics replace the clinical model?) and clinical + radiomics vs clinical (added value of the radiomic score
on top of the clinical covariates);
(c) Kaplan-Meier curves of the archetype risk groups of the primary criterion (threshold chosen on
the training set only), with numbers at risk, HR and log-rank p on the held-out set.

Panels a-b come from the run with the clinical model ("nestor_surv_clinical"), panel c from the
main NESTOR_SURV run ("nestor_surv"). The script checks that the radiomic model of the primary
criterion gives the same held-out C-index in the two runs and prints the comparison.

The previous panels (C-index per selection criterion, time-dependent AUC of the primary criterion)
are now a supplementary figure: figS7_survival_criteria.py.

Source: <nestor_surv_clinical>/tables/validation_metrics.tsv, validation_comparisons.tsv;
<nestor_surv>/tables/validation_metrics.tsv, risk_groups.tsv, risk_scores.<primary>.tsv.

Usage: python fig6_survival.py -c figures_config.json
"""

import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import figcommon as fc

KINDS = [('clinical', 'Clinical', fc.C['grey'], 's'), ('radiomics', 'Radiomics', fc.C['primary'], 'o'),
		 ('clinical+radiomics', 'Clinical + radiomics', fc.C['red'], 'D')]
LABELS = {'c_harrell': "Harrell's C", 'c_uno': "Uno's C (τ = 3 y)"}
DIFF_LABEL = {'radiomics': 'Radiomics alone vs clinical',
			  'clinical+radiomics': 'Added value of radiomics\n(clinical + radiomics vs clinical)'}


def panel_models(a, vm, primary, metrics, lab, src):

	'''(a) the three models on the clinical-complete test patients.'''

	sub = vm[vm['test_subset'] == 'clinical_complete']
	sel = {'clinical': sub[sub['kind'] == 'clinical'],
		   'radiomics': sub[(sub['kind'] == 'radiomics') & (sub['criterion'] == primary)],
		   'clinical+radiomics': sub[(sub['kind'] == 'clinical+radiomics') & (sub['criterion'] == primary)]}
	for j, (kind, name, color, mk) in enumerate(KINDS):
		r = sel[kind]
		if r.empty:
			continue
		r = r.iloc[0]
		for i, m in enumerate(metrics):
			pe, lo, hi = r[m], r[f'{m}_ci_low'], r[f'{m}_ci_high']
			a.errorbar(i + (j - 1) * 0.22, pe, yerr=[[pe - lo], [hi - pe]], fmt=mk, color=color, ms=3.5, elinewidth=0.8, capsize=0,
					   label=name if i == 0 else None)
			src.append({'panel': 'a', 'model': r['model'], 'metric': m, 'point_estimate': pe, 'ci_low': lo, 'ci_high': hi,
						'n_patients': r['n_patients'], 'n_events': r['n_events']})
	a.set_xticks(np.arange(len(metrics)))
	a.set_xticklabels([lab[m] for m in metrics])
	a.axhline(0.5, color=fc.C['grey'], lw=0.6, ls='--')
	a.set_ylabel('Held-out value')
	n = int(sel['clinical'].iloc[0]['n_patients']) if not sel['clinical'].empty else 0
	ev = int(sel['clinical'].iloc[0]['n_events']) if not sel['clinical'].empty else 0
	a.set_title(f'Held-out test set with radiomic features: {n} patients, {ev} events (radiomics: {primary})', fontsize=6.5)
	lo_y = min(0.5, a.get_ylim()[0])
	a.set_ylim(lo_y - 0.02, a.get_ylim()[1] + 0.06)
	a.legend(frameon=False, ncol=3, loc='upper left', fontsize=6)
	fc.panel_label(a, 'a', x=-0.06)


def panel_differences(b, cmp_, primary, metrics, lab, src):

	'''(b) paired differences versus the clinical model.'''

	c = cmp_[(cmp_['criterion'] == primary)]
	for j, (kind, name, color, mk) in enumerate(KINDS[1:]):
		model = f'radiomics_{primary}@clinical_complete' if kind == 'radiomics' else f'clinical+radiomics_{primary}'
		cc = c[c['model'] == model].set_index('metric')
		for i, m in enumerate(metrics):
			if m not in cc.index:
				continue
			dv, lo, hi = cc.loc[m, ['difference', 'ci_low', 'ci_high']]
			y = len(metrics) - 1 - i + (0.12 if j == 0 else -0.12)
			b.plot([lo, hi], [y, y], color=color, lw=0.8)
			b.plot(dv, y, mk, color=color, ms=3.5, label=DIFF_LABEL[kind] if i == 0 else None)
			src.append({'panel': 'b', 'model': model, 'metric': m, 'point_estimate': dv, 'ci_low': lo, 'ci_high': hi,
						'bootstrap_p': cc.loc[m, 'bootstrap_p']})
	b.axvline(0, color='black', lw=0.6)
	b.set_yticks(range(len(metrics)))
	b.set_yticklabels([lab[m] for m in metrics][::-1])
	b.set_xlabel('Difference vs clinical model\n(paired bootstrap 95% CI)')
	b.xaxis.set_major_locator(plt.MaxNLocator(5))
	b.set_ylim(-0.6, len(metrics) - 0.4)
	b.legend(frameon=False, fontsize=5.8, loc='upper center', bbox_to_anchor=(0.45, -0.32), ncol=1)
	fc.panel_label(b, 'b', x=-0.32)


def panel_km(ax_c, tdir, src):

	'''(c) Kaplan-Meier of the archetype groups, primary criterion (main NESTOR_SURV run).'''

	from lifelines import KaplanMeierFitter
	rg = pd.read_csv(os.path.join(tdir, 'risk_groups.tsv'), sep='\t').set_index('criterion')
	primary = rg.index[rg['primary'].astype(bool)][0]
	rs = pd.read_csv(os.path.join(tdir, f'risk_scores.{primary}.tsv'), sep='\t')
	groups = [('Low Risk', fc.C['primary']), ('High Risk', fc.C['red'])]
	tmax = float(np.floor(rs['time'].max()))
	ticks = np.arange(0, tmax + 1, 1.0)
	at_risk = {}
	for g, color in groups:
		d = rs[rs['aa_label'] == g]
		if d.empty:
			continue
		kmf = KaplanMeierFitter().fit(d['time'], d['status'], label=f'{g.split()[0]} risk (n={len(d)})')
		kmf.plot_survival_function(ax=ax_c, ci_show=True, color=color, lw=1.0, ci_alpha=0.15, show_censors=True,
								   censor_styles={'ms': 2.5, 'marker': '|'})
		at_risk[g] = [int((d['time'] >= tt).sum()) for tt in ticks]
	ax_c.set_xlim(0, tmax)
	ax_c.set_xticks(ticks)
	ax_c.set_ylim(0.4, 1.0)
	ax_c.set_xlabel('Years')
	ax_c.set_ylabel('Overall survival')
	ax_c.legend(loc='lower left', frameon=False)
	r = rg.loc[primary]
	ax_c.text(0.97, 0.04, f'HR {r["hr_high_vs_low"]:.2f} ({r["hr_high_vs_low_ci_low"]:.2f}–{r["hr_high_vs_low_ci_high"]:.2f})\n'
						  f'log-rank p = {r["logrank_p_test"]:.1e}\nthreshold (training) {r["aa_threshold_train"]:.2f}',
			  transform=ax_c.transAxes, ha='right', va='bottom', fontsize=6)
	for k, (g, color) in enumerate(groups):
		if g in at_risk:
			ax_c.text(-0.09, -0.34 - 0.08 * k, g.split()[0], transform=ax_c.transAxes, ha='right', va='center', color=color, fontsize=6)
			for tt, n in zip(ticks, at_risk[g]):
				ax_c.text(tt, 0, str(n), transform=ax_c.get_xaxis_transform(), ha='center', va='center', fontsize=6,
						  color=color).set_y(-0.34 - 0.08 * k)
	ax_c.text(-0.09, -0.26, 'At risk', transform=ax_c.transAxes, ha='right', va='center', fontsize=6, style='italic')
	ax_c.set_title(f'Archetype risk groups ({primary}), all test patients', fontsize=6.5)
	fc.panel_label(ax_c, 'c', x=-0.2)
	src.append({'panel': 'c', 'model': f'radiomics_{primary}', 'metric': 'hr_high_vs_low', 'point_estimate': r['hr_high_vs_low'],
				'ci_low': r['hr_high_vs_low_ci_low'], 'ci_high': r['hr_high_vs_low_ci_high'],
				'logrank_p': r['logrank_p_test'], 'threshold_train': r['aa_threshold_train']})
	return primary


def check_runs(vm_clin, primary_clin, main_tdir):

	'''The radiomic model of the primary criterion should be the same in the two runs.'''

	vm = pd.read_csv(os.path.join(main_tdir, 'validation_metrics.tsv'), sep='\t')
	a = vm[(vm['kind'] == 'radiomics') & (vm['criterion'] == primary_clin) & (vm['test_subset'].fillna('all') == 'all')]
	b = vm_clin[(vm_clin['kind'] == 'radiomics') & (vm_clin['criterion'] == primary_clin) & (vm_clin['test_subset'].fillna('all') == 'all')]
	if a.empty or b.empty:
		print('note: could not compare the radiomic model of the two runs')
		return
	ca, cb = float(a['c_harrell'].iloc[0]), float(b['c_harrell'].iloc[0])
	ok = abs(ca - cb) < 1e-9
	print(f'radiomic model ({primary_clin}), held-out Harrell C on all test patients: main run {ca:.4f}, clinical run {cb:.4f} '
		  f'-> {"same model" if ok else "DIFFERENT: panel c (main run) and panels a-b (clinical run) use different radiomic models"}')


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	d = cfg.get('nestor_surv_clinical')
	if not d or not os.path.exists(os.path.join(d, 'tables', 'validation_comparisons.tsv')):
		sys.exit('Figure 6 needs "nestor_surv_clinical" (a NESTOR_SURV run with --clinical/--clinical-validation/--clinical-columns)')
	vm = pd.read_csv(os.path.join(d, 'tables', 'validation_metrics.tsv'), sep='\t')
	cmp_ = pd.read_csv(os.path.join(d, 'tables', 'validation_comparisons.tsv'), sep='\t')
	primary = vm.loc[vm['primary'].astype(bool) & (vm['kind'] != 'clinical'), 'criterion'].iloc[0]
	metrics = ['c_harrell', 'c_uno'] + sorted([c for c in vm.columns if re.match(r'auc_t\d+$', c)], key=lambda c: int(c[5:]))
	lab = {m: LABELS.get(m, f'AUC {m[5:]} y') for m in metrics}

	fig = plt.figure(figsize=(fc.WIDTH['double'], 5.4))
	gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1, 1.15], hspace=0.55, wspace=0.42)
	a = fig.add_subplot(gs[0, :])
	b = fig.add_subplot(gs[1, 0])
	c = fig.add_subplot(gs[1, 1])
	src = []
	panel_models(a, vm, primary, metrics, lab, src)
	panel_differences(b, cmp_, primary, metrics, lab, src)
	primary_km = panel_km(c, os.path.join(cfg['nestor_surv'], 'tables'), src)
	if primary_km != primary:
		print(f'note: primary criterion differs between the runs (clinical run {primary}, main run {primary_km})')
	check_runs(vm, primary, os.path.join(cfg['nestor_surv'], 'tables'))
	fig.subplots_adjust(bottom=0.17)
	fc.save(fig, cfg, 'fig6_survival', pd.DataFrame(src))


if __name__ == '__main__':
	main()
