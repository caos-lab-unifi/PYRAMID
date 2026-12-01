#!/usr/bin/env python3
"""
Supplementary Figure S7 - Survival on RADCURE (NESTOR_SURV) by selection criterion (formerly Figure 6a-b).

(a) Harrell's and Uno's (tau = 3 years) C-index on the held-out set for each selection criterion
(filled marker: primary); (b) time-dependent AUC at 1, 2 and 3 years for the primary criterion. All
with patient-level bootstrap 95% CI, on all test patients.

Source: <nestor_surv>/tables/validation_metrics.tsv, risk_groups.tsv.

Usage: python figS7_survival_criteria.py -c figures_config.json
"""

import os
import re

import pandas as pd
import matplotlib.pyplot as plt

import figcommon as fc

CRITERIA = ['top1', 'top5', 'top10', 'one-se']


def main():

	cfg = fc.load_config(fc.config_arg())
	fc.setup_style()
	tdir = os.path.join(cfg['nestor_surv'], 'tables')

	vm = pd.read_csv(os.path.join(tdir, 'validation_metrics.tsv'), sep='\t')
	vm = vm[(vm['kind'] == 'radiomics') & (vm['test_subset'].fillna('all') == 'all')].set_index('criterion')
	rg = pd.read_csv(os.path.join(tdir, 'risk_groups.tsv'), sep='\t').set_index('criterion')
	primary = rg.index[rg['primary'].astype(bool)][0]

	fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(fc.WIDTH['onehalf'], 2.7), gridspec_kw={'width_ratios': [1.25, 0.8], 'wspace': 0.5})
	src = []

	# (a) c-index per criterion
	crits = [c for c in CRITERIA if c in vm.index]
	for j, (metric, lab, color, off, mk) in enumerate((('c_harrell', "Harrell's C", fc.C['primary'], 0.15, 'o'),
													   ('c_uno', "Uno's C (τ = 3 y)", fc.C['sky'], -0.15, 's'))):
		for i, c in enumerate(crits):
			pe, lo, hi = vm.loc[c, [metric, f'{metric}_ci_low', f'{metric}_ci_high']]
			ax_a.errorbar(pe, len(crits) - 1 - i + off, xerr=[[pe - lo], [hi - pe]], fmt=mk, color=color, ms=3.5,
						  mfc=color if c == primary else 'white', mew=0.8, elinewidth=0.8, capsize=0, label=lab if i == 0 else None)
			src.append({'panel': 'a', 'criterion': c, 'metric': metric, 'point_estimate': pe, 'ci_lower_95': lo, 'ci_upper_95': hi})
	ax_a.set_yticks(range(len(crits)))
	ax_a.set_yticklabels([f'{c} (primary)' if c == primary else c for c in crits][::-1])
	ax_a.axvline(0.5, color=fc.C['grey'], lw=0.6, ls='--')
	ax_a.set_xlim(0.45, 0.85)
	ax_a.set_xlabel('C-index (held-out)')
	ax_a.legend(loc='upper left', frameon=False, handletextpad=0.2, bbox_to_anchor=(0.0, 1.0))
	ax_a.set_ylim(-0.6, len(crits) - 0.4 + 0.9)
	fc.panel_label(ax_a, 'a', x=-0.45)

	# (b) time-dependent AUC, primary criterion
	tcols = sorted({int(m.group(1)) for c in vm.columns for m in [re.match(r'auc_t(\d+)$', c)] if m})
	for k, tp in enumerate(tcols):
		pe, lo, hi = vm.loc[primary, [f'auc_t{tp}', f'auc_t{tp}_ci_low', f'auc_t{tp}_ci_high']]
		ax_b.errorbar(k, pe, yerr=[[pe - lo], [hi - pe]], fmt='o', color=fc.C['primary'], ms=4, elinewidth=0.8, capsize=2)
		src.append({'panel': 'b', 'criterion': primary, 'metric': f'auc_t{tp}', 'point_estimate': pe, 'ci_lower_95': lo, 'ci_upper_95': hi})
	ax_b.set_xticks(range(len(tcols)))
	ax_b.set_xticklabels([f'{tp} y' for tp in tcols])
	ax_b.set_xlim(-0.5, len(tcols) - 0.5)
	ax_b.set_ylim(0.5, 0.9)
	ax_b.axhline(0.5, color=fc.C['grey'], lw=0.6, ls='--')
	ax_b.set_ylabel(f'Time-dependent AUC ({primary})')
	fc.panel_label(ax_b, 'b', x=-0.45)

	fc.save(fig, cfg, 'figS7_survival_criteria', pd.DataFrame(src))


if __name__ == '__main__':
	main()
