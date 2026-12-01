"""
VIEWER export, time-to-event tasks: builds the bundle folder of one NESTOR_SURV run (fixed test set).

As for classification, the bundle holds only aggregate quantities: metrics of every pipeline and of the
selected models, Kaplan-Meier curves of the risk groups on a fixed time grid, the training threshold
sweep, the members of the selected models. It never contains risk scores, survival times nor patient
identifiers.

Layout of <bundle>/<task>/ (info.json has "kind": "survival"):
  info.json             test and training patients and events, time points, tau, run folders
  pipelines.tsv.gz      one row per pipeline: components, inner scores, test Harrell's and Uno's
                        C-index and time-dependent AUC (descriptive)
  models.tsv.gz         selected models (top1, top5, top10, one-se) and, from the run with the clinical
                        reference model, the clinical and clinical + radiomic models: NESTOR_SURV's
                        test metrics with patient-bootstrap 95% CI
  comparisons.tsv.gz    paired differences versus the clinical model (from the clinical run)
  groups.tsv.gz         archetype risk groups per criterion: threshold, group sizes, HR, log-rank p
  km.npz                Kaplan-Meier curves (High / Low risk, test set) with 95% CI on a fixed time grid,
                        numbers at risk at whole time units
  sweep.tsv.gz          training threshold sweep per criterion (group sizes, log-rank p, HR with CI)
  members.tsv.gz        members of the selected models: components, inner score, hyperparameters
                        chosen, selected features
  features.tsv.gz       selected features of the members, with the final-model weight when available

The time-dependent metrics need the survival times of the training and test patients: they are
read from the run folder (train_oof_risk.*.tsv, risk_scores.*.tsv), used for the computation and
not written to the bundle. Uno's tau is not stored by NESTOR_SURV: it is recovered as the value that
reproduces the Uno C-index of the primary model (90th percentile of training follow-up, or one of the
time points), or given with --tau; the export stops if no candidate reproduces it.
"""

import json
import os
import re

import numpy as np
import pandas as pd

from ..utils import log, warn

CRITERIA = ('top1', 'top5', 'top10', 'one-se')
N_KM_GRID = 201
TOL = 1e-9


def is_survival_run(outdir):

	return os.path.exists(os.path.join(outdir, 'tables', 'full_pool_validation_risk.tsv'))


def _t(outdir, *name):

	return os.path.join(outdir, 'tables', *name)


def _surv_y(time_, status):

	from .._engine.surv_engine import make_surv_y
	return make_surv_y(status, time_)


def _metrics(y_train, y, risk, times, tau):

	from .._engine.surv_engine import all_metrics
	return all_metrics(y_train, y, risk, times, tau, quiet=True)


def _radiomics_rows(vm):

	return vm[(vm['kind'] == 'radiomics') & (vm['test_subset'].fillna('all') == 'all')]


def recover_tau(y_train, y_test, risk, c_uno, times, tau=None):

	'''Uno's tau that reproduces the reported Uno C-index of the primary model.'''

	from .._engine.surv_engine import uno
	cands = [float(tau)] if tau is not None else [float(np.percentile(y_train['Survival_time'], 90))] + [float(t) for t in times]
	for c in cands:
		try:
			if abs(uno(y_train, y_test, risk, c) - c_uno) < 1e-9:
				return c
		except Exception:
			continue
	raise ValueError(f'Uno C-index {c_uno:.6f} of the primary model not reproduced with tau in {cands}: '
					 'pass the --tau used for the NESTOR_SURV run with --tau')


def km_on_grid(time_, status, grid):

	'''Kaplan-Meier survival with 95% CI (log-log, lifelines) evaluated on the grid (step function).'''

	from lifelines import KaplanMeierFitter
	k = KaplanMeierFitter().fit(time_, status)
	sf = k.survival_function_
	ci = k.confidence_interval_survival_function_
	idx = np.searchsorted(sf.index.values, grid, side='right') - 1
	idx = np.clip(idx, 0, len(sf) - 1)
	s = sf.iloc[idx, 0].values
	lo, hi = ci.iloc[idx, 0].values, ci.iloc[idx, 1].values
	s[grid > time_.max()] = np.nan
	lo[grid > time_.max()] = np.nan
	hi[grid > time_.max()] = np.nan
	return np.vstack([s, lo, hi])


def export_surv_task(task, outdir, dest, clinical_outdir=None, tau=None):

	'''Write the bundle folder of one NESTOR_SURV task; returns its info dict.'''

	need = ['full_pool_validation_risk.tsv', 'full_pool_validation_ptid.tsv', 'candidate_pool.tsv', 'validation_metrics.tsv',
			'risk_groups.tsv']
	missing = [f for f in need if not os.path.exists(_t(outdir, f))]
	if missing:
		raise FileNotFoundError(f'{task}: missing in {outdir}/tables: {", ".join(missing)} (VIEWER needs a NESTOR_SURV run with --validation)')

	vm = pd.read_csv(_t(outdir, 'validation_metrics.tsv'), sep='\t')
	rad = _radiomics_rows(vm)
	groups = pd.read_csv(_t(outdir, 'risk_groups.tsv'), sep='\t')
	primary = str(groups.loc[groups['primary'].astype(bool), 'criterion'].iloc[0])
	crits = [c for c in CRITERIA if os.path.exists(_t(outdir, f'risk_scores.{c}.tsv'))]
	times = [float(m.group(1)) for c in vm.columns for m in [re.match(r'auc_t([0-9.eE+-]+)$', c)] if m]

	# survival data (from the run folder; used here, never written to the bundle)
	tr = pd.read_csv(_t(outdir, f'train_oof_risk.{primary}.tsv'), sep='\t')
	y_train = _surv_y(tr['time'], tr['status'])
	ptid = pd.read_csv(_t(outdir, 'full_pool_validation_ptid.tsv'), sep='\t')['ptid'].astype(str).tolist()
	scores = {c: pd.read_csv(_t(outdir, f'risk_scores.{c}.tsv'), sep='\t', index_col=0) for c in crits}
	for c in crits:
		scores[c].index = scores[c].index.astype(str)
	te = scores[primary].reindex(ptid)
	if te['time'].isna().any():
		raise ValueError(f'{task}: test patients of full_pool_validation_ptid.tsv missing in risk_scores.{primary}.tsv')
	y_test = _surv_y(te['time'].values, te['status'].values)

	ref = rad.set_index('criterion')
	tau = recover_tau(y_train, y_test, te['risk'].values, float(ref.loc[primary, 'c_uno']), times, tau)

	# selected models: recomputed from the risk scores, checked against NESTOR_SURV
	for c in crits:
		r = scores[c].reindex(ptid)['risk'].values
		m = _metrics(y_train, y_test, r, times, tau)
		for k, v in m.items():
			if k in ref.columns and np.isfinite(v) and abs(v - float(ref.loc[c, k])) > TOL:
				raise ValueError(f'{task} {c}: {k} {v:.6f} differs from validation_metrics.tsv ({float(ref.loc[c, k]):.6f})')

	# every pipeline of the pool (test metrics descriptive)
	fp = pd.read_csv(_t(outdir, 'full_pool_validation_risk.tsv'), sep='\t')
	cp = pd.read_csv(_t(outdir, 'candidate_pool.tsv'), sep='\t')
	rows = []
	for _, r in fp.iterrows():
		row = {'label': r['label'], 'transformation': r['transformation'], 'FS': r['FS'], 'model': r['ML'],
			   'inner_score': r['inner_score']}
		risk = np.array([float(v) for v in str(r['risk']).split(',')]) if isinstance(r.get('risk'), str) and r['risk'].strip() else None
		if risk is not None and len(risk) == len(ptid):
			row.update(_metrics(y_train, y_test, risk, times, tau))
			row['has_test_metrics'] = True
		else:
			row['has_test_metrics'] = False
		rows.append(row)
	pipes = pd.DataFrame(rows)
	keep = [c for c in ('label', 'inner_score_sd', 'inner_scores_per_fold', 'n_features', 'converged') if c in cp.columns]
	pipes = pipes.merge(cp[keep].drop_duplicates('label'), on='label', how='left')
	pipes['rank_inner'] = pipes['inner_score'].rank(ascending=False, method='min').astype('Int64')

	# members of the selected models and their features
	members, feats = [], []
	for c in crits:
		f = _t(outdir, f'selection.{c}.tsv')
		if not os.path.exists(f):
			continue
		s = pd.read_csv(f, sep='\t')
		s['criterion'] = c
		members.append(s[[k for k in ('criterion', 'label', 'transformation', 'FS', 'ML', 'inner_score', 'n_features',
									  'best_params', 'oof_c_harrell') if k in s.columns]].rename(columns={'ML': 'model'}))
		for _, m in s.iterrows():
			names = [x for x in str(m.get('features', '')).split(';') if x and x != 'nan']
			w = _t(outdir, 'selected', str(m['label']), 'model_weights.tsv')
			if os.path.exists(w):
				wt = pd.read_csv(w, sep='\t')
				wcol = [k for k in wt.columns if k != 'feature']
				wt = wt.rename(columns={wcol[0]: 'weight'})[['feature', 'weight']] if wcol else wt.assign(weight=np.nan)
				wt['weight_kind'] = wcol[0] if wcol else ''
				feats.append(wt.assign(label=m['label']))
			else:
				feats.append(pd.DataFrame({'label': m['label'], 'feature': names, 'weight': np.nan, 'weight_kind': ''}))
	members = pd.concat(members, ignore_index=True) if members else pd.DataFrame()
	feats = (pd.concat(feats, ignore_index=True).drop_duplicates(['label', 'feature'])[['label', 'feature', 'weight', 'weight_kind']]
			 if feats else pd.DataFrame(columns=['label', 'feature', 'weight', 'weight_kind']))

	# selected models table: radiomics from this run; clinical models and comparisons from the clinical run
	models = rad.copy()
	comps = pd.DataFrame()
	if clinical_outdir:
		vc = pd.read_csv(_t(clinical_outdir, 'validation_metrics.tsv'), sep='\t')
		a, b = _radiomics_rows(vm).set_index('criterion'), _radiomics_rows(vc).set_index('criterion')
		common = sorted(set(a.index) & set(b.index))
		if not common:
			raise ValueError(f'{task}: no common selection criterion between {outdir} and {clinical_outdir}')
		for c in common:
			for k in [k for k in a.columns if k.startswith(('c_harrell', 'c_uno', 'auc_t'))]:
				if k in b.columns and abs(float(a.loc[c, k]) - float(b.loc[c, k])) > TOL:
					raise ValueError(f'{task}: the radiomic models differ between {outdir} and {clinical_outdir} '
									 f'({c} {k}: {a.loc[c, k]:.6f} vs {b.loc[c, k]:.6f}): not the same search')
		models = pd.concat([models, vc[vc['kind'] != 'radiomics'], vc[(vc['kind'] == 'radiomics') & (vc['test_subset'] == 'clinical_complete')]],
						   ignore_index=True)
		fc = _t(clinical_outdir, 'validation_comparisons.tsv')
		comps = pd.read_csv(fc, sep='\t') if os.path.exists(fc) else pd.DataFrame()

	# risk groups: KM curves on a fixed grid, numbers at risk at whole time units
	grid = np.linspace(0, float(np.max(y_test['Survival_time'])), N_KM_GRID)
	whole = np.arange(0, int(np.floor(np.max(y_test['Survival_time']))) + 1)
	km, km_keys, at_risk = [], [], []
	for c in crits:
		s = scores[c].reindex(ptid)
		if 'aa_label' not in s.columns:
			continue
		for g in ('High Risk', 'Low Risk'):
			m = (s['aa_label'] == g).values
			if m.sum() < 2:
				continue
			km.append(km_on_grid(s['time'].values[m], s['status'].values[m], grid))
			km_keys.append(f'{c}|{g}')
			at_risk.append([int((s['time'].values[m] >= t).sum()) for t in whole])
	sweep = []
	for c in crits:
		f = _t(outdir, 'archetypes', f'archetype_threshold.{c}.tsv')
		if os.path.exists(f):
			sweep.append(pd.read_csv(f, sep='\t').assign(criterion=c))
	sweep = pd.concat(sweep, ignore_index=True) if sweep else pd.DataFrame()

	os.makedirs(dest, exist_ok=True)
	pipes.to_csv(os.path.join(dest, 'pipelines.tsv.gz'), sep='\t', index=False)
	models.to_csv(os.path.join(dest, 'models.tsv.gz'), sep='\t', index=False)
	comps.to_csv(os.path.join(dest, 'comparisons.tsv.gz'), sep='\t', index=False)
	groups.to_csv(os.path.join(dest, 'groups.tsv.gz'), sep='\t', index=False)
	sweep.to_csv(os.path.join(dest, 'sweep.tsv.gz'), sep='\t', index=False)
	members.to_csv(os.path.join(dest, 'members.tsv.gz'), sep='\t', index=False)
	feats.to_csv(os.path.join(dest, 'features.tsv.gz'), sep='\t', index=False)
	np.savez_compressed(os.path.join(dest, 'km.npz'), grid=grid.astype(np.float32), keys=np.array(km_keys),
						km=np.round(np.array(km), 4).astype(np.float32) if km else np.empty((0, 3, N_KM_GRID), np.float32),
						at_risk_times=whole, at_risk=np.array(at_risk, dtype=int) if at_risk else np.empty((0, len(whole)), int))

	info = {'task': task, 'kind': 'survival', 'n_test': int(len(y_test)), 'n_test_events': int(y_test['Status'].sum()),
			'n_train': int(len(y_train)), 'n_train_events': int(y_train['Status'].sum()), 'time_points': times, 'tau': tau,
			'primary_criterion': primary, 'n_pipelines': int(len(pipes)),
			'n_pipelines_with_test_metrics': int(pipes['has_test_metrics'].sum()), 'clinical_reference': bool(clinical_outdir)}
	with open(os.path.join(dest, 'info.json'), 'w') as fh:
		json.dump(info, fh, indent=1)
	log(f'{task} (survival): {len(pipes)} pipelines, {len(crits)} selected models (metrics reproduced), tau {tau:g}'
		+ (', clinical reference included' if clinical_outdir else ''))
	if not clinical_outdir:
		warn(f'{task}: no clinical run given (--clinical-run {task}=DIR): no clinical comparison in the bundle')
	return info
