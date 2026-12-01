"""
VIEWER export: builds the explorer bundle from NESTOR outputs (fixed-validation mode). Time-to-event
tasks (NESTOR_SURV runs, recognised from their output folder) are exported by export_surv.py.

The bundle holds, for every task, the metrics of every pipeline of the pool and of the ensembles,
and their ROC and precision-recall curves on a fixed grid. It never contains the predicted
probabilities nor the patient identifiers: only aggregate quantities computed from them.

Layout:
  <bundle>/manifest.json                 tasks, grid, PYRAMID version, creation date
  <bundle>/<task>/info.json              test patients, positives, training patients, run settings
  <bundle>/<task>/pipelines.tsv.gz       one row per pipeline: components, inner scores, test metrics,
                                         confusion matrix at threshold 0.5
  <bundle>/<task>/ensembles.tsv.gz       one row per criterion (top1, top5, top10, one-se): NESTOR's
                                         held-out metrics with patient-bootstrap 95% CI
  <bundle>/<task>/curves.npz             ROC (TPR on the FPR grid), PR (precision on the recall grid) and
                                         calibration (10 bins) of every pipeline and ensemble, rows in the
                                         order of the TSVs; metrics versus threshold (51 thresholds) of the
                                         ensembles and of the top pipelines by inner score
  <bundle>/<task>/features.tsv.gz        selected features (with coefficient or importance) of the members
                                         of the selected models (top1, top5, top10, one-se)
  <bundle>/params.json                   hyperparameter grids searched (from the run JSON, if given)

The held-out metrics of the non-selected pipelines are descriptive (NESTOR never used them to
choose); pipelines without predicted probabilities in the pool (e.g. Perceptron) have no test metrics.
"""

import datetime
import json
import os

import numpy as np
import pandas as pd

from ..utils import log, warn

GRID = np.linspace(0.0, 1.0, 101)
THR_GRID = np.linspace(0.0, 1.0, 51)
THR_METRICS = ('sensitivity', 'specificity', 'PPV', 'NPV', 'F1', 'balanced_accuracy')
N_CAL_BINS = 10
N_TOP_THRESHOLD = 50       # pipelines (best by inner score) with metrics-versus-threshold curves
CRITERIA = ('top1', 'top5', 'top10', 'one-se')
THRESHOLD = 0.5


# ------------------------------------------------------------------ inputs ---

def test_labels(outdir):

	'''(ptid list, y array) of the held-out set in NESTOR's order (full_pool_validation_ptid.tsv),
	labels from the top1 predictions table.'''

	ptid = pd.read_csv(os.path.join(outdir, 'full_pool_validation_ptid.tsv'), sep='\t')['ptid'].astype(str).tolist()
	pred = pd.read_csv(os.path.join(outdir, 'tables', 'top1', 'outer_fold_0', 'table_pred.tsv'), sep='\t', index_col=0)
	exp = pd.read_csv(os.path.join(outdir, 'ensemble_export.top1.tsv'), sep='\t', usecols=['ptid'], nrows=1)
	order = str(exp['ptid'].iloc[0]).split(',')
	if len(order) != len(pred):
		raise ValueError(f'{outdir}: {len(order)} ptid in ensemble_export.top1.tsv, {len(pred)} rows in table_pred.tsv')
	y = pd.Series(pred['y_true'].astype(int).values, index=order)
	if set(y.index) != set(ptid):
		raise ValueError(f'{outdir}: held-out patients differ between full_pool_validation_ptid.tsv and the top1 predictions')
	return ptid, y.reindex(ptid).values


def parse_probs(s):

	return np.array([float(v) for v in str(s).split(',')]) if isinstance(s, str) and s.strip() else None


# ----------------------------------------------------------------- metrics ---

def roc_auc(y, p):

	from scipy.stats import rankdata
	r = rankdata(p)
	n1, n0 = int(y.sum()), int(len(y) - y.sum())
	return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def curves(y, p):

	'''ROC TPR on the FPR grid and precision on the recall grid (step interpolation, as plotted).'''

	o = np.argsort(-p, kind='mergesort')
	ys, ps = y[o], p[o]
	distinct = np.r_[np.where(np.diff(ps))[0], len(ps) - 1]
	tp = np.cumsum(ys)[distinct]
	fp = (distinct + 1) - tp
	P, N = max(int(y.sum()), 1), max(int(len(y) - y.sum()), 1)
	tpr, fpr = np.r_[0, tp / P], np.r_[0, fp / N]
	roc = np.interp(GRID, fpr, tpr)
	rec, prec = tp / P, tp / np.maximum(tp + fp, 1)
	# precision at recall r: the best precision reachable at recall >= r (interpolated PR curve)
	prec_env = np.maximum.accumulate(prec[::-1])[::-1]
	idx = np.searchsorted(rec, GRID, side='left')
	pr = np.where(idx < len(rec), prec_env[np.minimum(idx, len(rec) - 1)], np.nan)
	return roc, pr


def threshold_metrics(y, p, thr=THRESHOLD):

	yp = (p >= thr).astype(int)
	tp, fp = int(((yp == 1) & (y == 1)).sum()), int(((yp == 1) & (y == 0)).sum())
	tn, fn = int(((yp == 0) & (y == 0)).sum()), int(((yp == 0) & (y == 1)).sum())
	d = lambda a, b: a / b if b else np.nan
	sens, spec = d(tp, tp + fn), d(tn, tn + fp)
	ppv, npv = d(tp, tp + fp), d(tn, tn + fn)
	return {'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn, 'sensitivity': sens, 'specificity': spec, 'PPV': ppv, 'NPV': npv,
			'accuracy': d(tp + tn, len(y)), 'balanced_accuracy': (sens + spec) / 2,
			'F1': d(2 * tp, 2 * tp + fp + fn)}


def calibration(y, p):

	'''10 equal-width bins of predicted probability: (mean predicted, observed fraction, patients); NaN if empty.'''

	edges = np.linspace(0, 1, N_CAL_BINS + 1)
	b = np.clip(np.digitize(p, edges[1:-1]), 0, N_CAL_BINS - 1)
	out = np.full((N_CAL_BINS, 3), np.nan)
	for k in range(N_CAL_BINS):
		m = b == k
		if m.any():
			out[k] = (p[m].mean(), y[m].mean(), m.sum())
	return out


def threshold_curves(y, p):

	'''THR_METRICS (rows) at each threshold of THR_GRID (columns).'''

	return np.array([[threshold_metrics(y, p, t)[m] for t in THR_GRID] for m in THR_METRICS], dtype=float)


def all_metrics(y, p):

	# PR-AUC as in NESTOR's clinical_metrics_summary (trapezoidal area under the PR curve); average
	# precision (AP) is the other usual summary of the same curve (step-wise, no interpolation)
	from sklearn.metrics import auc, average_precision_score, precision_recall_curve
	prec, rec, _ = precision_recall_curve(y, p)
	m = {'roc_auc': roc_auc(y, p), 'pr_auc': float(auc(rec, prec)), 'average_precision': float(average_precision_score(y, p)),
		 'brier_score': float(np.mean((p - y) ** 2))}
	m.update(threshold_metrics(y, p))
	return m


# ------------------------------------------------------------------- tasks ---

def export_task(task, outdir, dest):

	'''Write the bundle folder of one task; returns its info dict.'''

	need = ['full_pool_validation_predictions.tsv', 'full_pool_validation_ptid.tsv', 'ensemble_export.top1.tsv',
			os.path.join('tables', 'top1', 'outer_fold_0', 'table_pred.tsv')]
	missing = [f for f in need if not os.path.exists(os.path.join(outdir, f))]
	if missing:
		raise FileNotFoundError(f'{task}: missing in {outdir}: {", ".join(missing)} (VIEWER needs a NESTOR run with --validation)')

	ptid, y = test_labels(outdir)
	fp = pd.read_csv(os.path.join(outdir, 'full_pool_validation_predictions.tsv'), sep='\t')
	cp_path = os.path.join(outdir, 'candidate_pool.tsv')
	cp = pd.read_csv(cp_path, sep='\t') if os.path.exists(cp_path) else None

	rows, roc, pr, cal, probs_kept = [], [], [], [], {}
	for _, r in fp.iterrows():
		row = {'label': r['label'], 'transformation': r['transformation'], 'sampling': r['sampling'], 'FS': r['FS'],
			   'classifier': r['ML'], 'inner_score': r['inner_score']}
		p = parse_probs(r.get('prob'))
		if p is not None and len(p) == len(y):
			row.update(all_metrics(y, p))
			a, b = curves(y, p)
			c = calibration(y, p)
			row['has_test_metrics'] = True
			probs_kept[len(rows)] = p
		else:
			a = b = np.full(len(GRID), np.nan)
			c = np.full((N_CAL_BINS, 3), np.nan)
			row['has_test_metrics'] = False
		rows.append(row)
		roc.append(a)
		pr.append(b)
		cal.append(c)
	pipes = pd.DataFrame(rows)

	# metrics versus threshold: the best pipelines by inner score (with test metrics) only, to keep the bundle small
	ranked = pipes[pipes['has_test_metrics']].sort_values('inner_score', ascending=False).index[:N_TOP_THRESHOLD]
	thr_idx = np.array(sorted(ranked), dtype=int)
	thr = np.array([threshold_curves(y, probs_kept[i]) for i in thr_idx]) if len(thr_idx) else np.empty((0, len(THR_METRICS), len(THR_GRID)))
	del probs_kept

	if cp is not None:
		keep = [c for c in ('label', 'inner_score_sd', 'inner_scores_per_fold', 'n_features', 'resampled_n_neg', 'resampled_n_pos') if c in cp.columns]
		pipes = pipes.merge(cp[keep].drop_duplicates('label'), on='label', how='left')
	pipes['rank_inner'] = pipes['inner_score'].rank(ascending=False, method='min').astype('Int64')

	# ensembles: NESTOR's metrics with CI, curves from the members' held-out probabilities (uniform mean)
	summary_path = os.path.join(outdir, 'clinical_metrics_summary.tsv')
	summ = pd.read_csv(summary_path, sep='\t') if os.path.exists(summary_path) else None
	ens_rows, ens_roc, ens_pr, ens_cal, ens_thr, feats = [], [], [], [], [], []
	for crit in CRITERIA:
		f = os.path.join(outdir, f'ensemble_export.{crit}.tsv')
		if not os.path.exists(f):
			continue
		e = pd.read_csv(f, sep='\t')
		probs = []
		for _, m in e.iterrows():
			pm = parse_probs(m.get('prob'))
			if pm is None:
				continue
			s = pd.Series(pm, index=str(m['ptid']).split(',')).reindex(ptid)
			if s.isna().any():
				continue
			probs.append(s.values)
		if not probs:
			warn(f'{task} {crit}: no member with held-out probabilities - skipped')
			continue
		p = np.mean(probs, axis=0)
		row = {'criterion': crit, 'n_members': len(e), 'members': ';'.join(e['label'].astype(str))}
		row.update(all_metrics(y, p))
		if summ is not None:
			for _, s in summ[summ['criterion'] == crit].iterrows():
				row[f"{s['metric']}_ci"] = f"[{s['ci_lower_95']:.3f}, {s['ci_upper_95']:.3f}]"
		a, b = curves(y, p)
		ens_rows.append(row)
		ens_roc.append(a)
		ens_pr.append(b)
		ens_cal.append(calibration(y, p))
		ens_thr.append(threshold_curves(y, p))
		# selected features of the members (written by NESTOR for the selected models)
		for lab in e['label'].astype(str):
			ff = os.path.join(outdir, 'tables', crit, 'outer_fold_0', 'feature_selection', lab, 'selected_features.tsv')
			if os.path.exists(ff):
				sf = pd.read_csv(ff, sep='\t')
				if 'selected' in sf.columns:
					sf = sf[sf['selected'].astype(str).str.lower() == 'true']
				feats.append(sf.assign(label=lab)[[c for c in ('label', 'feature', 'coefficient') if c in sf.columns or c == 'label']])
	ens = pd.DataFrame(ens_rows)
	feats = pd.concat(feats, ignore_index=True).drop_duplicates() if feats else pd.DataFrame(columns=['label', 'feature', 'coefficient'])

	os.makedirs(dest, exist_ok=True)
	pipes.to_csv(os.path.join(dest, 'pipelines.tsv.gz'), sep='\t', index=False)
	ens.to_csv(os.path.join(dest, 'ensembles.tsv.gz'), sep='\t', index=False)
	feats.to_csv(os.path.join(dest, 'features.tsv.gz'), sep='\t', index=False)
	f32 = lambda a, shape: np.round(np.array(a), 4).astype(np.float32) if len(a) else np.empty(shape, np.float32)
	np.savez_compressed(os.path.join(dest, 'curves.npz'), grid=GRID, thr_grid=THR_GRID, thr_metrics=np.array(THR_METRICS),
						roc=f32(roc, (0, len(GRID))), pr=f32(pr, (0, len(GRID))), cal=f32(cal, (0, N_CAL_BINS, 3)),
						thr=f32(thr, (0, len(THR_METRICS), len(THR_GRID))), thr_idx=thr_idx,
						ens_roc=f32(ens_roc, (0, len(GRID))), ens_pr=f32(ens_pr, (0, len(GRID))),
						ens_cal=f32(ens_cal, (0, N_CAL_BINS, 3)), ens_thr=f32(ens_thr, (0, len(THR_METRICS), len(THR_GRID))))

	info = {'task': task, 'n_test': int(len(y)), 'n_test_positive': int(y.sum()), 'n_pipelines': int(len(pipes)),
			'n_pipelines_with_test_metrics': int(pipes['has_test_metrics'].sum()), 'threshold': THRESHOLD}
	tr = os.path.join(outdir, 'train.filtered.tsv')
	if os.path.exists(tr):
		info['n_train'] = int(sum(1 for _ in open(tr)) - 1)
	with open(os.path.join(dest, 'info.json'), 'w') as fh:
		json.dump(info, fh, indent=1)
	log(f'{task}: {len(pipes)} pipelines ({info["n_pipelines_with_test_metrics"]} with test metrics), '
		f'{len(ens)} ensembles, {len(y)} test patients')
	return info


def run(cfg):

	'''cfg: dict with tasks [(task, outdir)], out (bundle folder), optional json (hyperparameter grids of the run),
	clinical {task: NESTOR_SURV folder with the clinical reference model}, tau (Uno's tau of the NESTOR_SURV runs).'''

	out = cfg['out']
	if os.path.exists(os.path.join(out, 'manifest.json')):
		raise FileExistsError(f'{out} already contains a bundle (manifest.json): choose another folder')
	os.makedirs(out, exist_ok=True)
	from .export_surv import is_survival_run, export_surv_task
	clinical = cfg.get('clinical') or {}
	unknown = set(clinical) - {t for t, _ in cfg['tasks']}
	if unknown:
		raise ValueError(f'--clinical-run for task(s) not exported: {", ".join(sorted(unknown))}')
	infos = []
	for task, outdir in cfg['tasks']:
		if is_survival_run(outdir):
			infos.append(export_surv_task(task, outdir, os.path.join(out, task), clinical.get(task), cfg.get('tau')))
		else:
			if task in clinical:
				raise ValueError(f'--clinical-run {task}: {outdir} is not a NESTOR_SURV run')
			infos.append(export_task(task, outdir, os.path.join(out, task)))
	if cfg.get('json'):
		with open(cfg['json']) as fh:
			grids = {k.replace('parameters_', ''): v for k, v in json.load(fh).items() if k.startswith('parameters_')}
		with open(os.path.join(out, 'params.json'), 'w') as fh:
			json.dump(grids, fh, indent=1)
	from .. import __version__ as version
	manifest = {'format': 'pyramid-viewer-bundle', 'format_version': 3, 'pyramid_version': version,
				'created': datetime.date.today().isoformat(), 'grid_points': len(GRID),
				'tasks': [i['task'] for i in infos], 'kinds': {i['task']: i.get('kind', 'classification') for i in infos},
				'note': 'Aggregate metrics and curves only: no predicted probabilities or risk scores, no survival times, '
						'no patient identifiers.'}
	with open(os.path.join(out, 'manifest.json'), 'w') as fh:
		json.dump(manifest, fh, indent=1)
	log(f'Bundle written to {out} ({len(infos)} task(s))')
