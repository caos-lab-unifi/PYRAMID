"""
Shared helpers for the manuscript figures (one script per figure, all reading NESTOR outputs only).

Configuration: a JSON file (figures_config.json, not versioned: copy figures_config.example.json and
set the paths of your runs) with
    battery          battery TSV (columns task, outdir) of the classification runs
    override         {task: outdir} replacing entries of the battery file (e.g. RADCURE)
    prior_correction output folder of scripts/prior_correction.py
    nestor_surv      NESTOR_SURV output folder (tables/, plots/)
    nestor_surv_clinical  NESTOR_SURV run with the clinical reference model (Figure 6)
    binary_clinical  output folder of scripts/radcure_binary_clinical.py (Table S3b)
    battery_auc      battery TSV of the rerun with --metric roc_auc (Figure S8, Table S6)
    task_metadata    dataset table (task.csv: Dataset, Tumor Type, Training (n), Test (n), Technology,
                     Study, ROI, Sequence, Label Class, Label, Positive class), matched to the battery
                     task names
    out              folder for the figures (created if missing)

Every figure is written as PDF (vector, for the journal) and PNG (preview), next to a TSV with
the exact numbers it shows (<fig>.source_data.tsv), so that every value in the paper can be traced.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Elsevier artwork widths (mm): single column 90, 1.5 columns 140, double column 190.
MM = 1 / 25.4
WIDTH = {'single': 90 * MM, 'onehalf': 140 * MM, 'double': 190 * MM}

# Okabe-Ito palette (color-blind safe), fixed roles across all figures.
C = {
	'primary': '#0072B2',    # top1 / main result
	'secondary': '#E69F00',  # one-se v1 / corrected
	'tertiary': '#009E73',   # one-se v2 / alternative
	'grey': '#7F7F7F',
	'light': '#D9D9D9',
	'red': '#D55E00',
	'purple': '#CC79A7',
	'sky': '#56B4E9',
}
MODALITY_COLOR = {'CT': '#56B4E9', 'MRI': '#555555'}   # MRI gray: purple is the 'Molecular' label class


def setup_style():

	plt.rcParams.update({
		'font.family': 'DejaVu Sans',
		'font.size': 7,
		'axes.titlesize': 7.5,
		'axes.labelsize': 7,
		'xtick.labelsize': 6.5,
		'ytick.labelsize': 6.5,
		'legend.fontsize': 6.5,
		'axes.linewidth': 0.6,
		'xtick.major.width': 0.6,
		'ytick.major.width': 0.6,
		'axes.spines.top': False,
		'axes.spines.right': False,
		'pdf.fonttype': 42,          # editable text in Illustrator/Inkscape
		'svg.fonttype': 'none',
		'savefig.dpi': 300,
	})


def load_config(path):

	with open(path) as f:
		cfg = json.load(f)

	for key in ('battery', 'out'):
		if key not in cfg:
			sys.exit(f'ERROR: "{key}" missing in {path}')

	# relative paths are relative to the folder of the config file
	base = os.path.dirname(os.path.abspath(path))
	for key in ('battery', 'battery_auc', 'prior_correction', 'nestor_surv', 'nestor_surv_clinical', 'binary_clinical', 'task_metadata',
				'parameters_json', 'out'):
		if cfg.get(key) and not os.path.isabs(cfg[key]):
			cfg[key] = os.path.join(base, cfg[key])

	cfg['runtime_files'] = [f if os.path.isabs(f) else os.path.join(base, f) for f in cfg.get('runtime_files', [])]

	os.makedirs(cfg['out'], exist_ok=True)

	return cfg


# Short display names, keyed by the task name of the battery file.
SHORT_NAMES = {
	'RADCURE': 'RADCURE',
	'multiomics_dataset_of_paired_CT_image_and_plasma': 'Lung multiomics',
	'NSCLC_Radiogenomics-EGFR': 'NSCLC EGFR',
	'NSCLC_Radiogenomics-KRAS': 'NSCLC KRAS',
	'UCSF-PDGM-IDH1': 'Glioma IDH1',
	'UCSF-PDGM-MGMT': 'Glioma MGMT',
	'WORC-CRLM': 'WORC CRLM',
	'WORC-Desmoid': 'WORC Desmoid',
	'WORC-GIST': 'WORC GIST',
	'WORC-lipo': 'WORC Lipo',
	'WORC-liver': 'WORC Liver',
	'WORC-melanoma': 'WORC Melanoma',
}

# Columns of the dataset table (task.csv) -> internal names.
META_COLUMNS = {'Dataset': 'dataset', 'Tumor Type': 'tumor', 'Training (n)': 'n_train', 'Test (n)': 'n_test_meta',
				'Technology': 'modality', 'Study': 'cohort', 'ROI': 'roi', 'Sequence': 'sequence',
				'Label Class': 'label_class', 'Label': 'endpoint', 'Positive class': 'positive_class', 'Source': 'source',
				'Short name': 'short_name'}


def _tokens(name):

	return set(name.lower().replace('-', '_').split('_'))


def _match_dataset(task, datasets):

	'''The dataset row of task.csv whose name contains all the tokens of the battery task name.'''

	hits = [d for d in datasets if _tokens(task) <= _tokens(d)]
	if len(hits) != 1:
		raise ValueError(f'task "{task}": {len(hits)} matching rows in the dataset table ({hits})')
	return hits[0]


def tasks(cfg):

	'''DataFrame task, outdir, short_name, dataset, tumor, n_train, modality, cohort, roi, sequence,
	label_class, endpoint, positive_class (metadata from task.csv, matched to the battery task names).'''

	t = pd.read_csv(cfg['battery'], sep='\t')[['task', 'outdir']]
	t['outdir'] = [cfg.get('override', {}).get(k, d) for k, d in zip(t['task'], t['outdir'])]

	path = cfg.get('task_metadata')
	if path and os.path.exists(path):
		meta = pd.read_csv(path, sep='\t' if path.endswith(('.tsv', '.txt')) else ',')
		meta = meta.rename(columns={k: v for k, v in META_COLUMNS.items() if k in meta.columns})
		meta = meta.dropna(subset=['dataset'])
		t['dataset'] = [_match_dataset(k, meta['dataset'].tolist()) for k in t['task']]
		t = t.merge(meta, on='dataset', how='left')

	if 'short_name' not in t.columns:
		t['short_name'] = np.nan
	t['short_name'] = t['short_name'].fillna(t['task'].map(SHORT_NAMES)).fillna(t['task'])

	return t


def n_patients(row):

	'''Patients analyzed in a task (training + test). Uses the counts of the run when present
	(n_train_run, n_test_run, see add_run_counts); task_metadata otherwise, which can include patients
	dropped by NESTOR (e.g. without the label). None if neither is available.'''

	for a, b in (('n_train_run', 'n_test_run'), ('n_train', 'n_test_meta')):
		try:
			return int(row[a]) + int(row[b])
		except (KeyError, TypeError, ValueError):
			continue
	return None


def add_run_counts(cfg, t):

	'''Add n_train_run (training patients actually used: <prior_correction>/tasks.tsv) and n_test_run
	(held-out patients of the top1 predictions) to the task table.'''

	t = t.copy()
	path = os.path.join(cfg.get('prior_correction', ''), 'tasks.tsv')
	if os.path.exists(path):
		pc = pd.read_csv(path, sep='\t')
		if {'n_train_neg', 'n_train_pos'} <= set(pc.columns):
			t['n_train_run'] = t['task'].map(dict(zip(pc['task'], pc['n_train_neg'] + pc['n_train_pos'])))
	t['n_test_run'] = [len(test_labels(d)[1]) for d in t['outdir']]
	return t


def task_label(row, newline=False):

	'''"Short name (n=XX)", n = training + test patients (on two lines with newline=True); the short
	name alone without metadata.'''

	n = n_patients(row)
	return f"{row['short_name']}{chr(10) if newline else ' '}(n={n})" if n else str(row['short_name'])


def test_labels(outdir, criterion='top1'):

	'''(ptid list, y_true array) of the held-out set, in NESTOR's order (ptid_outer_test).'''

	pred = pd.read_csv(os.path.join(outdir, 'tables', criterion, 'outer_fold_0', 'table_pred.tsv'), sep='\t', index_col=0)
	exp = pd.read_csv(os.path.join(outdir, f'ensemble_export.{criterion}.tsv'), sep='\t', usecols=['ptid'], nrows=1)
	ptid = str(exp['ptid'].iloc[0]).split(',')

	if len(ptid) != len(pred):
		raise ValueError(f'{outdir}: {len(ptid)} ptid in the export, {len(pred)} rows in table_pred.tsv')

	return ptid, pred['y_true'].astype(int).values


def parse_probs(series):

	'''Comma-separated probability strings -> 2-D array (models x patients); rows without
	probabilities (model failed on the held-out set) are all NaN.'''

	arrs = [np.array([float(v) for v in s.split(',')]) if isinstance(s, str) and s.strip() else None for s in series]
	n = max(len(a) for a in arrs if a is not None)
	return np.vstack([a if a is not None and len(a) == n else np.full(n, np.nan) for a in arrs])


def balanced_accuracy(y, p, threshold=0.5):

	'''Vectorised balanced accuracy of each row of p (models x patients).'''

	valid = ~np.isnan(p).any(axis=1)
	pred = np.nan_to_num(p, nan=0.0) >= threshold
	pos, neg = y == 1, y == 0
	sens = pred[:, pos].mean(axis=1) if pos.any() else np.nan
	spec = (~pred[:, neg]).mean(axis=1) if neg.any() else np.nan

	ba = (sens + spec) / 2
	return np.where(valid, ba, np.nan)


def full_pool(outdir, probs=False):

	'''
	Every completed pipeline of a task with its inner score (training CV) and its held-out
	balanced accuracy and ROC-AUC. The held-out values are DESCRIPTIVE: NESTOR never used them
	for any choice. Columns: label, transformation, sampling, FS, ML, inner_score, test_ba, test_auc.
	With probs=True also returns the held-out probabilities (pipelines x patients, same rows) and y.
	'''

	fp = pd.read_csv(os.path.join(outdir, 'full_pool_validation_predictions.tsv'), sep='\t')
	order = pd.read_csv(os.path.join(outdir, 'full_pool_validation_ptid.tsv'), sep='\t')['ptid'].astype(str).tolist()
	ptid, y = test_labels(outdir)

	if order != ptid:
		y = pd.Series(y, index=ptid).reindex(order).values

	p = parse_probs(fp['prob'])
	fp = fp.drop(columns=['prob'])
	fp['test_ba'] = balanced_accuracy(y, p)
	fp = fp.rename(columns={'roc_auc': 'test_auc'})

	keep = fp[['test_ba', 'inner_score']].notna().all(axis=1).values
	fp = fp[keep].reset_index(drop=True)

	return (fp, p[keep], np.asarray(y)) if probs else fp


def selected_labels(outdir, criterion):

	return pd.read_csv(os.path.join(outdir, f'ensemble_export.{criterion}.tsv'), sep='\t')['label'].tolist()


def save(fig, cfg, name, source=None):

	out = cfg['out']
	fig.savefig(os.path.join(out, f'{name}.pdf'), bbox_inches='tight')
	fig.savefig(os.path.join(out, f'{name}.png'), bbox_inches='tight', dpi=200)
	plt.close(fig)

	if source is not None:
		source.to_csv(os.path.join(out, f'{name}.source_data.tsv'), sep='\t', index=False)

	print(f'wrote {os.path.join(out, name)}.pdf/.png' + (' + source_data.tsv' if source is not None else ''))


def panel_label(ax, letter, x=-0.12, y=1.04):

	ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def config_arg():

	import argparse
	ap = argparse.ArgumentParser()
	ap.add_argument('-c', '--config', default='figures_config.json', help='figures_config.json')
	return ap.parse_args().config


def save_table(cfg, name, df):

	'''Supplementary table as TSV (and .xlsx when openpyxl is available).'''

	path = os.path.join(cfg['out'], name)
	df.to_csv(path + '.tsv', sep='\t', index=False)
	try:
		df.to_excel(path + '.xlsx', index=False)
		print(f'wrote {path}.tsv/.xlsx')
	except ImportError:
		print(f'wrote {path}.tsv (no openpyxl: .xlsx skipped)')


def fmt_ci(pe, lo, hi, nd=3):

	return '' if pd.isna(pe) else (f'{pe:.{nd}f}' if pd.isna(lo) else f'{pe:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]')


def repel_labels(ax, xs, ys, texts, fontsize=5, color='black', obstacles=None):

	'''Annotate points so that labels overlap neither each other nor the markers (no extra dependency):
	each label takes the first free spot among candidate positions around its point, at increasing
	distance, with a thin leader line when it is placed away from the point. Call after the axis
	limits and scales are final.'''

	fig = ax.figure
	fig.canvas.draw()
	scale = fig.dpi / 72
	pts = ax.transData.transform(np.column_stack([xs, ys]))
	obs = ax.transData.transform(np.asarray(obstacles, float)) if obstacles is not None else pts
	bbox = ax.get_window_extent()
	r = 3.5 * scale
	h = fontsize * 1.25 * scale
	boxes = [(ox - r, oy - r, ox + r, oy + r) for ox, oy in obs]

	def free(b):
		if b[0] < bbox.x0 or b[2] > bbox.x1 or b[1] < bbox.y0 or b[3] > bbox.y1:
			return False
		return all(b[2] <= c[0] or b[0] >= c[2] or b[3] <= c[1] or b[1] >= c[3] for c in boxes)

	# crowded points first
	crowd = [sum(np.hypot(*(pts[j] - pts[i])) < 40 * scale for j in range(len(pts))) for i in range(len(pts))]
	for i in sorted(range(len(pts)), key=lambda k: -crowd[k]):
		px, py = pts[i]
		w = len(texts[i]) * fontsize * 0.55 * scale
		placed = None
		for dist in (4, 9, 15, 22, 30, 40):
			d = dist * scale
			for ox, oy, ha in ((d, -h / 2 + 2 * scale, 'left'), (-d - w, -h / 2 + 2 * scale, 'right'), (d, d * 0.6, 'left'),
							   (-d - w, d * 0.6, 'right'), (d, -d * 0.6 - h, 'left'), (-d - w, -d * 0.6 - h, 'right'),
							   (-w / 2, d, 'center'), (-w / 2, -d - h, 'center')):
				b = (px + ox, py + oy, px + ox + w, py + oy + h)
				if free(b):
					placed = (b, ha, dist)
					break
			if placed:
				break
		if placed is None:
			b = (px + 4 * scale, py, px + 4 * scale + w, py + h)
			placed = (b, 'left', 4)
		b, ha, dist = placed
		boxes.append(b)
		ax_ = {'left': b[0], 'right': b[2], 'center': (b[0] + b[2]) / 2}[ha]
		off = ((ax_ - px) / scale, (b[1] - py) / scale)
		ax.annotate(texts[i], (xs[i], ys[i]), xytext=off, textcoords='offset points', fontsize=fontsize, color=color,
					ha=ha, va='bottom', arrowprops=dict(arrowstyle='-', lw=0.3, color=color, shrinkA=0, shrinkB=2.5) if dist > 4 else None)
