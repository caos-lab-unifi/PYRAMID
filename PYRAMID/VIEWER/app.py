"""
PYRAMID results explorer (Streamlit app). Reads a bundle written by `PYRAMID VIEWER --export`.

Run locally:   PYRAMID VIEWER -i <bundle folder>
Run directly:  streamlit run app.py -- --bundle <bundle folder>
Online:        a streamlit_app.py that calls main('<bundle folder>')

Classification tasks (NESTOR) and time-to-event tasks (NESTOR_SURV: C-index, time-dependent AUC,
Kaplan-Meier curves of the risk groups) have their own views.

Selection is made on the inner cross-validation score (training data only); the held-out (test)
metrics of the individual pipelines are descriptive: choosing a pipeline by its test performance
would reproduce the optimism that the inner score avoids.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

AXES = [('transformation', 'Transformation'), ('sampling', 'Sampler'), ('FS', 'Feature selection'), ('classifier', 'Classifier')]
TEST_METRICS = [('roc_auc', 'ROC-AUC'), ('pr_auc', 'PR-AUC'), ('average_precision', 'Average precision'), ('balanced_accuracy', 'Balanced accuracy'),
				('sensitivity', 'Sensitivity'), ('specificity', 'Specificity'), ('PPV', 'PPV'), ('NPV', 'NPV'),
				('F1', 'F1'), ('accuracy', 'Accuracy'), ('brier_score', 'Brier score')]
CRIT_LABEL = {'top1': 'top1 ensemble', 'top5': 'top5 ensemble', 'top10': 'top10 ensemble', 'one-se': 'one-SE model'}
NOTE = ('Pipelines are ranked by the **inner cross-validation score** (training data only), the score NESTOR '
		'selects on. Test metrics of individual pipelines are **descriptive**: picking the pipeline that looks best '
		'on the test set would overestimate its performance.')


def load_task(bundle, task):

	d = os.path.join(bundle, task)
	pipes = pd.read_csv(os.path.join(d, 'pipelines.tsv.gz'), sep='\t')
	ens = pd.read_csv(os.path.join(d, 'ensembles.tsv.gz'), sep='\t')
	c = np.load(os.path.join(d, 'curves.npz'))
	with open(os.path.join(d, 'info.json')) as fh:
		info = json.load(fh)
	f = os.path.join(d, 'features.tsv.gz')
	feats = pd.read_csv(f, sep='\t') if os.path.exists(f) else pd.DataFrame(columns=['label', 'feature', 'coefficient'])
	return pipes, ens, {k: c[k] for k in c.files}, info, feats


# ------------------------------------------------------------ survival ---

SURV_AXES = [('transformation', 'Transformation'), ('FS', 'Feature selection'), ('model', 'Survival model')]
SURV_NOTE = ('Pipelines are ranked by the **inner cross-validation C-index** (training data only), the score NESTOR_SURV '
			 'selects on. Test metrics of individual pipelines are **descriptive**: picking the pipeline that looks best '
			 'on the test set would overestimate its performance.')
KIND_LABEL = {'radiomics': 'radiomics', 'clinical': 'clinical model', 'clinical+radiomics': 'clinical + radiomic score'}


def load_surv_task(bundle, task):

	d = os.path.join(bundle, task)
	def r(n):
		try:
			return pd.read_csv(os.path.join(d, f'{n}.tsv.gz'), sep='\t')
		except pd.errors.EmptyDataError:   # e.g. no clinical comparison
			return pd.DataFrame()
	with open(os.path.join(d, 'info.json')) as fh:
		info = json.load(fh)
	k = np.load(os.path.join(d, 'km.npz'))
	return ({n: r(n) for n in ('pipelines', 'models', 'comparisons', 'groups', 'sweep', 'members', 'features')},
			{n: k[n] for n in k.files}, info)


def surv_metrics(info):

	return [('c_harrell', "Harrell's C"), ('c_uno', f"Uno's C (τ = {info['tau']:g})")] + \
		   [(f'auc_t{t:g}', f'AUC at t = {t:g}') for t in info['time_points']]


def survival_view(st, go, px, task, info, t, km, manifest):

	pipes, models, comps, groups, sweep, members, feats = (t[n] for n in ('pipelines', 'models', 'comparisons', 'groups', 'sweep', 'members', 'features'))
	METRICS = surv_metrics(info)
	MNAME = dict(METRICS)
	primary = info['primary_criterion']
	page = st.sidebar.radio('View', ['Overview', 'Pipelines', 'Top models', 'Archetype risk groups', 'Components'], key=f'{task}-page')

	st.sidebar.markdown('**Filter the pipelines**')
	mask = np.ones(len(pipes), dtype=bool)
	for col, name in SURV_AXES:
		values = sorted(pipes[col].dropna().astype(str).unique())
		chosen = st.sidebar.multiselect(name, values, default=values, key=f'{task}-{col}')
		mask &= pipes[col].astype(str).isin(chosen).values
	sel = pipes[mask].copy()
	st.sidebar.caption(f'{mask.sum():,} of {len(pipes):,} pipelines selected. The filters apply to the pipeline views; '
					   'the models selected by NESTOR_SURV do not depend on them.')
	top1 = set(members.loc[members['criterion'] == primary, 'label'].astype(str)) if len(members) else set()
	pipes['in_top1'] = pipes['label'].isin(top1)
	sel['in_top1'] = sel['label'].isin(top1)
	rad = models[(models['kind'] == 'radiomics') & (models['test_subset'].fillna('all') == 'all')] if len(models) else models

	def ci_txt(r, k):
		v = r.get(k, np.nan)
		lo, hi = r.get(f'{k}_ci_low', np.nan), r.get(f'{k}_ci_high', np.nan)
		return '–' if pd.isna(v) else (f'{v:.3f} [{lo:.3f}, {hi:.3f}]' if pd.notna(lo) else f'{v:.3f}')

	def forest(rows, names, title):
		# one row per model, the metrics side by side within the row (dodged), with the 95% CI when available
		fig = go.Figure()
		n = len(METRICS)
		step = min(0.7 / max(n - 1, 1), 0.2)
		for j, (k, lab) in enumerate(METRICS):
			x = [r.get(k, np.nan) for r in rows]
			lo = [r.get(k, np.nan) - r.get(f'{k}_ci_low', np.nan) for r in rows]
			hi = [r.get(f'{k}_ci_high', np.nan) - r.get(k, np.nan) for r in rows]
			y = [i + (j - (n - 1) / 2) * step for i in range(len(rows))]
			fig.add_trace(go.Scatter(x=x, y=y, mode='markers', name=lab, customdata=names,
									 hovertemplate='%{customdata}<br>' + lab + ': %{x:.3f}<extra></extra>',
									 error_x=dict(type='data', array=hi, arrayminus=lo, thickness=1.2, width=0),
									 marker=dict(size=8)))
		for i in range(len(rows) - 1):
			fig.add_hline(y=i + 0.5, line=dict(color='#eeeeee', width=1))
		fig.add_vline(x=0.5, line=dict(color='lightgrey', dash='dot'))
		fig.update_layout(height=110 + 16 * n * len(rows), margin=dict(l=10, r=10, t=40, b=10), title=dict(text=title, font=dict(size=13)),
						  xaxis=dict(title='value (test set)'),
						  yaxis=dict(tickvals=list(range(len(rows))), ticktext=list(names), autorange='reversed', showgrid=False, zeroline=False),
						  legend=dict(font=dict(size=10)))
		return fig

	def metric_table(df, label_col):
		out = pd.DataFrame({'model': df[label_col]})
		for k, lab in METRICS:
			out[lab] = [round(float(v), 3) if pd.notna(v) else np.nan for v in df.get(k, pd.Series(np.nan, index=df.index))]
		return out

	def pipeline_vs_top1(rows, key):
		rows = rows[rows['has_test_metrics']]
		if rows.empty:
			st.info('The chosen pipelines have no test metrics.')
			return
		recs = [r for _, r in rows.iterrows()]
		names = list(rows['label'])
		ref = rad[rad['criterion'] == primary]
		if len(ref):
			recs.append(ref.iloc[0])
			names.append(f'{primary} model (selected)')
		st.plotly_chart(forest(recs, names, 'Test metrics (pipelines: point estimates, descriptive; selected model: bootstrap 95% CI)'),
						use_container_width=True, key=f'{key}-forest')

	# ------------------------------------------------------------ overview ---
	if page == 'Overview':
		st.header(task)
		c = st.columns(5)
		c[0].metric('Test patients', info['n_test'])
		c[1].metric('Events in the test set', info['n_test_events'])
		c[2].metric('Training patients', info['n_train'])
		c[3].metric('Events in training', info['n_train_events'])
		c[4].metric('Pipelines evaluated', f"{info['n_pipelines']:,}")
		st.info(SURV_NOTE)
		st.subheader('Models selected by NESTOR_SURV (on the inner score only)')
		if rad.empty:
			st.warning('No selected model in this bundle.')
		else:
			nm = members.groupby('criterion').size() if len(members) else pd.Series(dtype=int)
			tab = pd.DataFrame({'model': [CRIT_LABEL.get(r['criterion'], r['criterion']) + (' (primary)' if r['criterion'] == primary else '')
										  for _, r in rad.iterrows()],
								'pipelines': [int(nm.get(r['criterion'], 0)) for _, r in rad.iterrows()],
								**{lab: [ci_txt(r, k) for _, r in rad.iterrows()] for k, lab in METRICS}})
			st.dataframe(tab, hide_index=True)
			st.caption('Test set; in brackets the patient-bootstrap 95% CI computed by NESTOR_SURV. The risk of an ensemble is '
					   'the mean of its members\' risks, each standardized on its out-of-fold training risk. High / Low risk '
					   'groups and Kaplan-Meier curves: view **Archetype risk groups**.')
			st.plotly_chart(forest([r for _, r in rad.iterrows()], [CRIT_LABEL.get(r['criterion'], r['criterion']) for _, r in rad.iterrows()],
								   'Selected models (bootstrap 95% CI)'), use_container_width=True, key='surv-sel')
		clin = models[models['test_subset'] == 'clinical_complete'] if len(models) else models
		if len(clin):
			st.subheader('Comparison with the clinical reference model')
			st.caption('Clinical model fitted on the training set only (separate run of the same search with the clinical '
					   'covariates); patients with complete clinical covariates. Differences: paired bootstrap on the same '
					   'resampled patients.')
			crit = st.selectbox('Radiomic model', [c for c in CRIT_LABEL if c in set(clin['criterion'].dropna())],
								format_func=CRIT_LABEL.get, key='surv-clin-crit')
			pick = clin[(clin['kind'] == 'clinical') | (clin['criterion'] == crit)]
			order = {'clinical': 0, 'radiomics': 1, 'clinical+radiomics': 2}
			pick = pick.assign(o=pick['kind'].map(order)).sort_values('o')
			names = [KIND_LABEL.get(k, k) for k in pick['kind']]
			st.plotly_chart(forest([r for _, r in pick.iterrows()], names, f'Clinical versus radiomic ({CRIT_LABEL.get(crit, crit)}) models'),
							use_container_width=True, key='surv-clin')
			if len(comps):
				d = comps[comps['criterion'] == crit].copy()
				d['model'] = d['model'].str.replace(r'@clinical_complete$', '', regex=True).str.replace(f'_{crit}', '', regex=False).map(KIND_LABEL).fillna(d['model'])
				d['metric'] = d['metric'].map(MNAME).fillna(d['metric'])
				d['bootstrap_p'] = [('< 0.001' if v < 0.001 else f'{v:.3f}') if pd.notna(v) else '–' for v in d['bootstrap_p']]
				d['difference [95% CI]'] = [f'{v:+.3f} [{lo:+.3f}, {hi:+.3f}]' for v, lo, hi in zip(d['difference'], d['ci_low'], d['ci_high'])]
				st.dataframe(d[['model', 'metric', 'model_value', 'reference_value', 'difference [95% CI]', 'bootstrap_p']]
							 .rename(columns={'model': 'compared model', 'model_value': 'value', 'reference_value': 'clinical model'}).round(3),
							 hide_index=True)
		if len(members):
			with st.expander('Members of the selected models (components, chosen hyperparameters, selected features)'):
				crit = st.selectbox('Model', [c for c in CRIT_LABEL if c in set(members['criterion'])], format_func=CRIT_LABEL.get, key='surv-mem')
				m = members[members['criterion'] == crit]
				st.dataframe(m.drop(columns='criterion').round(4), hide_index=True)
				f = feats[feats['label'].isin(m['label'])]
				if len(m) == 1 and len(f):
					st.caption(f'Selected features of the final model ({len(f)}); weight = ' + str(f['weight_kind'].iloc[0] or '–'))
					st.dataframe(f[['feature', 'weight']].round(4), hide_index=True, height=min(35 * len(f) + 40, 400))
				elif len(f):
					cnt = f.groupby('feature')['label'].nunique().rename('pipelines').sort_values(ascending=False).reset_index()
					cnt['% of pipelines'] = (100 * cnt['pipelines'] / len(m)).round(1)
					st.caption(f'Features selected by the {len(m)} pipelines of the model ({len(cnt)} distinct)')
					st.dataframe(cnt, hide_index=True, height=min(35 * len(cnt) + 40, 400))

	# ----------------------------------------------------------- pipelines ---
	elif page == 'Pipelines':
		st.header(f'{task}: pipelines')
		st.info(SURV_NOTE)
		if sel.empty:
			st.warning('No pipeline matches the filters.')
			return
		metric = st.selectbox('Test metric to show (descriptive)', [k for k, _ in METRICS], format_func=MNAME.get, key='surv-pm')
		a, b = st.columns(2)
		dist = pd.concat([pipes.assign(group='all pipelines'), sel.assign(group='selected')])
		a.plotly_chart(px.histogram(dist, x='inner_score', color='group', barmode='overlay', histnorm='probability density', nbins=30,
									title='Inner C-index (training CV)').update_layout(height=360), use_container_width=True)
		b.plotly_chart(px.histogram(dist[dist['has_test_metrics']], x=metric, color='group', barmode='overlay', histnorm='probability density',
									nbins=30, title=f'{MNAME[metric]} on the test set (descriptive)').update_layout(height=360), use_container_width=True)
		sc = sel[sel['has_test_metrics']].copy()
		sc['set'] = np.where(sc['in_top1'], f'{primary} member', 'selected')
		fig = px.scatter(sc, x='inner_score', y=metric, color='set', hover_name='label', opacity=0.7,
						 color_discrete_map={'selected': '#9e9e9e', f'{primary} member': '#0072B2'}, title='Inner score versus test performance',
						 labels={'inner_score': 'Inner C-index (training CV)', metric: f'{MNAME[metric]} (test, descriptive)'})
		st.plotly_chart(fig.update_layout(height=420), use_container_width=True)
		st.markdown('**Selected pipelines, ranked by inner score** – tick rows to compare them with the selected model')
		table = sel.sort_values('inner_score', ascending=False)
		cols = [c for c in ['rank_inner', 'label', 'transformation', 'FS', 'model', 'inner_score', 'inner_score_sd', 'n_features']
				+ [k for k, _ in METRICS] if c in table.columns]
		event = st.dataframe(table[cols].round(3), hide_index=True, on_select='rerun', selection_mode='multi-row', height=380)
		picked = event.selection.rows if event and event.selection else []
		if picked:
			pipeline_vs_top1(table.iloc[picked], 'surv-pipes')

	# ---------------------------------------------------------- top models ---
	elif page == 'Top models':
		st.header(f'{task}: top pipelines by inner score')
		st.info(SURV_NOTE)
		if sel.empty:
			st.warning('No pipeline matches the filters.')
			return
		k = st.slider('Number of top pipelines (by inner score, within the filters)', 1, int(min(30, len(sel))), int(min(5, len(sel))))
		top = sel.sort_values('inner_score', ascending=False).head(k)
		cols = [c for c in ['rank_inner', 'label', 'inner_score', 'inner_score_sd', 'n_features'] + [m for m, _ in METRICS] if c in top.columns]
		st.dataframe(top[cols].round(3), hide_index=True)
		pipeline_vs_top1(top, 'surv-top')

	# --------------------------------------------------------- risk groups ---
	elif page == 'Archetype risk groups':
		st.header(f'{task}: archetype risk groups')
		st.info('High / Low risk groups of the test patients: the threshold on the high-risk weight was chosen on the '
				'training set only and applied once to the test set.')
		keys = [str(x) for x in km['keys']]
		crits = [c for c in CRIT_LABEL if f'{c}|High Risk' in keys]
		if not crits:
			st.warning('No risk groups in this bundle (NESTOR_SURV run without --archetypes).')
			return
		crit = st.selectbox('Model', crits, index=crits.index(primary) if primary in crits else 0, format_func=CRIT_LABEL.get, key='surv-km')
		g = groups[groups['criterion'] == crit].iloc[0] if len(groups) else None
		if g is not None:
			c = st.columns(4)
			c[0].metric('Threshold (training)', f"{g['aa_threshold_train']:.2f}")
			c[1].metric('High / Low risk (test)', f"{int(g['n_high_test'])} / {int(g['n_low_test'])}")
			if pd.notna(g.get('hr_high_vs_low', np.nan)):
				c[2].metric('HR high vs low (test)', f"{g['hr_high_vs_low']:.2f}")
				c[2].caption(f"95% CI {g['hr_high_vs_low_ci_low']:.2f} – {g['hr_high_vs_low_ci_high']:.2f}")
			if pd.notna(g.get('logrank_p_test', np.nan)):
				c[3].metric('Log-rank p (test)', f"{g['logrank_p_test']:.2g}")
		fig = go.Figure()
		colors = {'High Risk': '#D55E00', 'Low Risk': '#0072B2'}
		grid = km['grid']
		for grp in ('High Risk', 'Low Risk'):
			key = f'{crit}|{grp}'
			if key not in keys:
				continue
			s, lo, hi = km['km'][keys.index(key)]
			ok = ~np.isnan(s)
			fig.add_trace(go.Scatter(x=np.r_[grid[ok], grid[ok][::-1]], y=np.r_[hi[ok], lo[ok][::-1]], fill='toself', line=dict(width=0),
									 fillcolor=colors[grp], opacity=0.15, showlegend=False, hoverinfo='skip'))
			fig.add_trace(go.Scatter(x=grid[ok], y=s[ok], mode='lines', name=grp, line=dict(color=colors[grp], width=2.5, shape='hv')))
		fig.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10), title=dict(text='Kaplan-Meier curves (test set, 95% CI)', font=dict(size=13)),
						  xaxis=dict(title='Time'), yaxis=dict(range=[0, 1.02], title='Survival probability'),
						  legend=dict(font=dict(size=11), x=0.02, y=0.05, xanchor='left', yanchor='bottom', bgcolor='rgba(255,255,255,0.7)'))
		left, right = st.columns([1, 1], gap='large')
		left.plotly_chart(fig, use_container_width=True, key='surv-kmfig')
		rows = [k for k in keys if k.startswith(f'{crit}|')]
		ar = pd.DataFrame([km['at_risk'][keys.index(k)] for k in rows], index=[k.split('|')[1] for k in rows],
						  columns=[str(int(x)) for x in km['at_risk_times']])
		left.caption('Patients at risk (test set) at each time')
		left.dataframe(ar)
		sw = sweep[sweep['criterion'] == crit] if len(sweep) else sweep
		if len(sw):
			fig = go.Figure()
			if 'hr' in sw.columns and sw['hr'].notna().any():
				fig.add_trace(go.Scatter(x=sw['threshold'], y=sw['hr'], mode='lines+markers', name='HR high vs low (training)',
										 error_y=dict(type='data', array=sw['hr_ci_high'] - sw['hr'], arrayminus=sw['hr'] - sw['hr_ci_low'], thickness=1)))
			fig.add_trace(go.Scatter(x=sw['threshold'], y=-np.log10(sw['logrank_p'].clip(lower=1e-300)), mode='lines+markers',
									 name='−log10 log-rank p (training)', yaxis='y2', line=dict(dash='dot')))
			if g is not None:
				fig.add_vline(x=float(g['aa_threshold_train']), line=dict(color='grey', dash='dash'),
							  annotation_text=f"chosen ({g.get('aa_criterion', 'logrank')})")
			fig.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10), title=dict(text='Choice of the threshold (training set)', font=dict(size=13)),
							  xaxis=dict(title='Threshold on the high-risk weight'),
							  yaxis=dict(title='HR (95% CI, log scale)', type='log'), yaxis2=dict(title='−log10 p', overlaying='y', side='right', showgrid=False),
							  legend=dict(font=dict(size=10), x=0.02, y=0.98, xanchor='left', yanchor='top', bgcolor='rgba(255,255,255,0.7)'))
			right.plotly_chart(fig, use_container_width=True, key='surv-sweep')
			right.caption('Training set only: the test patients play no part in the choice of the threshold.')

	# ---------------------------------------------------------- components ---
	elif page == 'Components':
		st.header(f'{task}: effect of each pipeline component')
		st.info('Inner C-index (training data only) of the selected pipelines, by component.')
		for col, name in SURV_AXES:
			order = sel.groupby(col)['inner_score'].median().sort_values().index.tolist()
			fig = px.box(sel, x=col, y='inner_score', category_orders={col: order}, points='all', title=name)
			fig.update_layout(height=340, xaxis_title='', yaxis_title='Inner C-index')
			st.plotly_chart(fig, use_container_width=True)

	st.sidebar.markdown('---')
	st.sidebar.caption(f"PYRAMID {manifest.get('pyramid_version', '')} · bundle created {manifest.get('created', '')}. "
					   'Aggregate metrics only: no risk scores, survival times or patient data.')


def main(bundle):

	import streamlit as st
	import plotly.graph_objects as go
	import plotly.express as px

	st.set_page_config(page_title='PYRAMID explorer', layout='wide')

	with open(os.path.join(bundle, 'manifest.json')) as fh:
		manifest = json.load(fh)

	@st.cache_data(show_spinner=False)
	def cached(task):
		return load_task(bundle, task)

	@st.cache_data(show_spinner=False)
	def cached_surv(task):
		return load_surv_task(bundle, task)

	grids = {}
	if os.path.exists(os.path.join(bundle, 'params.json')):
		with open(os.path.join(bundle, 'params.json')) as fh:
			grids = json.load(fh)

	# ------------------------------------------------------------- sidebar ---
	st.sidebar.title('PYRAMID explorer')
	task = st.sidebar.selectbox('Dataset', manifest['tasks'])
	if manifest.get('kinds', {}).get(task) == 'survival':
		t, km, info = cached_surv(task)
		survival_view(st, go, px, task, info, t, km, manifest)
		return
	pipes, ens, curves, info, feats = cached(task)
	thr_pos = {int(i): k for k, i in enumerate(curves.get('thr_idx', []))}
	grid = curves['grid']
	page = st.sidebar.radio('View', ['Overview', 'Pipelines', 'Top models', 'Components'])

	st.sidebar.markdown('**Filter the pipelines**')
	mask = np.ones(len(pipes), dtype=bool)
	for col, name in AXES:
		values = sorted(pipes[col].dropna().astype(str).unique())
		chosen = st.sidebar.multiselect(name, values, default=values, key=f'{task}-{col}')
		mask &= pipes[col].astype(str).isin(chosen).values
	sel = pipes[mask].copy()
	st.sidebar.caption(f'{mask.sum():,} of {len(pipes):,} pipelines selected. The filters apply to every view; '
					   'the models selected by NESTOR (Overview) do not depend on them.')
	filtered = mask.sum() < len(pipes)

	top1 = set(str(ens.loc[ens['criterion'] == 'top1', 'members'].iloc[0]).split(';')) if (ens['criterion'] == 'top1').any() else set()
	pipes['in_top1'] = pipes['label'].isin(top1)
	sel['in_top1'] = sel['label'].isin(top1)

	def fmt_table(df, cols):
		out = df[cols].copy()
		for c in out.columns:
			if out[c].dtype.kind == 'f':
				out[c] = out[c].round(3)
		return out

	def curve_fig(kind, items):
		'''items: list of (name, y values on the grid, dash).'''
		fig = go.Figure()
		if kind == 'roc':
			fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(color='lightgrey', dash='dot'), showlegend=False))
		for name, yv, dash in items:
			fig.add_trace(go.Scatter(x=grid, y=yv, mode='lines', name=name, line=dict(dash=dash, width=2)))
		fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), legend=dict(font=dict(size=10)),
						  xaxis_title='False positive rate' if kind == 'roc' else 'Recall',
						  yaxis_title='True positive rate' if kind == 'roc' else 'Precision',
						  xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1.02]))
		if kind == 'pr':
			prev = info['n_test_positive'] / info['n_test']
			fig.add_hline(y=prev, line=dict(color='lightgrey', dash='dot'), annotation_text=f'prevalence {prev:.2f}')
		return fig

	STATIC = {'displayModeBar': False, 'scrollZoom': False}
	METRIC_DOTS = [('sensitivity', 'Sensitivity'), ('specificity', 'Specificity'), ('PPV', 'PPV'), ('NPV', 'NPV'),
				   ('F1', 'F1'), ('balanced_accuracy', 'Balanced acc.'), ('accuracy', 'Accuracy'),
				   ('roc_auc', 'ROC-AUC'), ('pr_auc', 'PR-AUC'), ('average_precision', 'AP')]
	PALETTE = px.colors.qualitative.Plotly

	def confusion_fig(r, title):
		z = [[r['TN'], r['FP']], [r['FN'], r['TP']]]
		fig = px.imshow(z, text_auto=True, color_continuous_scale='Blues', x=['predicted 0', 'predicted 1'], y=['true 0', 'true 1'])
		fig.update_layout(height=260, width=300, margin=dict(l=10, r=10, t=40, b=10), title=dict(text=title, font=dict(size=12)),
						  coloraxis_showscale=False, dragmode=False)
		fig.update_xaxes(fixedrange=True)
		fig.update_yaxes(fixedrange=True)
		return fig

	def dots_fig(models):
		# one row per metric; models side by side within the row (dodged), so equal values do not hide each other
		fig = go.Figure()
		names = [n for _, n in METRIC_DOTS]
		n = len(models)
		step = min(0.7 / max(n - 1, 1), 0.18)
		for j, m in enumerate(models):
			vals = [m['row'].get(k, np.nan) for k, _ in METRIC_DOTS]
			y = [i + (j - (n - 1) / 2) * step for i in range(len(names))]
			fig.add_trace(go.Scatter(x=vals, y=y, mode='markers', name=m['name'], customdata=names,
									 hovertemplate='%{customdata}: %{x:.3f}<extra>' + m['name'] + '</extra>',
									 marker=dict(size=9 if m['dash'] == 'solid' else 10, symbol='circle' if m['dash'] == 'solid' else 'diamond-open',
												 color=PALETTE[j % len(PALETTE)])))
		for i in range(len(names) - 1):
			fig.add_hline(y=i + 0.5, line=dict(color='#eeeeee', width=1))
		fig.update_layout(height=40 * len(names) + 90 + 4 * len(names) * max(n - 4, 0), margin=dict(l=10, r=10, t=30, b=10),
						  xaxis=dict(range=[0, 1.02], title='value (test set)'),
						  yaxis=dict(tickvals=list(range(len(names))), ticktext=names, autorange='reversed', showgrid=False, zeroline=False),
						  legend=dict(font=dict(size=10)))
		return fig

	def radar_fig(models):
		keys = [k for k, _ in METRIC_DOTS]
		names = [n for _, n in METRIC_DOTS]
		fig = go.Figure()
		for j, m in enumerate(models):
			vals = [m['row'].get(k, np.nan) for k in keys]
			fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], name=m['name'], fill='none',
										  line=dict(color=PALETTE[j % len(PALETTE)], dash=m['dash'])))
		fig.update_layout(height=450, margin=dict(l=90, r=90, t=40, b=40), polar=dict(radialaxis=dict(range=[0, 1])),
						  legend=dict(font=dict(size=10)))
		return fig

	def calibration_fig(models):
		fig = go.Figure()
		fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(color='lightgrey', dash='dot'), showlegend=False))
		for j, m in enumerate(models):
			c = m['cal']
			ok = ~np.isnan(c[:, 0])
			fig.add_trace(go.Scatter(x=c[ok, 0], y=c[ok, 1], mode='lines+markers', name=f"{m['name']} (Brier {m['row']['brier_score']:.3f})",
									 marker=dict(size=np.clip(4 + np.sqrt(c[ok, 2]), 5, 18), color=PALETTE[j % len(PALETTE)]),
									 line=dict(dash=m['dash'], color=PALETTE[j % len(PALETTE)]),
									 customdata=c[ok, 2], hovertemplate='predicted %{x:.2f}<br>observed %{y:.2f}<br>patients %{customdata:.0f}'))
		fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(range=[0, 1], title='Mean predicted probability'),
						  yaxis=dict(range=[0, 1.02], title='Observed fraction of positives'), legend=dict(font=dict(size=10)))
		return fig

	def threshold_fig(models, metric):
		tg = curves['thr_grid']
		labels = list(curves['thr_metrics'])
		fig = go.Figure()
		if len(models) == 1:   # one model: all the metrics
			for k, name in enumerate(labels):
				fig.add_trace(go.Scatter(x=tg, y=models[0]['thr'][k], mode='lines', name=name))
		else:                  # several models: one metric
			k = labels.index(metric)
			for j, m in enumerate(models):
				fig.add_trace(go.Scatter(x=tg, y=m['thr'][k], mode='lines', name=m['name'], line=dict(dash=m['dash'], color=PALETTE[j % len(PALETTE)])))
		fig.add_vline(x=info['threshold'], line=dict(color='lightgrey', dash='dot'), annotation_text=f"threshold {info['threshold']}")
		fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(range=[0, 1], title='Classification threshold'),
						  yaxis=dict(range=[0, 1.02], title='value (test set)'), legend=dict(font=dict(size=10)))
		return fig

	def show_models(models, key):
		"""Tabs of plots for a list of models: dicts with name, row (metrics), roc, pr, cal, thr (or None), dash, label."""
		tabs = st.tabs(['Curves', 'Metrics', 'Calibration', 'Metrics vs threshold', 'Confusion matrices', 'Features and grid'])
		with tabs[0]:
			a, b = st.columns(2)
			a.markdown('**ROC curve (test set)**')
			a.plotly_chart(curve_fig('roc', [(f"{m['name']} (AUC {m['row']['roc_auc']:.2f})", m['roc'], m['dash']) for m in models]), use_container_width=True, key=f'{key}-roc')
			b.markdown('**Precision-recall curve (test set)**')
			b.plotly_chart(curve_fig('pr', [(f"{m['name']} (PR-AUC {m['row']['pr_auc']:.2f}, AP {m['row'].get('average_precision', np.nan):.2f})", m['pr'], m['dash']) for m in models]),
						   use_container_width=True, key=f'{key}-pr')
		with tabs[1]:
			a, b = st.columns(2)
			a.markdown(f"**All metrics (threshold {info['threshold']} for the threshold-dependent ones)**")
			a.plotly_chart(dots_fig(models), use_container_width=True, key=f'{key}-dots')
			b.markdown('**Radar view of the same metrics**')
			b.plotly_chart(radar_fig(models), use_container_width=True, key=f'{key}-radar')
			b.caption('The shape of a radar plot depends on the order of the axes: compare exact values in the dot plot and the table.')
			st.dataframe(pd.DataFrame([{'model': m['name'], **{n: round(float(m['row'].get(k, np.nan)), 3) for k, n in METRIC_DOTS},
										'Brier': round(float(m['row']['brier_score']), 3)} for m in models]), hide_index=True)
		with tabs[2]:
			st.markdown('**Calibration (test set, 10 bins of predicted probability; marker size = patients in the bin)**')
			st.plotly_chart(calibration_fig(models), use_container_width=True, key=f'{key}-cal')
		with tabs[3]:
			avail = [m for m in models if m.get('thr') is not None]
			missing = [m['name'] for m in models if m.get('thr') is None]
			if not avail:
				st.info('Metrics versus threshold are stored for the selected models and the 50 best pipelines by inner score only.')
			else:
				metric = 'F1'
				if len(avail) > 1:
					metric = st.selectbox('Metric', list(curves['thr_metrics']), index=list(curves['thr_metrics']).index('F1'), key=f'{key}-thrm')
				st.plotly_chart(threshold_fig(avail, metric), use_container_width=True, key=f'{key}-thr')
				if missing:
					st.caption('Not available (stored for the selected models and the 50 best pipelines by inner score only): ' + ', '.join(missing))
		with tabs[4]:
			st.markdown(f"**Confusion matrices (test set, threshold {info['threshold']})**")
			cols = st.columns(min(4, len(models)))
			for j, m in enumerate(models[:8]):
				cols[j % len(cols)].plotly_chart(confusion_fig(m['row'], m['name']), use_container_width=False, config=STATIC, key=f'{key}-cm{j}')
		with tabs[5]:
			shown = False
			for j, m in enumerate(models):
				labels = [m['label']] if m.get('label') else [x for x in str(m['row'].get('members', '')).split(';') if x and x != 'nan']
				if not labels:
					continue
				shown = True
				single = len(labels) == 1
				with st.expander(m['name'] + ('' if single else f' ({len(labels)} pipelines)'), expanded=single and len(models) <= 3):
					a, b = st.columns(2)
					f = feats[feats['label'].isin(labels)]
					if not len(f):
						a.caption('Selected features are stored for the members of the selected models (top1, top5, top10, one-SE) only.')
					elif single:
						a.caption(f'Selected features ({len(f)})')
						cols_f = [c for c in ('feature', 'coefficient') if c in f.columns and f[c].notna().any()]
						a.dataframe(f[cols_f], hide_index=True, height=min(35 * len(f) + 40, 300))
					else:
						cnt = (f.groupby('feature')['label'].nunique().rename('pipelines').sort_values(ascending=False).reset_index())
						cnt['% of pipelines'] = (100 * cnt['pipelines'] / len(labels)).round(1)
						a.caption(f'Features selected by the {len(labels)} pipelines of the model ({len(cnt)} distinct), by how many pipelines select them')
						a.dataframe(cnt, hide_index=True, height=min(35 * len(cnt) + 40, 400))
					clfs = pd.Series([x.split('__')[-1] for x in labels]).value_counts()
					if not single:
						b.caption('Classifiers of the pipelines')
						b.dataframe(clfs.rename_axis('classifier').reset_index(name='pipelines'), hide_index=True)
					known = [c for c in clfs.index if c in grids]
					if known:
						b.caption('Hyperparameter values explored by the search (not the values chosen)')
						for c in known:
							b.markdown(f'*{c}*')
							b.json(grids[c], expanded=single)
					elif not grids:
						b.caption('Hyperparameter grids: export the bundle with -j <parameters JSON> to show them.')
			if not shown:
				st.info('No pipeline information for these models.')

	def pipeline_models(rows):
		out = []
		for i, r in rows[rows['has_test_metrics']].iterrows():
			out.append({'name': r['label'], 'label': r['label'], 'row': r, 'roc': curves['roc'][i], 'pr': curves['pr'][i],
						'cal': curves['cal'][i] if 'cal' in curves else np.full((10, 3), np.nan),
						'thr': curves['thr'][thr_pos[i]] if i in thr_pos else None, 'dash': 'solid'})
		return out

	def ensemble_models(criteria=None):
		out = []
		for k, r in ens.reset_index(drop=True).iterrows():
			if criteria and r['criterion'] not in criteria:
				continue
			out.append({'name': CRIT_LABEL.get(r['criterion'], r['criterion']), 'label': None, 'row': r, 'roc': curves['ens_roc'][k],
						'pr': curves['ens_pr'][k], 'cal': curves['ens_cal'][k] if 'ens_cal' in curves else np.full((10, 3), np.nan),
						'thr': curves['ens_thr'][k] if 'ens_thr' in curves else None, 'dash': 'dash'})
		return out

	def pipeline_details(rows, key):
		"""Plots of the given pipeline rows next to the top1 ensemble."""
		models = pipeline_models(rows)
		if not models:
			st.info('The chosen pipelines have no test metrics (no predicted probabilities in the pool, e.g. Perceptron).')
			return
		show_models(models + ensemble_models(['top1']), key)

	# ------------------------------------------------------------ overview ---
	if page == 'Overview':
		st.header(task)
		c = st.columns(4)
		c[0].metric('Test patients', info['n_test'])
		c[1].metric('Positives in the test set', info['n_test_positive'])
		c[2].metric('Training patients', info.get('n_train', '–'))
		c[3].metric('Pipelines evaluated', f"{info['n_pipelines']:,}")
		st.info(NOTE)
		st.subheader('Models selected by NESTOR (on the inner score only)')
		if ens.empty:
			st.warning('No ensemble in this bundle.')
		else:
			show = ens.copy()
			show.insert(0, 'model', show['criterion'].map(CRIT_LABEL).fillna(show['criterion']))
			for m in ('roc_auc', 'pr_auc', 'balanced_accuracy', 'brier_score'):
				if f'{m}_ci' in show.columns:
					show[m] = [f'{v:.3f} {ci}' for v, ci in zip(show[m], show[f'{m}_ci'])]
			cols = ['model', 'n_members', 'roc_auc', 'pr_auc', 'balanced_accuracy', 'sensitivity', 'specificity', 'brier_score']
			st.dataframe(fmt_table(show, cols), hide_index=True)
			st.caption('Held-out metrics; in brackets the patient-bootstrap 95% CI computed by NESTOR. Threshold 0.5.')
			models = ensemble_models()
			for m in models:   # one-SE is often the same pipeline as top1: dotted so both stay visible
				m['dash'] = 'dot' if m['row']['criterion'] == 'one-se' else 'solid'
			show_models(models, 'ens')

		# pipelines chosen with the filters, compared with the top1 ensemble
		if filtered:
			st.subheader(f'Pipelines matching the filters ({len(sel):,})')
			if sel.empty:
				st.warning('No pipeline matches the filters.')
			elif len(sel) <= 8:
				pipeline_details(sel.sort_values('inner_score', ascending=False), 'ovsel')
			else:
				st.caption('The 20 best by inner score; narrow the filters to at most 8 pipelines to see their curves here, '
						   'or use the Pipelines and Top models views.')
				cols = ['rank_inner', 'label', 'inner_score', 'inner_score_sd', 'n_features', 'roc_auc', 'pr_auc', 'balanced_accuracy']
				top20 = sel.sort_values('inner_score', ascending=False).head(20)
				st.dataframe(fmt_table(top20, [c for c in cols if c in top20.columns]), hide_index=True)

	# ----------------------------------------------------------- pipelines ---
	elif page == 'Pipelines':
		st.header(f'{task}: pipelines')
		st.info(NOTE)
		if sel.empty:
			st.warning('No pipeline matches the filters.')
			return
		metric = st.selectbox('Test metric to show (descriptive)', [m for m, _ in TEST_METRICS], format_func=dict(TEST_METRICS).get)
		a, b = st.columns(2)
		dist = pd.concat([pipes.assign(group='all pipelines'), sel.assign(group='selected')])
		a.plotly_chart(px.histogram(dist, x='inner_score', color='group', barmode='overlay', histnorm='probability density',
									nbins=40, title='Inner score (training CV)').update_layout(height=360), use_container_width=True)
		b.plotly_chart(px.histogram(dist[dist['has_test_metrics']], x=metric, color='group', barmode='overlay', histnorm='probability density',
									nbins=40, title=f'{dict(TEST_METRICS)[metric]} on the test set (descriptive)').update_layout(height=360),
					   use_container_width=True)
		sc = sel[sel['has_test_metrics']].copy()
		sc['set'] = np.where(sc['in_top1'], 'top1 member', 'selected')
		fig = px.scatter(sc, x='inner_score', y=metric, color='set', hover_name='label', opacity=0.6,
						 color_discrete_map={'selected': '#9e9e9e', 'top1 member': '#0072B2'},
						 title='Inner score versus test performance')
		fig.update_layout(height=420)
		st.plotly_chart(fig, use_container_width=True)
		st.markdown('**Selected pipelines, ranked by inner score** – tick rows to see their curves and confusion matrices')
		table = sel.sort_values('inner_score', ascending=False)
		cols = ['rank_inner', 'label', 'transformation', 'sampling', 'FS', 'classifier', 'inner_score', 'inner_score_sd', 'n_features', 'roc_auc', 'balanced_accuracy']
		cols = [c for c in cols if c in table.columns]
		event = st.dataframe(fmt_table(table, cols), hide_index=True, on_select='rerun', selection_mode='multi-row', height=380)
		picked = event.selection.rows if event and event.selection else []
		if picked:
			pipeline_details(table.iloc[picked], 'pipes')

	# ---------------------------------------------------------- top models ---
	elif page == 'Top models':
		st.header(f'{task}: top models by inner score')
		st.info(NOTE)
		if sel.empty:
			st.warning('No pipeline matches the filters.')
			return
		k = st.slider('Number of top pipelines (by inner score, within the filters)', 1, int(min(50, len(sel))), int(min(5, len(sel))))
		top = sel.sort_values('inner_score', ascending=False).head(k)
		cols = ['rank_inner', 'label', 'inner_score', 'inner_score_sd', 'n_features'] + [m for m, _ in TEST_METRICS]
		st.dataframe(fmt_table(top, [c for c in cols if c in top.columns]), hide_index=True)
		pipeline_details(top, 'top')

	# ---------------------------------------------------------- components ---
	elif page == 'Components':
		st.header(f'{task}: effect of each pipeline component')
		st.info('Inner score (training data only) of the selected pipelines, by component. Each box summarizes all the '
				'pipelines that share that choice, whatever the other components.')
		for col, name in AXES:
			order = sel.groupby(col)['inner_score'].median().sort_values().index.tolist()
			fig = px.box(sel, x=col, y='inner_score', category_orders={col: order}, points=False, title=name)
			fig.update_layout(height=340, xaxis_title='', yaxis_title='Inner score')
			st.plotly_chart(fig, use_container_width=True)

	st.sidebar.markdown('---')
	st.sidebar.caption(f"PYRAMID {manifest.get('pyramid_version', '')} · bundle created {manifest.get('created', '')}. "
					   'Aggregate metrics only: no predicted probabilities or patient data.')


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--bundle', required=True)
	main(ap.parse_args(sys.argv[1:]).bundle)
