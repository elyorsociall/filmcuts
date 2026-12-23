"""Exploratory checks added after internal review: early window by unit of change, first appearance of the major
location, estimate without first visits to new settings, shot position split by first visit/return, covariate balance."""
import numpy as np, pandas as pd, json, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
A = 'annotations/segments/avmovie/'
import os


c = pd.read_csv('results/cuts_plus.csv', index_col=0).sort_values(['run', 'onset'])
seen = set(); nm = []; run = None
for _, r in c.iterrows():
    if r.run != run:
        run = r.run; seen.add(pd.read_csv(A + f'locations_run-{r.run}_events.tsv', sep='\t').iloc[0].major_location)
    nm.append(r.major not in seen); seen.add(r.major)
c['major_first'] = nm
pos_first = []; cur = False
for _, r in c.iterrows():
    if r.boundary: cur = bool(r.first_visit)
    pos_first.append(cur)
c['place_is_first_visit'] = pos_first
D = c[~c.excluded].copy()
for b in ['boundary', 'dialogue', 'narrator', 'ext', 'night', 'first_visit']: D[b] = D[b].astype(bool)
D['kind'] = np.where(~D.boundary, 'continuity', np.where(D.first_visit, 'first', 'return'))
D['cell'] = np.where(D.kind == 'continuity', 'continuity', D.kind + ' | ' + D.cls)
BASE = 'phash_dist + d_bright + d_lr + d_ud + base_disp + np.log(prev_dur)'
COV = BASE + ' + dialogue + narrator + ext + night + motion_post + C(run)'
def q(m, t): return dict(b=round(float(m.params[t]), 2), ci=[round(float(x), 2) for x in m.conf_int().loc[t]], p=round(float(m.pvalues[t]), 5))
def cat(y, v, df, cov=COV):
    m = smf.ols(f'{y} ~ C({v}, Treatment("continuity")) + {cov}', df).fit(cov_type='HC3')
    return {t.split('[T.')[1][:-1]: q(m, t) for t in m.params.index if t.startswith(f'C({v}')}
out = {'early_o2_by_kind': cat('o2', 'kind', D), 'early_o2_by_cell': cat('o2', 'cell', D), 'early_o1_by_cell': cat('o1', 'cell', D)}
D['cell2'] = np.where(D.cell == 'first | new major location', np.where(D.major_first, 'major: first appearance', 'major: shown before'), D.cell)
out['major_split'] = {k: v for k, v in cat('o3', 'cell2', D).items() if k.startswith('major')}; out['major_split_n'] = D.cell2.value_counts().to_dict()
out['kind_without_first_new_setting'] = cat('o3', 'kind', D[D.cell != 'first | new setting'])
D['pos2'] = np.where(D.boundary, np.where(D.first_visit, 'arrival first', 'arrival return'), np.where(D.shot_in_locale >= 4, 'continuity', 'shot ' + D.shot_in_locale.astype(str)))
CP = 'phash_dist + motion_post + dialogue + narrator + ext + night + C(run)'
out['position_split_absolute'] = cat('lvl_12_20', 'pos2', D, CP)
out['window_2_4s_by_kind'] = cat('lvl_20_40', 'kind', D.dropna(subset=['lvl_20_40']))
out['balance'] = D.groupby('kind')[['phash_dist', 'd_bright', 'd_lr', 'd_ud', 'motion_post', 'base_disp', 'narrator', 'dialogue', 'ext']].mean().round(2).to_dict('index')
out['exterior_by_cell'] = D.groupby('cell').ext.mean().round(3).to_dict()
json.dump(out, open('results/review_checks.json', 'w'), indent=1, default=float)
for k, v in out.items(): print(k, v)
