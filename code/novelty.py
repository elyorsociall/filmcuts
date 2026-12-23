"""Exploratory: first visits vs returns to a locale (adds first_visit to out/cuts_plus.csv)."""
import numpy as np, pandas as pd, json, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
c = pd.read_csv('out/cuts_plus.csv', index_col=0).sort_values(['run', 'onset'])
A = 'annotations/segments/avmovie/'  # studyforrest annotations
seen = set(); first = []; cur_run = None
for _, r in c.iterrows():
    if r.run != cur_run:  # the opening shot of each segment is not a cut but is a visit: register it
        cur_run = r.run; s0 = pd.read_csv(A + f'locations_run-{r.run}_events.tsv', sep='\t').iloc[0]
        seen.add((s0.major_location, s0.setting, s0.locale))
    key = (r.major, r.setting, r.locale); first.append(key not in seen); seen.add(key)
c['first_visit'] = first
D = c[~c.excluded].copy()
for b in ['boundary', 'dialogue', 'narrator', 'ext', 'night', 'first_visit']: D[b] = D[b].astype(bool)
B = D[D.boundary].copy()
COV = 'phash_dist + d_bright + d_lr + d_ud + base_disp + np.log(prev_dur) + dialogue + narrator + ext + night + motion_post + C(run)'
out = {}
for y in ['o3', 'lvl_12_20', 'lvl_20_40']:
    dd = B.dropna(subset=[y]); m = smf.ols(f'{y} ~ first_visit + {COV}', dd).fit(cov_type='HC3'); k = 'first_visit[T.True]'
    out[y] = dict(b=m.params[k], ci=m.conf_int().loc[k].tolist(), p=m.pvalues[k], n=int(m.nobs))
D['kind'] = np.where(~D.boundary, 'continuity', np.where(D.first_visit, 'first visit', 'return'))
for y in ['o3', 'lvl_12_20']:
    m = smf.ols(f'{y} ~ C(kind,Treatment("continuity")) + {COV}', D.dropna(subset=[y])).fit(cov_type='HC3')
    out[y + '_3lvl'] = {t.split('[T.')[1].rstrip(']'): dict(b=m.params[t], ci=m.conf_int().loc[t].tolist(), p=m.pvalues[t]) for t in m.params.index if t.startswith('C(kind')}
m = smf.ols(f'o3 ~ C(cls,Treatment("continuity")) + {COV}', D).fit(cov_type='HC3')
out['o3_graded'] = {t.split('[T.')[1].rstrip(']'): dict(b=m.params[t], p=m.pvalues[t]) for t in m.params.index if t.startswith('C(cls')}
out['kind_counts'] = D.kind.value_counts().to_dict()
json.dump(out, open('out/novelty.json', 'w'), default=float, indent=1)
c.to_csv('out/cuts_plus.csv')
print(json.dumps({k: out[k] for k in ['o3_3lvl', 'kind_counts']}, default=lambda v: round(float(v), 2)))
