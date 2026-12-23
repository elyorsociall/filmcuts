"""Exploratory: does the first-visit effect vary by size of place change or film half, and does it survive
clustering by major location and median regression?"""
import numpy as np, pandas as pd, json, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
c = pd.read_csv('results/cuts_plus.csv', index_col=0)
D = c[~c.excluded].copy()
for b in ['boundary', 'dialogue', 'narrator', 'ext', 'night', 'first_visit']: D[b] = D[b].astype(bool)
D['kind'] = np.where(~D.boundary, 'continuity', np.where(D.first_visit, 'first', 'return'))
D['cell'] = np.where(D.kind == 'continuity', 'continuity', D.kind + ' | ' + D.cls)
D['late'] = (D.film_min >= 60).astype(float)
D['fv'] = (D.kind == 'first').astype(float); D['ret'] = (D.kind == 'return').astype(float)
COV = 'phash_dist + d_bright + d_lr + d_ud + base_disp + np.log(prev_dur) + dialogue + narrator + ext + night + motion_post + C(run)'
def q(m, t): return dict(b=float(m.params[t]), ci=[float(x) for x in m.conf_int().loc[t]], p=float(m.pvalues[t]))
out = {'cell_counts': D.cell.value_counts().to_dict()}
m = smf.ols('o3 ~ C(cell, Treatment("continuity")) + ' + COV, D).fit(cov_type='HC3')
out['by_change_size'] = {t.split('[T.')[1][:-1]: q(m, t) for t in m.params.index if t.startswith('C(cell')}
m = smf.ols('o3 ~ C(cls, Treatment("continuity")) + ' + COV, D).fit(cov_type='HC3')
out['class_only'] = {t.split('[T.')[1][:-1]: q(m, t) for t in m.params.index if t.startswith('C(cls')}
B = D[D.boundary].copy()
m = smf.ols('o3 ~ first_visit + C(cls) + ' + COV, B).fit(cov_type='HC3')
out['first_minus_return_adjusted_for_change_size'] = q(m, 'first_visit[T.True]')
m = smf.ols('o3 ~ fv*late + ret*late + ' + COV, D).fit(cov_type='HC3')
out['first_visit_by_film_half_interaction'] = q(m, 'fv:late')
m = smf.ols('o3 ~ fv + ret + ' + COV, D).fit(cov_type='cluster', cov_kwds=dict(groups=pd.factorize(D.major)[0]))
out['cluster_by_major_location'] = dict(first=q(m, 'fv'), ret=q(m, 'ret'), n_clusters=int(D.major.nunique()))
r = D.assign(res=smf.ols('o3 ~ fv + ret + ' + COV, D).fit().resid).sort_values(['run', 'onset'])
out['residual_lag1_autocorr'] = float(r.groupby('run').res.apply(lambda s: s.autocorr(1)).mean())
out['baseline_spread_mean_px'] = float(D.base_disp.mean())
m = smf.quantreg('o3 ~ fv + ret + ' + COV, D).fit(q=.5)
out['median_regression'] = dict(first=q(m, 'fv'), ret=q(m, 'ret'))
json.dump(out, open('results/heterogeneity.json', 'w'), indent=1)
print(json.dumps(out, default=float))

# --- robustness of the new-setting first-visit cell: leave one major location out, trimmed, and per viewer group ---
T = 'C(cell, Treatment("continuity"))[T.first | new setting]'
F = 'o3 ~ C(cell, Treatment("continuity")) + ' + COV
loo = {mj: q(smf.ols(F, D[D.major != mj]).fit(cov_type='HC3'), T) for mj in D.loc[D.cell == 'first | new setting', 'major'].unique()}
out['new_setting_leave_one_major_out'] = dict(min=min(v['b'] for v in loo.values()), max=max(v['b'] for v in loo.values()),
    max_p=max(v['p'] for v in loo.values()), dropped_at_min=min(loo, key=lambda k: loo[k]['b']))
mq = smf.quantreg(F, D).fit(q=.5); out['new_setting_median_regression'] = q(mq, T)
B['ns'] = (B.cls == 'new setting').astype(float); B['f'] = B.first_visit.astype(float)
Bs = B[B.cls != 'time jump only']
mi = smf.ols('o3 ~ f*ns + C(cls) + ' + COV, Bs).fit(cov_type='HC3'); out['first_visit_x_new_setting_interaction'] = q(mi, 'f:ns')
import os
for g in 'AB':
    p = f'out/disp_{g}.npy'
    if not os.path.exists(p): continue
    d = np.load(p); base = np.nanmean(d[:, 50:100], 1); late = np.nanmean(d[:, 220:300], 1) - base
    Dg = D.copy(); Dg['o3'] = late[Dg.index]; Dg['base_disp'] = base[Dg.index]
    mg = smf.ols(F, Dg).fit(cov_type='HC3')
    out[f'by_change_size_group_{g}'] = {t.split('[T.')[1][:-1]: q(mg, t) for t in mg.params.index if t.startswith('C(cell')}
json.dump(out, open('results/heterogeneity.json', 'w'), indent=1)
print({k: v for k, v in out.items() if k.startswith(('new_setting', 'first_visit_x', 'by_change_size_group'))})
