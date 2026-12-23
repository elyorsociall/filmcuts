"""Exploratory robustness: film time, bench/Savannah removal, film halves, label-shuffle test."""
import numpy as np, pandas as pd, json, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
A = 'annotations/segments/avmovie/'  # path to studyforrest annotations
c = pd.read_csv('out/cuts_plus.csv', index_col=0)
seglen = {r: pd.read_csv(A + f'conf_visual_run-{r}_events.tsv', sep='\t').shape[0] / 25 for r in range(1, 9)}
off = np.cumsum([0] + [seglen[r] for r in range(1, 8)])
c['film_min'] = (c.run.map(dict(zip(range(1, 9), off))) + c.onset) / 60
D = c[~c.excluded].copy()
for b in ['boundary', 'dialogue', 'narrator', 'ext', 'night', 'first_visit']: D[b] = D[b].astype(bool)
D['kind'] = np.where(~D.boundary, 'continuity', np.where(D.first_visit, 'first visit', 'return'))
COV = 'phash_dist + d_bright + d_lr + d_ud + base_disp + np.log(prev_dur) + dialogue + narrator + ext + night + motion_post'
out = {}
def fitk(df, extra, label):
    m = smf.ols(f'o3 ~ C(kind,Treatment("continuity")) + {COV}{extra}', df).fit(cov_type='HC3')
    out[label] = {k.split('[T.')[1].rstrip(']'): (round(m.params[k], 1), [round(x, 1) for x in m.conf_int().loc[k]], round(m.pvalues[k], 4)) for k in m.params.index if k.startswith('C(kind')}
fitk(D, ' + C(run)', 'segment FE (main)')
fitk(D, ' + film_min', 'linear film time, no segment FE')
fitk(D, ' + C(run) + film_min + I(film_min**2)', 'segment FE + quadratic film time')
fitk(D[~(D.setting == 'bench at bus stop')], ' + C(run)', 'excluding all bench cuts')
fitk(D[D.major != 'Savannah'], ' + C(run)', 'excluding Savannah frame story')
fitk(D[D.film_min < 60], ' + C(run)', 'first hour')
fitk(D[D.film_min >= 60], ' + C(run)', 'second hour')
m0 = smf.ols(f'o3 ~ {COV} + C(run)', D).fit(); res = m0.resid
B = D.boundary.values; fv = D.first_visit.values
obs = res[B & fv].mean() - res[B & ~fv].mean()
rng = np.random.default_rng(3); idx = np.where(B)[0]; lab = fv[idx].copy(); null = []
for _ in range(5000):
    rng.shuffle(lab); null.append(res.values[idx][lab].mean() - res.values[idx][~lab].mean())
out['permutation_fv_vs_return'] = dict(diff=float(obs), p=float((np.sum(np.abs(null) >= abs(obs)) + 1) / 5001), n_perm=5000)
json.dump(out, open('out/redteam.json', 'w'), indent=1, default=float)
c.to_csv('out/cuts_plus.csv')
print(json.dumps(out))
