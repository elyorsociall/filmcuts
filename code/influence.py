"""Exploratory: leave-one-major-location-out, residual distribution, and time since previous visit for returns."""
import numpy as np, pandas as pd, json, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
c = pd.read_csv('out/cuts_plus.csv', index_col=0)
D = c[~c.excluded].copy()
for b in ['boundary', 'dialogue', 'narrator', 'ext', 'night', 'first_visit']: D[b] = D[b].astype(bool)
D['kind'] = np.where(~D.boundary, 'continuity', np.where(D.first_visit, 'first visit', 'return'))
COV = 'phash_dist + d_bright + d_lr + d_ud + base_disp + np.log(prev_dur) + dialogue + narrator + ext + night + motion_post + C(run)'
k = 'C(kind, Treatment("continuity"))[T.first visit]'
rows = []
for mj in D.major.unique():
    m = smf.ols(f'o3 ~ C(kind, Treatment("continuity")) + {COV}', D[D.major != mj]).fit(cov_type='HC3')
    rows.append((mj, m.params[k], m.pvalues[k]))
r = pd.DataFrame(rows, columns=['dropped', 'b', 'p'])
m0 = smf.ols(f'o3 ~ {COV}', D).fit(); D['res'] = m0.resid
A = 'annotations/segments/avmovie/'
s = c.sort_values(['run', 'onset']); last = {}; gaps = []; cur = None
for _, x in s.iterrows():
    if x.run != cur:  # register each segment's opening shot as a visit ending at the first cut
        cur = x.run; s0 = pd.read_csv(A + f'locations_run-{x.run}_events.tsv', sep='\t').iloc[0]
        last[(s0.major_location, s0.setting, s0.locale)] = x.film_min
    key = (x.major, x.setting, x.locale)
    if x.boundary and not x.first_visit and not x.excluded and key in last: gaps.append(x.film_min - last[key])
    last[key] = x.film_min + x.next_dur / 60
g = np.array(gaps)
out = dict(leave_one_major_out=dict(min=float(r.b.min()), max=float(r.b.max()), max_p=float(r.p.max()), n_majors=len(r)),
           median_resid=D.groupby('kind').res.median().to_dict(), frac_pos=D.groupby('kind').res.apply(lambda v: (v > 0).mean()).to_dict(),
           return_gap_min=dict(n=len(g), median=float(np.median(g)), q25=float(np.percentile(g, 25)), q75=float(np.percentile(g, 75)), frac_over_5min=float((g > 5).mean())))
json.dump(out, open('out/influence.json', 'w'), indent=1, default=float)
D[['kind', 'res', 'film_min', 'major', 'setting', 'locale', 'o3']].to_csv('out/cut_resid.csv')
print(json.dumps(out, default=lambda v: round(float(v), 3)))
