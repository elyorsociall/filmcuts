"""Exploratory: (1) does the late boundary effect (O3) survive content proxies (dialogue, narrator, int/ext)?
(2) novelty gradient: does post-cut dispersion fall with the number of shots since arriving at a locale?"""
import numpy as np, pandas as pd, json, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
A = 'annotations/segments/avmovie/'
cuts = pd.read_csv('out/cuts.csv', index_col=0)
cl = pd.read_csv('out/cut_level.csv', index_col=0)
fr = np.load('out/disp_frames.npz')

# speech proxies in 0..2 s after cut
def speech_feats(c):
    sp = SP[c.run]
    a, b = c.onset, c.onset + 2.0
    ov = sp[(sp.onset < b) & (sp.onset + sp.duration > a)]
    char = ov[ov.person != 'NARRATOR']; nar = ov[ov.person == 'NARRATOR']
    return pd.Series(dict(dialogue=len(char) > 0, narrator=len(nar) > 0))
SP = {r: (lambda d: d[d.pos == 'SENTENCE'])(pd.read_csv(A + f'speech_ad_run-{r}_events.tsv', sep='\t', usecols=[0, 1, 2, 4]))
      for r in range(1, 9)}
LOC = {r: pd.read_csv(A + f'locations_run-{r}_events.tsv', sep='\t') for r in range(1, 9)}
cuts = cuts.join(cuts.apply(speech_feats, axis=1))
cuts['ext'] = [LOC[c.run].int_or_ext.iloc[c.cut_idx] == 'ext' for _, c in cuts.iterrows()]
cuts['night'] = [LOC[c.run].time_of_day.iloc[c.cut_idx] == 'night' for _, c in cuts.iterrows()]

# shots since arrival at current locale (1 = first shot after a boundary cut)
k = []
for r in range(1, 9):
    sub = cuts[cuts.run == r]
    n = 1
    for _, c in sub.iterrows():
        n = 1 if c.boundary else n + 1
        k.append(n)
cuts['shot_in_locale'] = k

# absolute post-cut dispersion level 1.2-2.0 s (group mean), and 2.0-4.0 s where available
def level(c, a, b):
    vals = []
    for g in 'AB':
        d = fr[f'{g}{c.run}']; f0 = int(c.frame)
        lo, hi = f0 + int(a * 25), min(f0 + int(b * 25), f0 + int(c.next_dur * 25))
        if hi - lo < 10 or hi > len(d): return np.nan
        vals.append(np.nanmean(d[lo:hi]))
    return np.mean(vals)
cuts['lvl_12_20'] = [level(c, 1.2, 2.0) for _, c in cuts.iterrows()]
cuts['lvl_20_40'] = [level(c, 2.0, 4.0) for _, c in cuts.iterrows()]
for kk in ['o1', 'o2', 'o3', 'base_disp', 'jump']: cuts[kk] = cl[kk]
D = cuts[~cuts.excluded].copy()
for b in ['boundary', 'dialogue', 'narrator', 'ext', 'night']: D[b] = D[b].astype(bool)
COV = 'phash_dist + d_bright + d_lr + d_ud + base_disp + np.log(prev_dur) + C(run)'
CONTENT = ' + dialogue + narrator + ext + night + motion_post'
res = {}
for y in ['o3']:
    for name, extra in [('basic', ''), ('content', CONTENT), ('content+jump', CONTENT + ' + jump')]:
        m = smf.ols(f'{y} ~ boundary + {COV}{extra}', D).fit(cov_type='HC3')
        kx = 'boundary[T.True]'
        res[f'{y}_{name}'] = dict(b=m.params[kx], ci=m.conf_int().loc[kx].tolist(), p=m.pvalues[kx], n=int(m.nobs))
        if name == 'content':
            res['content_coefs'] = {t: dict(b=m.params[t], p=m.pvalues[t]) for t in m.params.index
                                    if t.split('[')[0] in ('dialogue', 'narrator', 'ext', 'night', 'motion_post')}
# share of boundary vs continuity with dialogue / exterior
res['proportions'] = D.groupby('boundary')[['dialogue', 'narrator', 'ext', 'night']].mean().to_dict()

# novelty gradient: absolute dispersion level vs shot position in locale (1,2,3,4+)
D['pos'] = D.shot_in_locale.clip(upper=4).astype(str)
for y in ['lvl_12_20', 'lvl_20_40']:
    dd = D.dropna(subset=[y])
    m = smf.ols(f'{y} ~ C(pos, Treatment("4")) + phash_dist + motion_post + dialogue + narrator + ext + night + C(run)',
                dd).fit(cov_type='HC3')
    res[f'gradient_{y}'] = {t.split('[T.')[1].rstrip(']'): dict(b=m.params[t], ci=m.conf_int().loc[t].tolist(), p=m.pvalues[t])
                           for t in m.params.index if t.startswith('C(pos')}
    res[f'gradient_{y}_n'] = dd.pos.value_counts().sort_index().to_dict()
    res[f'gradient_{y}_raw'] = dd.groupby('pos')[y].mean().to_dict()
    # linear trend in shots 1..3 vs later, within-locale
    m2 = smf.ols(f'{y} ~ np.log(shot_in_locale) + phash_dist + motion_post + dialogue + narrator + ext + night + C(run)',
                 dd).fit(cov_type='HC3')
    t_ = 'np.log(shot_in_locale)'
    res[f'trend_{y}'] = dict(b=m2.params[t_], ci=m2.conf_int().loc[t_].tolist(), p=m2.pvalues[t_], n=int(m2.nobs))
cuts.to_csv('out/cuts_plus.csv')
json.dump(res, open('out/content_controls.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))
