"""Exploratory follow-up (added after primary results): time-resolved boundary effect up to +6 s,
using per-frame gaze. Also whole-film synchrony timeline for the results page."""
import numpy as np, pandas as pd, json, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
cuts = pd.read_csv('out/cuts.csv', index_col=0)
G = {'A': np.arange(15), 'B': np.arange(15, 30)}
COV = 'phash_dist + d_bright + d_lr + d_ud + base + np.log(prev_dur) + C(run)'

def loo_disp(x, y):
    """x,y: (viewers, frames) -> mean leave-one-out distance per frame"""
    out = []
    for i in range(len(x)):
        o = np.delete(np.arange(len(x)), i)
        out.append(np.hypot(x[i] - np.nanmedian(x[o], 0), y[i] - np.nanmedian(y[o], 0)))
    return np.nanmean(np.stack(out), 0)

disp = {g: {} for g in G}
centre = {g: {} for g in G}
for r in range(1, 9):
    f = np.load(f'out/frames_run{r}.npz'); X, Y = f['X'], f['Y']
    for g, v in G.items():
        disp[g][r] = loo_disp(X[v], Y[v])
        centre[g][r] = np.nanmean(np.hypot(X[v] - 640, Y[v] - 273), 0)

PRE, POST = 25, 150                       # frames: -1 s .. +6 s
rows = []
for ci, c in cuts.iterrows():
    if c.excluded: continue
    for g in G:
        d = disp[g][c.run]; f0 = int(c.frame)     # per-frame arrays index = frame number
        if f0 - PRE < 0 or f0 + POST > len(d): continue
        seg = d[f0 - PRE:f0 + POST].copy()
        nxt = int(round(c.next_dur * 25))
        seg[PRE + nxt:] = np.nan                  # stop at the next cut
        rows.append(dict(ci=ci, group=g, curve=seg))
curves = {}
for g in G:
    rr = [r for r in rows if r['group'] == g]
    curves[g] = (np.array([r['ci'] for r in rr]), np.stack([r['curve'] for r in rr]))

t = (np.arange(-PRE, POST) * 40)
bins = [(a, a + 400) for a in range(-1000, 6000, 400)]
coef = {}
for g, (ids, CV) in curves.items():
    base = np.nanmean(CV[:, (t >= -500) & (t < 0)], 1)
    df = cuts.loc[ids].copy(); df['base'] = base; df['boundary'] = df.boundary.astype(bool)
    out = []
    for a, b in bins:
        y = np.nanmean(CV[:, (t >= a) & (t < b)], 1) - base
        dd = df.assign(y=y).dropna(subset=['y'])
        m = smf.ols(f'y ~ boundary + {COV}', dd).fit(cov_type='HC3')
        k = 'boundary[T.True]'
        out.append(dict(t=(a + b) / 2, b=m.params[k], lo=m.conf_int().loc[k, 0], hi=m.conf_int().loc[k, 1],
                        p=m.pvalues[k], n=int(m.nobs), n_bound=int(dd.boundary.sum())))
    coef[g] = out
    print(g, ' '.join(f"{o['t']:.0f}:{o['b']:+.1f}({o['p']:.2f},n={o['n']})" for o in out))

# raw mean curves by class (group-averaged) for the page
cls_curves = {}
for g, (ids, CV) in curves.items():
    base = np.nanmean(CV[:, (t >= -500) & (t < 0)], 1)[:, None]
    for k in ['continuity', 'boundary']:
        sel = cuts.loc[ids].boundary.values == (k == 'boundary')
        cls_curves.setdefault(k, []).append(np.nanmean((CV - base)[sel], 0))
cls_curves = {k: np.nanmean(v, 0).tolist() for k, v in cls_curves.items()}
nvalid = {k: int(np.sum(np.isfinite(np.stack([curves[g][1] for g in G]).reshape(-1, len(t))), 0).min()) for k in ['_']}

# whole-film timeline at 1 s resolution (group mean)
timeline = []
for r in range(1, 9):
    n = min(len(disp['A'][r]), len(disp['B'][r]))
    d = (disp['A'][r][:n] + disp['B'][r][:n]) / 2
    sec = np.nanmean(d[:n // 25 * 25].reshape(-1, 25), 1)
    timeline.append(sec.tolist())
json.dump(dict(t=t.tolist(), coef=coef, cls_curves=cls_curves, timeline=timeline),
          open('out/timecourse.json', 'w'), default=float)
np.savez_compressed('out/disp_frames.npz', **{f'{g}{r}': disp[g][r] for g in G for r in range(1, 9)})
