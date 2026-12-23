"""Pre-registered cut-level analysis. Writes out/results.json and out/cut_level.csv."""
import numpy as np, pandas as pd, json
import statsmodels.formula.api as smf

d = np.load('out/locked.npz'); SAC, X, Y, V = d['SAC'], d['X'], d['Y'], d['V']
cuts = pd.read_csv('out/cuts.csv', index_col=0)
inc = ~cuts.excluded.values
GROUPS = {'A': np.arange(0, 15), 'B': np.arange(15, 30)}
t10 = np.arange(-1000, 2000, 10) + 5            # bin centres (ms) for X/Y
rng = np.random.default_rng(0)

def win(t, a, b): return (t >= a) & (t < b)

def saccade_resp(vidx, a=100, b=500):
    """per-cut mean over viewers of rate(a..b) - rate(-500..0), saccades/s"""
    ok = (V[vidx] >= 0.5)
    post = SAC[vidx][:, :, 1000 + a:1000 + b].sum(2) / ((b - a) / 1000)
    pre = SAC[vidx][:, :, 500:1000].sum(2) / 0.5
    r = np.where(ok, post - pre, np.nan)
    return np.nanmean(r, 0), np.nanmean(np.where(ok, pre, np.nan), 0)

def dispersion_curve(vidx):
    """leave-one-out distance of each viewer to the median gaze of the others; mean over viewers. -> (cuts, bins)"""
    x, y = X[vidx], Y[vidx]                        # (v, c, b)
    ok = (V[vidx] >= 0.5)[:, :, None]
    x = np.where(ok, x, np.nan); y = np.where(ok, y, np.nan)
    D = []
    for i in range(len(vidx)):
        others = np.delete(np.arange(len(vidx)), i)
        mx = np.nanmedian(x[others], 0); my = np.nanmedian(y[others], 0)
        D.append(np.hypot(x[i] - mx, y[i] - my))
    return np.nanmean(np.stack(D), 0)

def outcomes(vidx):
    o1, pre_rate = saccade_resp(vidx)
    o1_alt, _ = saccade_resp(vidx, 0, 500)
    disp = dispersion_curve(vidx)
    base = np.nanmean(disp[:, win(t10, -500, 0)], 1)
    o2 = np.nanmean(disp[:, win(t10, 200, 1200)], 1) - base
    o3 = np.nanmean(disp[:, win(t10, 1200, 2000)], 1) - base
    ok = (V[vidx] >= 0.5)[:, :, None]
    mx = np.nanmedian(np.where(ok, X[vidx], np.nan), 0); my = np.nanmedian(np.where(ok, Y[vidx], np.nan), 0)
    pre_pos = (np.nanmean(mx[:, win(t10, -300, 0)], 1), np.nanmean(my[:, win(t10, -300, 0)], 1))
    post_pos = (np.nanmean(mx[:, win(t10, 800, 1200)], 1), np.nanmean(my[:, win(t10, 800, 1200)], 1))
    jump = np.hypot(post_pos[0] - pre_pos[0], post_pos[1] - pre_pos[1])
    return dict(o1=o1, o1_alt=o1_alt, o2=o2, o3=o3, base_disp=base, jump=jump, pre_rate=pre_rate), disp

COV = 'phash_dist + d_bright + d_lr + d_ud + base_disp + np.log(prev_dur) + C(run)'

def fit(df, y, extra='', term='boundary[T.True]'):
    m = smf.ols(f'{y} ~ boundary + {COV}{extra}', df).fit(cov_type='HC3')
    return m.params[term], m.conf_int().loc[term].tolist(), m.pvalues[term], m

res = {}
frames = []
for g, vidx in GROUPS.items():
    oc, disp = outcomes(vidx)
    df = cuts.copy()
    for k, v in oc.items(): df[k] = v
    df['group'] = g
    frames.append(df)
    np.save(f'out/disp_{g}.npy', disp)
both = pd.concat(frames)
# combined cut-level outcomes = mean of the two groups
cl = cuts.copy()
for k in ['o1', 'o1_alt', 'o2', 'o3', 'base_disp', 'jump', 'pre_rate']:
    cl[k] = both.groupby(level=0)[k].mean()
cl.to_csv('out/cut_level.csv')
D = cl[inc].copy(); D['boundary'] = D.boundary.astype(bool)

def summarize(df, label):
    out = {}
    for y in ['o1', 'o2', 'o3', 'o1_alt']:
        b, ci, p, m = fit(df, y)
        out[y] = dict(b=b, ci=ci, p=p, n=int(m.nobs),
                      raw_cont=float(df.loc[~df.boundary, y].mean()), raw_bound=float(df.loc[df.boundary, y].mean()))
    # robustness: + target jump + motion
    for y in ['o1', 'o2']:
        b, ci, p, m = fit(df, y, ' + jump + motion_pre + motion_post')
        out[y + '_robust'] = dict(b=b, ci=ci, p=p)
    return out

res['pooled'] = summarize(D, 'pooled')
for g in GROUPS:
    Dg = both[(both.group == g) & ~both.excluded].copy(); Dg['boundary'] = Dg.boundary.astype(bool)
    res['group_' + g] = summarize(Dg, g)

# graded: class levels vs continuity
for y in ['o1', 'o2']:
    m = smf.ols(f'{y} ~ C(cls, Treatment("continuity")) + {COV}', D).fit(cov_type='HC3')
    res[f'graded_{y}'] = {k.split('[T.')[1].rstrip(']'): dict(b=m.params[k], ci=m.conf_int().loc[k].tolist(), p=m.pvalues[k])
                         for k in m.params.index if k.startswith('C(cls')}
    res[f'counts'] = D.cls.value_counts().to_dict()

# image-change check: is phash distance larger at boundary cuts?
res['image_change'] = dict(phash_cont=float(D.loc[~D.boundary, 'phash_dist'].mean()),
                           phash_bound=float(D.loc[D.boundary, 'phash_dist'].mean()),
                           jump_cont=float(D.loc[~D.boundary, 'jump'].mean()),
                           jump_bound=float(D.loc[D.boundary, 'jump'].mean()))

# viewer bootstrap (resample viewers within each group), 2000x
B = int(__import__("os").environ.get("NBOOT", 2000)); boot = {'o1': [], 'o2': []}
for i in range(B):
    vb = [rng.choice(v, len(v), replace=True) for v in GROUPS.values()]
    parts = []
    for vidx in vb:
        o1, _ = saccade_resp(vidx)
        disp = dispersion_curve(vidx)
        base = np.nanmean(disp[:, win(t10, -500, 0)], 1)
        parts.append((o1, np.nanmean(disp[:, win(t10, 200, 1200)], 1) - base, base))
    Db = cuts.copy()
    Db['o1'] = np.mean([p[0] for p in parts], 0); Db['o2'] = np.mean([p[1] for p in parts], 0)
    Db['base_disp'] = np.mean([p[2] for p in parts], 0)
    Db = Db[inc]; Db['boundary'] = Db.boundary.astype(bool)
    for y in ['o1', 'o2']:
        boot[y].append(smf.ols(f'{y} ~ boundary + {COV}', Db).fit().params['boundary[T.True]'])
    if i == 199:
        # report early CI widths for runtime sanity
        pass
res['bootstrap'] = {y: dict(ci=np.percentile(v, [2.5, 97.5]).tolist(), frac_pos=float(np.mean(np.array(v) > 0)), B=B)
                    for y, v in boot.items()}
json.dump(res, open('out/results.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))
