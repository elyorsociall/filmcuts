"""Group replication + viewer bootstrap for the pre-registered O1/O2 and for the exploratory O3 / first-visit effects."""
import numpy as np, pandas as pd, json, os, warnings, time
import statsmodels.api as sm
warnings.filterwarnings('ignore')
d = np.load('out/locked.npz'); SAC, X, Y, V = d['SAC'], d['X'], d['Y'], d['V']
c = pd.read_csv('out/cuts_plus.csv', index_col=0).sort_index()
inc = ~c.excluded.values
t10 = np.arange(-1000, 2000, 10) + 5
W = lambda a, b: (t10 >= a) & (t10 < b)
G = {'A': np.arange(15), 'B': np.arange(15, 30)}
need = W(-500, 0) | W(200, 2000)
Xi, Yi, Vi = X[:, inc][:, :, need], Y[:, inc][:, :, need], V[:, inc]
tn = t10[need]
ok = (Vi >= 0.5)[:, :, None]
Xi = np.where(ok, Xi, np.nan); Yi = np.where(ok, Yi, np.nan)
if os.environ.get('BIN50'):
    nb = Xi.shape[2] // 5
    with np.errstate(all='ignore'):
        Xi = np.nanmean(Xi[:, :, :nb*5].reshape(*Xi.shape[:2], nb, 5), 3)
        Yi = np.nanmean(Yi[:, :, :nb*5].reshape(*Yi.shape[:2], nb, 5), 3)
    tn = tn[:nb*5].reshape(nb, 5).mean(1)
SACi = SAC[:, inc]
o1_post = SACi[:, :, 1100:1500].sum(2) / 0.4; o1_pre = SACi[:, :, 500:1000].sum(2) / 0.5
O1v = np.where(Vi >= 0.5, o1_post - o1_pre, np.nan)          # viewer x cut

def disp(vidx):
    x, y = Xi[vidx], Yi[vidx]
    out = np.empty(x.shape, np.float32)
    for i in range(len(vidx)):
        o = np.r_[0:i, i + 1:len(vidx)]
        out[i] = np.hypot(x[i] - np.nanmedian(x[o], 0), y[i] - np.nanmedian(y[o], 0))
    return np.nanmean(out, 0)

D = c[inc].copy()
for b in ['boundary', 'dialogue', 'narrator', 'ext', 'night', 'first_visit']: D[b] = D[b].astype(bool).astype(float)
D['ret'] = ((D.boundary == 1) & (D.first_visit == 0)).astype(float)
D['fv'] = ((D.boundary == 1) & (D.first_visit == 1)).astype(float)
Xbase = pd.get_dummies(D.run, prefix='run', drop_first=True).astype(float)
for k in ['phash_dist', 'd_bright', 'd_lr', 'd_ud']: Xbase[k] = D[k]
Xbase['lprev'] = np.log(D.prev_dur)
Xcont = Xbase.copy()
for k in ['dialogue', 'narrator', 'ext', 'night', 'motion_post']: Xcont[k] = D[k]

def coefs(vsets):
    o1 = np.nanmean(np.concatenate([O1v[v] for v in vsets]), 0)
    parts = [disp(v) for v in vsets]
    dc = np.mean(parts, 0)
    base = np.nanmean(dc[:, (tn < 0)], 1)
    o2 = np.nanmean(dc[:, (tn >= 200) & (tn < 1200)], 1) - base
    o3 = np.nanmean(dc[:, (tn >= 1200)], 1) - base
    r = {}
    def ols(y, Xm, cols):
        Xm = sm.add_constant(Xm.assign(base_disp=base)); m = sm.OLS(y, Xm, missing='drop').fit()
        return [m.params[k] for k in cols]
    r['o1'] = ols(o1, Xbase.assign(boundary=D.boundary), ['boundary'])[0]
    r['o2'] = ols(o2, Xbase.assign(boundary=D.boundary), ['boundary'])[0]
    r['o3'] = ols(o3, Xbase.assign(boundary=D.boundary), ['boundary'])[0]
    fv, ret = ols(o3, Xcont.assign(fv=D.fv, ret=D.ret), ['fv', 'ret'])
    r['o3_first_visit'] = fv; r['o3_return'] = ret; r['o3_fv_minus_ret'] = fv - ret
    return r

res = {'group_A': coefs([G['A']]), 'group_B': coefs([G['B']]), 'all': coefs([G['A'], G['B']])}
print('point estimates', json.dumps(res, default=lambda v: round(float(v), 2)))
NB = int(os.environ.get('NBOOT', 1000)); rng = np.random.default_rng(1)
draws = [([rng.choice(G['A'], 15)], [rng.choice(G['B'], 15)]) for _ in range(NB)]
from concurrent.futures import ProcessPoolExecutor
def one(dr): return coefs([dr[0][0], dr[1][0]])
t0 = time.time()
with ProcessPoolExecutor(2) as ex: boots = list(ex.map(one, draws, chunksize=20))
print('boot seconds', round(time.time() - t0), flush=True)
bt = pd.DataFrame(boots)
res['bootstrap'] = {k: dict(ci=np.percentile(bt[k], [2.5, 97.5]).tolist(), frac_pos=float((bt[k] > 0).mean())) for k in bt}
res['bootstrap_n'] = NB
json.dump(res, open('out/robust%s.json' % ('_bin50' if os.environ.get('BIN50') else ''), 'w'), indent=1, default=float)
print(json.dumps(res['bootstrap'], default=lambda v: round(float(v), 3)))
