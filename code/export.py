"""Export page datasets as JSON {rows, meta}. Each file embeds this script's own text."""
import numpy as np, pandas as pd, json, os, warnings
from datetime import datetime, timezone
warnings.filterwarnings('ignore')
O = 'out/'; E = 'export/'; os.makedirs(E, exist_ok=True)
SELF = open(__file__).read()
PIPE = ['code/prep.py', 'code/analyze.py', 'code/timecourse.py', 'code/content_controls.py', 'code/robust.py']
def meta(inputs, extra_code=()):
    m = [{'label': 'export.py', 'value': SELF, 'type': 'code', 'lang': 'python'},
         {'label': 'Input', 'value': inputs},
         {'label': 'Data', 'value': 'studyforrest (OpenNeuro ds000113) eye gaze of 30 viewers; Häusler & Hanke (2016) location/cut annotation; studyforrest visual confound annotation'}]
    for f in extra_code: m.append({'label': f, 'value': open(f).read(), 'type': 'code', 'lang': 'python'})
    return m
def dump(name, rows, inputs, extra=()):
    def clean(v):
        if isinstance(v, (float, np.floating)): return None if not np.isfinite(v) else round(float(v), 4)
        if isinstance(v, (np.integer,)): return int(v)
        if isinstance(v, (np.bool_,)): return bool(v)
        return v
    rows = [{k: clean(v) for k, v in r.items()} for r in rows]
    json.dump({'rows': rows, 'meta': meta(inputs, extra)}, open(E + name, 'w'), ensure_ascii=False)
    print(name, len(rows), os.path.getsize(E + name))

cuts = pd.read_csv(O + 'cuts_plus.csv', index_col=0).sort_index()
d = np.load(O + 'locked.npz'); SAC, V = d['SAC'], d['V']
inc = ~cuts.excluded.values
inc_ids = np.where(inc)[0]

# 1) saccade rate around the cut, 10 ms bins, -300..+700 ms, per group
rows = []
for g, sl in [('Scanner group', slice(0, 15)), ('Lab group', slice(15, 30))]:
    m = (V[sl] >= 0.5) & inc[None, :]
    s = SAC[sl][m][:, 700:1700].reshape(-1, 100, 10).sum(2).mean(0) * 100
    for i, v in enumerate(s): rows.append(dict(t_ms=-300 + i * 10 + 5, group=g, rate=v))
dump('saccade_curve.json', rows, 'out/locked.npz, out/cuts.csv (691 included cuts)', ['code/prep.py'])

# 2) dispersion curves by cut kind, -1..+6 s, 200 ms bins, group-averaged, minus -0.5..0 s baseline
fr = np.load(O + 'disp_frames.npz')
kind = np.where(~cuts.boundary, 'Continuity cut', np.where(cuts.first_visit, 'First visit to a place', 'Return to a known place'))
cuts['kind'] = kind
rows = []; PRE, POST = 25, 150
curves = {k: [] for k in np.unique(kind)}
for ci in inc_ids:
    c = cuts.loc[ci]; per = []
    for g in 'AB':
        a = fr[f'{g}{c.run}']; f0 = int(c.frame)
        if f0 + POST > len(a): per = None; break
        seg = a[f0 - PRE:f0 + POST].astype(float).copy(); seg[PRE + int(round(c.next_dur * 25)):] = np.nan
        per.append(seg - np.nanmean(seg[PRE - 12:PRE]))
    if per is not None: curves[c.kind].append(np.nanmean(per, 0))
t = np.arange(-PRE, POST) * 40
for k, L in curves.items():
    A_ = np.stack(L)
    for a in range(-1000, 6000, 200):
        sel = (t >= a) & (t < a + 200)
        vals = np.nanmean(A_[:, sel], 1); ok = np.isfinite(vals)
        if ok.sum() < 20: continue
        se = np.nanstd(vals[ok]) / np.sqrt(ok.sum())
        rows.append(dict(t_s=(a + 100) / 1000, kind=k, spread_change_px=np.nanmean(vals), se=se, n_cuts=int(ok.sum())))
dump('spread_curve.json', rows, 'out/disp_frames.npz (per-frame leave-one-out gaze spread), out/cuts_plus.csv', ['code/timecourse.py'])

# 3) shots since arriving at a locale
cc = json.load(open(O + 'content_controls.json'))
rows = []
for pos, lab in [('1', '1st shot (arrival)'), ('2', '2nd shot'), ('3', '3rd shot'), ('4', '4th+ shot')]:
    adj = cc['gradient_lvl_12_20'].get(pos)
    rows.append(dict(position=lab, order=int(pos), mean_spread_px=round(cc['gradient_lvl_12_20_raw'][pos], 1),
                     adj_vs_4plus=round(adj['b'], 1) if adj else 0.0, lo=round(adj['ci'][0], 1) if adj else None, hi=round(adj['ci'][1], 1) if adj else None,
                     p=adj['p'] if adj else None, n_cuts=cc['gradient_lvl_12_20_n'][pos]))
dump('arrival_gradient.json', rows, 'out/content_controls.json', ['code/content_controls.py'])

# 4) every test, pre-registered first
R = json.load(open(O + 'results.json')); N = json.load(open(O + 'novelty.json')); RT = json.load(open(O + 'redteam.json'))
B = json.load(open(O + 'robust_bin50.json'))['bootstrap']
rows = []
def add(test, outcome, sample, est, lo, hi, p, n, status, boot=None, rid=None):
    r1 = lambda v: None if v is None else round(float(v), 1)
    rows.append(dict(row_id=rid or f'r{len(rows)}', test=test, outcome=outcome, sample=sample, estimate=r1(est), lo=r1(lo), hi=r1(hi), p=round(float(p), 4), n_cuts=n, status=status,
                     boot_lo=r1(boot['ci'][0]) if boot else None, boot_hi=r1(boot['ci'][1]) if boot else None))
for o, name, st in [('o1', 'Saccade burst 0.1–0.5 s', 'Pre-registered primary'),
                    ('o2', 'Gaze spread 0.2–1.2 s', 'Pre-registered primary'),
                    ('o3', 'Gaze spread 1.2–2.0 s', 'Pre-registered secondary')]:
    for key, lab in [('pooled', 'Both groups'), ('group_A', 'Scanner group'), ('group_B', 'Lab group')]:
        r = R[key][o]
        add('Story-boundary cut vs continuity cut', name, lab, r['b'], r['ci'][0], r['ci'][1], r['p'], r['n'], st,
            B[o] if key == 'pooled' else None, rid=f"{o}_{key}")
cc_o3 = cc['o3_content']; add('Story-boundary vs continuity, + dialogue, narrator, exterior, night, motion', 'Gaze spread 1.2–2.0 s',
                              'Both groups', cc_o3['b'], cc_o3['ci'][0], cc_o3['ci'][1], cc_o3['p'], cc_o3['n'], 'Exploratory', rid='o3_content')
cj = cc['o3_content+jump']; add('… + how far the looked-at spot moved', 'Gaze spread 1.2–2.0 s', 'Both groups',
                                cj['b'], cj['ci'][0], cj['ci'][1], cj['p'], cj['n'], 'Exploratory', rid='o3_jump')
for k, lab in [('first visit', 'First visit to a place vs continuity'), ('return', 'Return to a known place vs continuity')]:
    r = N['o3_3lvl'][k]
    add(lab, 'Gaze spread 1.2–2.0 s', 'Both groups', r['b'], r['ci'][0], r['ci'][1], r['p'],
        len(inc_ids), 'Exploratory', B['o3_first_visit' if k == 'first visit' else 'o3_return'], rid='fv' if k == 'first visit' else 'ret')
p = RT['permutation_fv_vs_return']
add('First visit minus return (5,000 label shuffles)', 'Gaze spread 1.2–2.0 s', 'Both groups', p['diff'], None, None, p['p'], 267,
    'Exploratory', B['o3_fv_minus_ret'], rid='perm')
for key, lab, rid in [('segment FE + quadratic film time', 'First visit vs continuity, + film time', 'fv_time'),
                 ('excluding all bench cuts', 'First visit vs continuity, bench scenes removed', 'fv_nobench'),
                 ('first hour', 'First visit vs continuity, first hour only', 'fv_h1'),
                 ('second hour', 'First visit vs continuity, second hour only', 'fv_h2')]:
    b, ci, pp = RT[key]['first visit']
    add(lab, 'Gaze spread 1.2–2.0 s', 'Both groups', b, ci[0], ci[1], pp, None, 'Robustness check', rid=rid)
dump('tests.json', rows, 'out/results.json, out/content_controls.json, out/novelty.json, out/redteam.json, out/robust_bin50.json',
     PIPE + ['PREREGISTRATION.md'] if False else PIPE)
json.dump({'rows': json.load(open(E + 'tests.json'))['rows'],
           'meta': json.load(open(E + 'tests.json'))['meta'] + [{'label': 'ANALYSIS_PLAN_2026-12-20.md', 'value': open('ANALYSIS_PLAN_2026-12-20.md').read()}]},
          open(E + 'tests.json', 'w'), ensure_ascii=False)

# 5) cut counts by kind and image change per kind
rows = []
sub = cuts.loc[inc_ids]
for k, g in sub.groupby('kind'):
    rows.append(dict(kind=k, n_cuts=len(g), picture_change_bits=round(g.phash_dist.mean(), 1),
                     exterior_pct=round(100 * g.ext.mean()), dialogue_pct=round(100 * g.dialogue.mean())))
dump('cut_kinds.json', rows, 'out/cuts_plus.csv', ['code/prep.py'])

# 6) gaze replay: one typical cut per kind (residual spread closest to its kind's median, next shot >= 4 s)
res = pd.read_csv(O + 'cut_resid.csv', index_col=0)
fr_x = {r: np.load(O + f'frames_run{r}.npz') for r in range(1, 9)}
rows = []; rc = []
for k_old, k in [('continuity', 'Continuity cut'), ('first visit', 'First visit to a place'), ('return', 'Return to a known place')]:
    cand = res[(res.kind == k_old)].join(cuts[['next_dur', 'prev_dur', 'run', 'frame']])
    cand = cand[(cand.next_dur >= 4) & (cand.prev_dur >= 2)]
    ci = (cand.res - cand.res.median()).abs().idxmin(); c = cuts.loc[ci]
    X, Y = fr_x[c.run]['X'], fr_x[c.run]['Y']; f0 = int(c.frame)
    prev = cuts[(cuts.run == c.run) & (cuts.cut_idx == c.cut_idx - 1)]
    A_ = 'annotations/segments/avmovie/'
    L = pd.read_csv(A_ + f'locations_run-{c.run}_events.tsv', sep='\t')
    before = L.iloc[c.cut_idx - 1]; after = L.iloc[c.cut_idx]
    for fi in range(-25, 100):
        for v in range(30):
            x, y = X[v, f0 + fi], Y[v, f0 + fi]
            rows.append(dict(kind=k, t_s=round(fi * 0.04, 2), viewer=v + 1,
                             x=None if not np.isfinite(x) else round(float(x), 1), y=None if not np.isfinite(y) else round(float(y), 1)))
    rc.append(dict(kind=k, cut_id=int(ci), before=f'{before.major_location}: {before.locale}', after=f'{after.major_location}: {after.locale}',
                   film_min=round(float(res.loc[ci, 'film_min']), 1), spread_resid_px=round(float(res.loc[ci, 'res']), 1)))
dump('replay_cuts.json', rc, 'out/cut_resid.csv; each kind\'s cut whose adjusted 1.2–2.0 s spread is closest to that kind\'s median', ['code/prep.py'])
dump('gaze_replay.json', rows, 'out/frames_run*.npz, out/cut_resid.csv; cut = median-residual cut of its kind', ['code/prep.py'])
print('stamp', datetime.now(timezone.utc).isoformat(timespec='seconds'))

# 7) method facts computed from data (so prose numbers are traceable)
A_ = 'annotations/segments/avmovie/'
offs = []
for r in range(1, 9):
    loc = pd.read_csv(A_ + f'locations_run-{r}_events.tsv', sep='\t'); nd = pd.read_csv(A_ + f'conf_visual_run-{r}_events.tsv', sep='\t').norm_diff.values
    for on in loc.onset.values[1:]:
        i = int(round(on * 25)); lo = max(i - 3, 0); offs.append(int(np.argmax(nd[lo:i + 4])) - (i - lo))
offs = np.array(offs)
infl = json.load(open(O + 'influence.json'))
sub = cuts.loc[inc_ids]
facts = [
    dict(fact_id='viewers', value=int(len(d['viewers'])), note='viewers with eye tracking (15 scanner + 15 lab)'),
    dict(fact_id='cuts_total', value=int(len(cuts)), note='annotated cuts in the research cut'),
    dict(fact_id='cuts_included', value=int(inc.sum()), note='cuts left after the pre-set exclusions'),
    dict(fact_id='align_exact', value=int((offs == 1).sum()), note='cuts whose peak picture change is exactly 1 frame after the annotated time'),
    dict(fact_id='align_other', value=int((offs != 1).sum()), note='cuts whose peak is elsewhere within the ±3-frame search window'),
    dict(fact_id='boundary_included', value=int(sub.boundary.sum()), note='story-boundary cuts included'),
    dict(fact_id='first_visits', value=int((sub.boundary & sub.first_visit).sum()), note='boundary cuts into a place not shown before'),
    dict(fact_id='returns', value=int((sub.boundary & ~sub.first_visit.astype(bool)).sum()), note='boundary cuts back to a place already shown'),
    dict(fact_id='loo_min', value=round(infl['leave_one_major_out']['min'], 1), note='smallest first-visit estimate when one major location is left out'),
    dict(fact_id='loo_max', value=round(infl['leave_one_major_out']['max'], 1), note='largest first-visit estimate when one major location is left out'),
    dict(fact_id='n_boot', value=int(json.load(open(O + 'robust_bin50.json'))['bootstrap_n']), note='viewer resamples'),
]
dump('facts.json', facts, 'annotations + out/cuts_plus.csv + out/influence.json + out/robust_bin50.json', ['code/prep.py'])
