"""Build the cut table and cut-locked gaze arrays for all 30 viewers.
Outputs: out/cuts.csv, out/locked.npz, out/frames_run{r}.npz (per-frame gaze for timeline/animation)."""
import numpy as np, pandas as pd, glob, os, sys
from concurrent.futures import ProcessPoolExecutor

A = 'annotations/segments/avmovie/'
RAW = 'raw/'
OUT = 'out/'; os.makedirs(OUT, exist_ok=True)
SCANNER = ['01','02','03','04','05','06','09','10','14','15','16','17','18','19','20']
LAB = [str(s) for s in range(22, 37)]
VIEWERS = [('A', s) for s in SCANNER] + [('B', s) for s in LAB]
PRE, POST = 1000, 2000            # ms window around cut
W = PRE + POST

def hamming(h1, h2):
    return bin(int(h1, 16) ^ int(h2, 16)).count('1')

def build_cuts():
    rows = []
    for r in range(1, 9):
        loc = pd.read_csv(A + f'locations_run-{r}_events.tsv', sep='\t')
        vis = pd.read_csv(A + f'conf_visual_run-{r}_events.tsv', sep='\t', dtype={'phash': str})
        nd = vis.norm_diff.values
        for i in range(1, len(loc)):
            p, c = loc.iloc[i - 1], loc.iloc[i]
            j0 = int(round(c.onset * 25)) + 1                       # verified: peak change at onset*25+1
            lo = max(j0 - 3, 1); j = lo + int(np.argmax(nd[lo:j0 + 4]))
            ph = hamming(vis.phash[j - 1], vis.phash[j])
            # motion before/after: mean phash change over 1 s within shot
            def mot(a, b):
                return np.mean([hamming(vis.phash[k - 1], vis.phash[k]) for k in range(max(a, 1), min(b, len(vis)))])
            rows.append(dict(
                run=r, cut_idx=i, onset=c.onset, frame=j + 1,             # gaze 'frame' column is 1-based row+1
                prev_dur=p.duration, next_dur=c.duration,
                new_major=p.major_location != c.major_location,
                new_setting=(p.setting != c.setting) or (p.major_location != c.major_location),
                new_locale=(p.locale != c.locale) or (p.setting != c.setting) or (p.major_location != c.major_location),
                flow=str(c.flow_of_time), int_ext_change=p.int_or_ext != c.int_or_ext,
                tod_change=p.time_of_day != c.time_of_day,
                phash_dist=ph,
                d_bright=abs(vis.brmean[j] - vis.brmean[j - 1]),
                d_lr=abs(vis.brlr[j] - vis.brlr[j - 1]), d_ud=abs(vis.brud[j] - vis.brud[j - 1]),
                motion_pre=mot(j - 25, j - 1), motion_post=mot(j + 1, j + 26),
                major=c.major_location, setting=c.setting, locale=c.locale))
    cuts = pd.DataFrame(rows)
    cuts['time_jump'] = cuts.flow != '0'
    cuts['boundary'] = cuts.new_locale | cuts.time_jump
    cuts['level'] = np.select([cuts.new_major, cuts.new_setting, cuts.new_locale], [3, 2, 1], 0)
    cuts['cls'] = np.where(~cuts.boundary, 'continuity',
                  np.where(cuts.level == 3, 'new major location',
                  np.where(cuts.level == 2, 'new setting',
                  np.where(cuts.level == 1, 'new locale', 'time jump only'))))
    cuts['excluded'] = (cuts.prev_dur < 1.0) | (cuts.next_dur < 2.0) | ((cuts.run > 1) & (cuts.onset < 10))
    return cuts

def detect_saccades(x, y, lam=6.0, min_dur=8, min_amp=15.0):
    """Engbert & Kliegl (2003) velocity-threshold saccade onsets at 1000 Hz (units: movie pixels)."""
    n = len(x)
    vx = np.full(n, np.nan); vy = np.full(n, np.nan)
    vx[2:-2] = (x[4:] + x[3:-1] - x[1:-3] - x[:-4]) / 6.0 * 1000
    vy[2:-2] = (y[4:] + y[3:-1] - y[1:-3] - y[:-4]) / 6.0 * 1000
    ok = np.isfinite(vx) & np.isfinite(vy)
    sx = np.sqrt(np.median(vx[ok] ** 2) - np.median(vx[ok]) ** 2)
    sy = np.sqrt(np.median(vy[ok] ** 2) - np.median(vy[ok]) ** 2)
    above = np.zeros(n, bool)
    above[ok] = (vx[ok] / (lam * sx)) ** 2 + (vy[ok] / (lam * sy)) ** 2 > 1
    d = np.diff(np.r_[0, above.astype(int), 0]); on = np.where(d == 1)[0]; off = np.where(d == -1)[0]
    # merge events separated by < 20 ms
    keep_on, keep_off = [], []
    for a, b in zip(on, off):
        if keep_off and a - keep_off[-1] < 20: keep_off[-1] = b
        else: keep_on.append(a); keep_off.append(b)
    onsets = []
    for a, b in zip(keep_on, keep_off):
        if b - a < min_dur or b - a > 150: continue
        pre, post = a - 5, min(b + 5, n - 1)
        if pre < 0 or not (np.isfinite(x[pre]) and np.isfinite(x[post])): continue      # next to blink/gap
        if np.hypot(x[post] - x[pre], y[post] - y[pre]) < min_amp: continue
        onsets.append(a)
    return np.array(onsets, int), (sx, sy)

def process_viewer(args):
    grp, s, cuts = args
    res = {}
    per_frame = {}
    for r in range(1, 9):
        f = (f'{RAW}sub-{s}_ses-movie_task-movie_run-{r}_recording-eyegaze_physio.tsv.gz' if grp == 'A'
             else f'{RAW}sub-{s}_task-movie_run-{r}_recording-eyegaze_physio.tsv.gz')
        d = pd.read_csv(f, sep='\t', header=None).values
        x, y, pup, fr = d[:, 0].astype(float), d[:, 1].astype(float), d[:, 2], d[:, 3].astype(int)
        bad = ~np.isfinite(x) | (pup <= 0) | (x < -100) | (x > 1380) | (y < -100) | (y > 646)
        x[bad] = np.nan; y[bad] = np.nan
        sac, _ = detect_saccades(x, y)
        sac_ind = np.zeros(len(x), np.int8); sac_ind[sac] = 1
        # per-frame mean gaze (for timeline + dispersion)
        nfr = fr.max()
        cnt = np.bincount(fr, weights=np.isfinite(x).astype(float), minlength=nfr + 1)
        sx_ = np.bincount(fr, weights=np.nan_to_num(x), minlength=nfr + 1)
        sy_ = np.bincount(fr, weights=np.nan_to_num(y), minlength=nfr + 1)
        tot = np.bincount(fr, minlength=nfr + 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            fx = np.where(cnt >= 0.5 * np.maximum(tot, 1), sx_ / cnt, np.nan)
            fy = np.where(cnt >= 0.5 * np.maximum(tot, 1), sy_ / cnt, np.nan)
        per_frame[r] = (fx.astype(np.float32), fy.astype(np.float32))
        first = np.full(nfr + 2, -1, int)
        idx = np.where(np.r_[True, np.diff(fr) != 0])[0]
        first[fr[idx]] = idx
        for ci, c in cuts[cuts.run == r].iterrows():
            t0 = first[c.frame] if c.frame <= nfr else -1
            if t0 < PRE or t0 + POST > len(x):
                continue
            seg = slice(t0 - PRE, t0 + POST)
            valid = np.isfinite(x[seg])
            res[ci] = dict(sac=sac_ind[seg].copy(),
                           x=x[seg].astype(np.float32), y=y[seg].astype(np.float32), valid=valid.mean())
    return grp, s, res, per_frame

if __name__ == '__main__':
    cuts = build_cuts(); cuts.to_csv(OUT + 'cuts.csv')
    print(cuts.cls.value_counts(), '\nexcluded', cuts.excluded.sum(), 'of', len(cuts))
    nv, nc = len(VIEWERS), len(cuts)
    SAC = np.zeros((nv, nc, W), np.int8); X = np.full((nv, nc, W // 10), np.nan, np.float32)
    Y = np.full_like(X, np.nan); V = np.zeros((nv, nc), np.float32)
    frames = {r: [] for r in range(1, 9)}
    with ProcessPoolExecutor(2) as ex:
        for vi, (grp, s, res, pf) in enumerate(ex.map(process_viewer, [(g, s, cuts) for g, s in VIEWERS])):
            for ci, d in res.items():
                SAC[vi, ci] = d['sac']
                with np.errstate(invalid='ignore'):
                    X[vi, ci] = np.nanmean(d['x'].reshape(-1, 10), 1)   # 10 ms bins
                    Y[vi, ci] = np.nanmean(d['y'].reshape(-1, 10), 1)
                V[vi, ci] = d['valid']
            for r in range(1, 9): frames[r].append(pf[r])
            print('done', grp, s, len(res), flush=True)
    np.savez_compressed(OUT + 'locked.npz', SAC=SAC, X=X, Y=Y, V=V,
                        viewers=np.array([f'{g}{s}' for g, s in VIEWERS]))
    for r in range(1, 9):
        n = min(len(a[0]) for a in frames[r])
        np.savez_compressed(OUT + f'frames_run{r}.npz', X=np.stack([a[0][:n] for a in frames[r]]),
                            Y=np.stack([a[1][:n] for a in frames[r]]))
