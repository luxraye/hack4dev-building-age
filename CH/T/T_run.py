"""Challenger track CH/T: Amsterdam adaptation step challengers (dev pool ONLY, paired with the incumbent).
1) TabPFN v2 (local checkpoint Prior-Labs/TabPFN-v2-clf, CPU) as stage-2 classifier on Z[:, :44]:
   tA = TabPFN alone; tB = TabPFN replaces the LR inside self-training (pseudo-labels + 50/50 blend);
   tC = incumbent scores blended with TabPFN log-probs (weight 1/3).
2) Neighbour smoothing (post-processing): log-softmax scores of every non-support Amsterdam pixel (both halves, predictions
   only, never labels) on the px_key/py_key grid; S' = (1-w) S + w * mean(S over neighbours within Chebyshev radius r, self
   excluded, support pixels excluded); argmax. Also the same in probability space.
Incumbent = groups AC, LR(C=.2) on Z[:, :44] + self-training LGBM, PEAK rule (n>=50: + full Xa, frac .2).
TabPFN variants are scored on a random 2000-pixel subsample of each trial's query (CPU cost), paired with 'inc_sub'
(the incumbent on the same subsample); tB pseudo-labels come from that subsample only.
usage: python T_run.py --no-tabpfn --tag S   (incumbent + smoothing, full query)
       python T_run.py --tag T               (TabPFN variants, subsampled)"""
import os, sys, json, time, argparse
os.environ.setdefault('OMP_NUM_THREADS', '5')
sys.path.insert(0, '/home/participant-f1/.h4d'); sys.path.insert(0, '/home/participant-f1/.h4d/final')
sys.path.insert(0, '/home/participant-f1/.h4d/P'); sys.path.insert(0, '/home/participant-f1/.h4d/R')
import numpy as np
from scipy.ndimage import convolve
import R_lib as RL
RL.NJ = 5
import pipeline as PL
PL.NJ = 5; PL.P_MAD['n_jobs'] = 5
import adapt_v2 as AV
AV.NJ = 5
from sklearn.linear_model import LogisticRegression
from common import SHOTS

ap = argparse.ArgumentParser()
ap.add_argument('--no-tabpfn', action='store_true')
ap.add_argument('--trials', type=int, default=10)
ap.add_argument('--tag', default='T')
ap.add_argument('--nsub', type=int, default=2000)
a = ap.parse_args()
OUT = '/home/participant-f1/.h4d/CH/T'
CKPT = f'{OUT}/w/tabpfn-v2-classifier.ckpt'
GROUPS = ('A', 'C'); PEAK = [(0, {}), (50, dict(full=True, frac=0.2))]
t0 = time.time()
log = lambda *x: print(f'[{int(time.time() - t0)}s]', *x, flush=True)

am, ya, halves = RL.ams_meta()
Z, _ = RL.build(GROUPS)
_, Xa = PL.features('Amsterdam', GROUPS)
pool = halves['dev']; yp = ya[pool]; N = len(ya)
CL = RL.CL
NSUB = a.nsub

# grid
px = am.px_key.values - am.px_key.values.min(); py = am.py_key.values - am.py_key.values.min()
assert len(set(zip(px, py))) == N, 'duplicate grid cells'
H, W = px.max() + 1, py.max() + 1


def log_softmax(S):
    S = S - S.max(1, keepdims=True); return S - np.log(np.exp(S).sum(1, keepdims=True))


def smooth(S_all, valid, r, w, space='logp'):
    """S_all: (N,4) scores for all Amsterdam pixels (rows with valid=False are ignored as neighbours)."""
    L = log_softmax(S_all)
    V = np.exp(L) if space == 'prob' else L
    k = np.ones((2 * r + 1, 2 * r + 1)); k[r, r] = 0
    cnt = np.zeros((H, W)); cnt[px[valid], py[valid]] = 1
    C = convolve(cnt, k, mode='constant')[px, py]
    out = V.copy()
    for c in range(4):
        g = np.zeros((H, W)); g[px[valid], py[valid]] = V[valid, c]
        s = convolve(g, k, mode='constant')[px, py]
        nb = np.where(C > 0, s / np.maximum(C, 1), V[:, c])
        out[:, c] = (1 - w) * V[:, c] + w * nb
    return out


def selftrain(p_first, sup, ys, q, ext, n):
    """Incumbent self-training given first-stage probs on q (pseudo-label pool) and ext (extra pixels, prediction only).
    Returns blended log-prob scores on q and ext. Mirrors adapt_v2.adapt_predict_v2 with PEAK rules."""
    cfg = AV.settings(n, PEAK)
    pq, pe = p_first
    yh = CL[pq.argmax(1)]; conf = pq.max(1)
    sel = np.concatenate([np.where(yh == c)[0][np.argsort(-conf[yh == c])[:int(cfg['frac'] * (yh == c).sum())]] for c in CL])
    y2 = np.concatenate([ys, yh[sel]]); wt = np.concatenate([np.full(len(ys), cfg['wsup']), np.ones(len(sel))])
    F = (lambda i: np.hstack([Z[i], Xa[i]])) if cfg['full'] else (lambda i: Z[i])
    Aq = F(q)
    g = AV._lgb(cfg['n_est'], cfg['leaves'], cfg['lr']).fit(np.vstack([F(sup), Aq[sel]]), y2, sample_weight=wt)
    Sq = cfg['wl'] * np.log(pq + 1e-6) + cfg['wg'] * np.log(g.predict_proba(Aq) + 1e-6)
    Se = cfg['wl'] * np.log(pe + 1e-6) + cfg['wg'] * np.log(g.predict_proba(F(ext)) + 1e-6)
    return Sq, Se


TAB = None
if not a.no_tabpfn:
    import torch
    torch.set_num_threads(5)
    from tabpfn import TabPFNClassifier
    TAB = TabPFNClassifier(device='cpu', model_path=CKPT, random_state=0, n_estimators=4)

SM = [(r, w, sp) for sp in ('logp', 'prob') for r in (1, 2) for w in (0.3, 0.5)]
if os.environ.get('SM_GRID') == '2':          # follow-up sweep (S2): bigger radius / weight, log-prob space
    SM = [(r, w, 'logp') for r in (2, 3, 4, 6) for w in (0.5, 0.7, 0.85)]
F = {}; TT = []


def rec(name, i, t, yq, S):
    F.setdefault(name, np.zeros((len(SHOTS), a.trials)))[i, t] = RL.mf1(yq, CL[S.argmax(1)])


nonpool = np.setdiff1d(np.arange(N), pool)
for n, t, sup_l, q_l in RL.draws(yp, a.trials, SHOTS):
    i = SHOTS.index(n)
    sup, q = pool[sup_l], pool[q_l]; ys = yp[sup_l]; yq = yp[q_l]
    ext = nonpool
    allq = np.concatenate([q, ext]); valid = np.ones(N, bool); valid[sup] = False
    # incumbent
    lr = LogisticRegression(C=0.2, max_iter=3000, class_weight='balanced').fit(Z[sup, :44], ys)
    p_lr = (lr.predict_proba(Z[q, :44]), lr.predict_proba(Z[ext, :44]))
    Sq, Se = selftrain(p_lr, sup, ys, q, ext, n)
    S_inc = np.zeros((N, 4)); S_inc[q] = Sq; S_inc[ext] = Se
    variants = {'inc': S_inc}
    if TAB is not None:
        # TabPFN on CPU is ~25 ms/pixel here: predict only a fixed random subsample Qs of NSUB query pixels per trial;
        # every TabPFN variant AND the incumbent reference ('inc_sub') are scored on the same Qs (paired).
        qs = np.sort(np.random.default_rng(1000 * n + t).choice(len(q), min(NSUB, len(q)), replace=False))
        Q = q[qs]
        tt = time.time()
        TAB.fit(Z[sup, :44], ys)
        P = np.zeros((N, 4)); P[Q] = TAB.predict_proba(Z[Q, :44])
        TT.append(time.time() - tt)
        Lt = np.log(P + 1e-6)
        rec('inc_sub', i, t, yp[q_l][qs], S_inc[Q])
        rec('tA', i, t, yp[q_l][qs], Lt[Q])
        # tB: TabPFN replaces the LR; pseudo-labels drawn from Qs (the only pixels with TabPFN probs)
        Sq2, _ = selftrain((P[Q], P[Q[:1]]), sup, ys, Q, Q[:1], n)
        rec('tB', i, t, yp[q_l][qs], Sq2)
        lrQ = lr.predict_proba(Z[Q, :44])                     # control for tB: incumbent LR with the same reduced pseudo-label pool
        Sq3, _ = selftrain((lrQ, lrQ[:1]), sup, ys, Q, Q[:1], n)
        rec('incQ_sub', i, t, yp[q_l][qs], Sq3)
        for wt_ in (1 / 3, 0.5):
            rec(f'tC{wt_:.2f}', i, t, yp[q_l][qs], (1 - wt_) * log_softmax(S_inc[Q]) + wt_ * Lt[Q])
        smb = smooth(S_inc, valid, 1, 0.5, 'logp')[Q]
        rec('inc_sm1_0.5_logp_sub', i, t, yp[q_l][qs], smb)
        rec('tC0.33_then_sm', i, t, yp[q_l][qs], (2 / 3) * log_softmax(smb) + (1 / 3) * Lt[Q])
    for k, S in list(variants.items()):
        rec(k, i, t, yq, S[q])
        if k == 'inc' and TAB is None:
            for r, w, sp in SM:
                rec(f'{k}_sm{r}_{w}_{sp}', i, t, yq, smooth(S, valid, r, w, sp)[q])
    if t == 0 or t == a.trials - 1:
        log(f'n={n} t={t} ' + ' '.join(f'{k}:{F[k][i, t]:.4f}' for k in F if '_sm' not in k or 'sm1_0.5_logp' in k)
            + (f' tabpfn_s/trial {np.mean(TT):.0f}' if TT else ''))

res = {}
for k, v in F.items():
    ref = 'inc_sub' if (k.startswith('t') or k.endswith('_sub')) else 'inc'
    c = {str(n): RL.paired(v[j], F[ref][j]) for j, n in enumerate(SHOTS)}
    c['avg'] = RL.paired(v.mean(0), F[ref].mean(0))
    res[k] = dict(mean={str(n): float(v[j].mean()) for j, n in enumerate(SHOTS)} | {'avg': float(v.mean())},
                  paired_vs=ref, paired_vs_inc=c, f1s=v, keep=bool(c['avg']['diff'] >= 0.005 and c['avg']['wins'] >= 8))
np.savez(f'{OUT}/{a.tag}_dev.npz', **F)
json.dump(RL.to_jsonable(dict(name=f'CH_{a.tag}_dev', pool='dev', trials=a.trials, shots=SHOTS, groups=GROUPS,
                              tabpfn_secs_per_trial=float(np.mean(TT)) if TT else None, results=res)),
          open(f'{OUT}/{a.tag}_dev.json', 'w'), indent=1)
for k in sorted(res, key=lambda k: -res[k]['mean']['avg']):
    m, c = res[k]['mean'], res[k]['paired_vs_inc']['avg']
    print(f"{k:24s} " + ' '.join(f"{m[str(n)]:.4f}" for n in SHOTS) + f" avg {m['avg']:.4f} d {c['diff']:+.4f} "
          f"[{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}] w {c['wins']} {'KEEP' if res[k]['keep'] else ''}", flush=True)
log('DONE')
