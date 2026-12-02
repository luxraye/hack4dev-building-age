"""Final rigour step (dev half only, then ONE test run).
1) Peak rule re-check on the Amsterdam DEV half with the frozen groups ('A','C'):
   default adapt (LR on [logP, PCA40] + self-training LGBM on Z, frac .4) vs peak rule (n >= 50: the second-stage LGBM
   also gets the full per-city-z AC feature matrix, frac .2). Paired by support draw, 10 trials, n = 50/100/200.
   Kill rule: keep only if the n-averaged diff >= +0.005 AND >= 8/10 paired wins.
2) The resulting final config is run ONCE on the TEST half (10 trials, all n):
   FINAL_random_test : n random pixels per class (organisers' protocol, common.fewshot_eval draws)
   FINAL_repr_test   : Track S 'repr' selection, interpretation (a): budget 4n, k-means (k=4n) on Z of the pool,
                       label the pixel nearest each centroid; missing classes get 5 pseudo-support pixels (highest
                       Madrid prior), scored on all non-selected pool pixels.
usage: python final_run.py   (log: final_run.log; results via common.summary)"""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '12')
sys.path.insert(0, '/home/participant-f1/.h4d'); sys.path.insert(0, '/home/participant-f1/.h4d/final')
sys.path.insert(0, '/home/participant-f1/.h4d/P'); sys.path.insert(0, '/home/participant-f1/.h4d/R')
import numpy as np
import R_lib as RL
RL.NJ = 12
import pipeline as PL
PL.NJ = 12; PL.P_MAD['n_jobs'] = 12
import adapt_v2 as AV
AV.NJ = 12
from sklearn.cluster import KMeans, MiniBatchKMeans
from common import summary, SHOTS

GROUPS = ('A', 'C')
DEFAULT = [(0, {})]
PEAK = [(0, {}), (50, dict(full=True, frac=0.2))]
MADRID = dict(mean=0.6423, std=0.0139, note='R_madrid_cv: spatial-block CV 5x2, groups AC (unchanged by Stage 2)')
t0 = time.time()
log = lambda *a: print(f'[{int(time.time() - t0)}s]', *a, flush=True)

am, ya, halves = RL.ams_meta()
Z, model = RL.build(GROUPS)                       # cached R/cache/Z_AC.npy, mad_AC.pkl
_, Xa = PL.features('Amsterdam', GROUPS)          # per-city-z AC features (unlabelled Amsterdam only)
log('Z', Z.shape, 'Xa', Xa.shape)


def f1_for(rules, pool, shots, trials=10):
    yp = ya[pool]; F = np.zeros((len(shots), trials))
    for n, t, sup, q in RL.draws(yp, trials, shots):
        pred = AV.adapt_predict_v2(Z, Xa, pool[sup], yp[sup], pool[q], n, rules)
        F[shots.index(n), t] = RL.mf1(yp[q], pred)
    return F


# ---------------------------------------------------------------- 1) dev decision
dev_shots = [50, 100, 200]
Fd = f1_for(DEFAULT, halves['dev'], dev_shots); log('dev default', Fd.mean(1).round(4))
Fp = f1_for(PEAK, halves['dev'], dev_shots); log('dev peak', Fp.mean(1).round(4))
cmp_ = {str(n): RL.paired(Fp[i], Fd[i]) for i, n in enumerate(dev_shots)}
cmp_['avg'] = RL.paired(Fp.mean(0), Fd.mean(0))
keep = cmp_['avg']['diff'] >= 0.005 and cmp_['avg']['wins'] >= 8
RULES = PEAK if keep else DEFAULT
for k, c in cmp_.items():
    log(f"peak-default n={k}: {c['diff']:+.4f} [{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}] wins {c['wins']}/10")
log('PEAK RULE', 'KEPT' if keep else 'KILLED')
json.dump(RL.to_jsonable(dict(name='FINAL_peak_dev', groups=GROUPS, pool='dev', trials=10, shots=dev_shots,
                              default=Fd, peak=Fp, paired_peak_minus_default=cmp_, keep=keep)),
          open(f'{PL.FEAT_CACHE}/../results/FINAL_peak_dev.json', 'w'), indent=1)

# ---------------------------------------------------------------- 2) test, random per-class support
pool = halves['test']; yp = ya[pool]
F = f1_for(RULES, pool, SHOTS)
ams = {n: dict(mean=float(F[i].mean()), std=float(F[i].std()), f1s=F[i].tolist()) for i, n in enumerate(SHOTS)}
cfg = f"groups=AC; LR(C=.2) on [4 Madrid logP, 40 PCs] + self-training LGBM (support x5, 50/50 log blend); rules={RULES}"
summary('FINAL_random_test', MADRID, ams, notes=f'{cfg} | pool=test, 10 trials, random n per class (organiser protocol) | transductive: unlabelled Amsterdam features used')
log('random done')

# ---------------------------------------------------------------- 3) test, representative selection (S 'repr', interp a)
PRIOR = RL.softmax(Z[:, :4].astype(np.float64))


def kmeans_pick(cand, k, seed):
    X = Z[cand]
    km = KMeans(k, n_init=1, random_state=seed).fit(X) if k <= 200 else \
        MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=seed).fit(X)
    Dm = km.transform(X); taken = np.zeros(len(cand), bool); out = []
    for j in np.random.default_rng(seed).permutation(k):
        i = next(i for i in np.argsort(Dm[:, j]) if not taken[i]); taken[i] = True; out.append(cand[i])
    return np.array(out)


R = {}
for n in SHOTS:
    f1s, cnts, miss = [], [], []
    for s in range(10):
        sel = kmeans_pick(pool, 4 * n, s); ys = ya[sel]; q = np.setdiff1d(pool, sel)
        m = [c for c in RL.CL if c not in ys]
        sup, ysup = sel, ys
        if m:
            extra = [q[np.argsort(-PRIOR[q, c - 1])[:5]] for c in m]
            sup = np.concatenate([sel] + extra); ysup = np.concatenate([ys] + [np.full(5, c) for c in m])
        pred = AV.adapt_predict_v2(Z, Xa, sup, ysup, q, n, RULES)
        f1s.append(RL.mf1(ya[q], pred)); cnts.append([int((ys == c).sum()) for c in RL.CL]); miss.append(len(m))
    R[n] = dict(mean=float(np.mean(f1s)), std=float(np.std(f1s)), f1s=[float(v) for v in f1s],
                class_counts_mean=np.mean(cnts, 0).round(1).tolist(), missing_classes_mean=float(np.mean(miss)))
    log(f'repr n={n} {R[n]["mean"]:.4f}+-{R[n]["std"]:.4f} counts {R[n]["class_counts_mean"]}')
summary('FINAL_repr_test', MADRID, R, notes=f'{cfg} | pool=test, 10 seeds, S repr selection interp (a): budget 4n, k-means(k=4n) on Z nearest-to-centroid, missing-class fallback 5 prior pseudo-support | transductive')
log('DONE')
