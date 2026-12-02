"""Track S: active label selection for the Amsterdam transfer step (organisers' new rule: WE choose which pixels get labelled).

Representation Z and adapt_predict are exactly those of final/pipeline.py (groups=('A',)); Z is cached by build_Z.py.
Honest protocol: selection AND scoring happen inside pipeline.ams_halves 'test' half (the pool); unlabelled features of
all Amsterdam pixels may be used (Z's PCA/standardisation), labels only for the pixels a strategy queries.
Score = macro F1 on all non-selected pixels of the pool. 10 seeds per (strategy, n); the seed changes k-means init / random draws.

Interpretation (a): fixed budget B = 4n labels in total (class counts are whatever the queried pixels turn out to be).
Interpretation (b): query the strategy's B = 4n first, then keep querying (targeted top-up, batches of 10) until every class
has >= n labels; report how many labels that took.

Strategies (one sentence each):
  rand_bal  : current protocol -- n random pixels of each class (needs the labels to pick, so it is an oracle reference).
  rand_unif : B pixels drawn uniformly at random from the pool.
  repr      : k-means (k=B) on Z of the pool, label the pixel nearest each centroid (covers every 'type' of pixel once).
  uncdiv    : top-5B pixels by entropy of the Madrid prior, then k-means (k=B) among them, nearest-to-centroid.
  priorbal  : k-means within each Madrid-predicted class, B/4 centroids each (balanced guess at the classes).
  iter      : batches of max(10, B/4): first batch = repr, then refit the LR of adapt_predict on labels so far and pick the
              next batch as k-means among the top-5*batch most uncertain (entropy under the current LR) pixels.
  iter_sp   : iter + spatial constraint: at most one pick per ~1 km block per batch (relaxed only if blocks run out).
Madrid prior = softmax of the per-city standardised Madrid log-probs (Z[:, :4]) by default (--prior raw: raw predict_proba).

Missing classes: adapt_predict works with any >=2 classes present (LR/LGBM just never predict the missing class). With
--fallback (default on) every missing class gets 5 pseudo-support pixels = the pool pixels with the highest Madrid prior
for that class (not counted as labels). If only one class exists and no fallback: constant prediction.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '8')
import sys, time, argparse, json
import numpy as np
sys.path.insert(0, '/home/participant-f1/team'); sys.path.insert(0, '/home/participant-f1/team/final')
import pipeline as PL
from common import summary, SHOTS
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

NJ = 8
PL.NJ = NJ
D = '/home/participant-f1/team/S/'
Z = np.load(D + 'Z.npy'); P0 = np.load(D + 'P0.npy'); ya = np.load(D + 'ya.npy')
POOL = np.load(D + 'pool_test.npy'); BLK = np.load(D + 'block.npy')
CL = np.array([1, 2, 3, 4])
N_LR = 44


def softmax(a):
    a = a - a.max(1, keepdims=True); e = np.exp(a); return e / e.sum(1, keepdims=True)


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(1)


PRIOR = None


def set_prior(kind):
    global PRIOR
    PRIOR = P0.astype(np.float64) if kind == 'raw' else softmax(Z[:, :4].astype(np.float64))


# ---------------------------------------------------------------- selection primitives
def kmeans_pick(cand, k, seed, spatial=False, exclude_blocks=None):
    """k-means (k clusters) on Z[cand]; return the candidate nearest each centroid (unique; optional one-per-block)."""
    cand = np.asarray(cand)
    if k >= len(cand):
        return cand.copy()
    X = Z[cand]
    if k <= 200:
        km = KMeans(k, n_init=1, random_state=seed).fit(X)
    else:
        km = MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=seed).fit(X)
    Dm = km.transform(X)                       # (len(cand), k)
    taken = np.zeros(len(cand), bool); blocks = set() if exclude_blocks is None else set(exclude_blocks)
    out = []
    for j in np.random.default_rng(seed).permutation(k):
        order = np.argsort(Dm[:, j])
        pick = None
        for i in order[:200] if spatial else order:
            if taken[i]:
                continue
            if spatial and BLK[cand[i]] in blocks:
                continue
            pick = i; break
        if pick is None:                         # spatial constraint impossible -> relax
            pick = next(i for i in order if not taken[i])
        taken[pick] = True; blocks.add(BLK[cand[pick]]); out.append(cand[pick])
    return np.array(out)


def lr_probs(lab, cand):
    """Probabilities (n_cand, 4) from adapt_predict's LR fitted on labels so far; prior for classes not yet labelled."""
    ys = ya[lab]; pres = np.unique(ys)
    if len(pres) < 2:
        return PRIOR[cand].copy()
    m = LogisticRegression(C=0.2, max_iter=3000, class_weight='balanced').fit(Z[lab, :N_LR], ys)
    p = m.predict_proba(Z[cand, :N_LR]); out = np.zeros((len(cand), 4))
    for j, c in enumerate(m.classes_):
        out[:, c - 1] = p[:, j]
    return out


def select(strategy, n, seed):
    B = 4 * n; rng = np.random.default_rng(seed)
    if strategy == 'rand_bal':
        yp = ya[POOL]
        return np.concatenate([POOL[rng.choice(np.where(yp == c)[0], n, replace=False)] for c in CL])
    if strategy == 'rand_unif':
        return rng.choice(POOL, B, replace=False)
    if strategy == 'repr':
        return kmeans_pick(POOL, B, seed)
    if strategy == 'uncdiv':
        cand = POOL[np.argsort(-entropy(PRIOR[POOL]))[:5 * B]]
        return kmeans_pick(cand, B, seed)
    if strategy == 'priorbal':
        pc = PRIOR[POOL].argmax(1) + 1; out = []
        for c in CL:
            mem = POOL[pc == c]
            if len(mem):
                out.append(kmeans_pick(mem, min(B // 4, len(mem)), seed))
        out = np.concatenate(out)
        if len(out) < B:                          # a predicted class too small: fill with representative picks
            rest = np.setdiff1d(POOL, out)
            out = np.concatenate([out, kmeans_pick(rest, B - len(out), seed)])
        return out
    if strategy in ('iter', 'iter_sp'):
        sp = strategy == 'iter_sp'; bs = max(10, B // 4)
        lab = kmeans_pick(POOL, min(bs, B), seed, spatial=sp)
        while len(lab) < B:
            k = min(bs, B - len(lab))
            rest = np.setdiff1d(POOL, lab)
            p = lr_probs(lab, rest)
            cand = rest[np.argsort(-entropy(p))[:5 * k]]
            lab = np.concatenate([lab, kmeans_pick(cand, k, seed + len(lab), spatial=sp)])
        return lab
    raise ValueError(strategy)


def topup(lab, n, seed, strategy, batch=10):
    """Interpretation (b): keep querying until every class has >= n labels."""
    rng = np.random.default_rng(seed + 999)
    lab = np.asarray(lab)
    while True:
        cnt = np.array([(ya[lab] == c).sum() for c in CL])
        if (cnt >= n).all():
            return lab
        rest = np.setdiff1d(POOL, lab)
        if len(rest) == 0:
            return lab
        if strategy in ('rand_unif', 'rand_bal'):  # random keeps drawing at random, one at a time
            lab = np.append(lab, rng.choice(rest)); continue
        defi = CL[cnt < n] - 1
        p = lr_probs(lab, rest)
        score = p[:, defi].max(1)                   # most likely to belong to a still-deficient class
        k = min(batch, len(rest))
        cand = rest[np.argsort(-score)[:5 * k]]
        lab = np.concatenate([lab, kmeans_pick(cand, k, seed + len(lab))])


# ---------------------------------------------------------------- scoring
def robust_adapt(sel, fallback=True):
    ys = ya[sel]; q = np.setdiff1d(POOL, sel); pres = np.unique(ys)
    miss = [c for c in CL if c not in pres]
    sup, ysup = sel, ys
    if fallback and miss:
        extra = [q[np.argsort(-PRIOR[q, c - 1])[:5]] for c in miss]
        sup = np.concatenate([sel] + extra); ysup = np.concatenate([ys] + [np.full(5, c) for c in miss])
    if len(np.unique(ysup)) < 2:
        pred = np.full(len(q), ysup[0])
    else:
        pred = PL.adapt_predict(Z, sup, ysup, q)
    return f1_score(ya[q], pred, average='macro'), len(miss)


def run(strategy, interp, shots, trials, fallback=True, prior='cal'):
    set_prior(prior)
    t = time.time(); ams = {}
    for n in shots:
        f1s, nl, nm, cc = [], [], [], []
        for s in range(trials):
            sel = select(strategy, n, s)
            if interp == 'b':
                sel = topup(sel, n, s, strategy)
            f, m = robust_adapt(sel, fallback)
            f1s.append(float(f)); nl.append(len(sel)); nm.append(m)
            cc.append([int((ya[sel] == c).sum()) for c in CL])
        cc = np.array(cc)
        ams[n] = dict(mean=float(np.mean(f1s)), std=float(np.std(f1s)), f1s=f1s,
                      labels_mean=float(np.mean(nl)), labels_std=float(np.std(nl)),
                      missing_classes_mean=float(np.mean(nm)), class_counts_mean=cc.mean(0).round(1).tolist(),
                      min_class_count_mean=float(cc.min(1).mean()))
        print(f'  {strategy}_{interp} n={n}: F1 {ams[n]["mean"]:.3f}+-{ams[n]["std"]:.3f}  labels {np.mean(nl):.0f}  '
              f'counts {cc.mean(0).round(1).tolist()}  missing {np.mean(nm):.2f}  [{int(time.time() - t)}s]', flush=True)
    return ams


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--strategies', default='rand_bal,rand_unif,repr,uncdiv,priorbal,iter,iter_sp')
    ap.add_argument('--interps', default='a,b')
    ap.add_argument('--shots', default=','.join(map(str, SHOTS)))
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--prior', default='cal')
    ap.add_argument('--no_fallback', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--nosave', action='store_true')
    a = ap.parse_args()
    shots = [int(v) for v in a.shots.split(',')]
    print('pool', len(POOL), 'class counts in pool', [int((ya[POOL] == c).sum()) for c in CL], flush=True)
    for st in a.strategies.split(','):
        for ip in a.interps.split(','):
            if st == 'rand_bal' and ip == 'b':
                continue                         # identical to (a): exactly n per class, 4n labels
            ams = run(st, ip, shots, a.trials, fallback=not a.no_fallback, prior=a.prior)
            notes = (f'active selection {st}, interp ({ip}) {"B=4n total" if ip == "a" else "query until every class >= n"}; '
                     f'pool=test half, score on non-selected pool pixels; Z=pipeline groups A; prior={a.prior}; '
                     f'fallback={not a.no_fallback}; trials={a.trials}; labels_mean per n: '
                     + ' '.join(f'{n}:{ams[n]["labels_mean"]:.0f}' for n in ams))
            if not a.nosave:
                summary(f'S_{st}{a.tag}_{ip}', None, ams, notes=notes)
    print('DONE', flush=True)
