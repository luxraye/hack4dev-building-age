"""Track R: statistically defensible model choice.  Shared helpers.

Protocol: pipeline.ams_halves gives two spatial-block halves of Amsterdam, 'dev' and 'test'.
All choices on 'dev' (10 trials); 'test' touched once for the frozen config + organiser baseline.
Support draws replicate common.fewshot_eval exactly (rng = default_rng(SEED), same pool -> identical draws
for every config), so all comparisons are paired by trial.
"""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.path.insert(0, '/home/participant-f1/.h4d'); sys.path.insert(0, '/home/participant-f1/.h4d/final')
import numpy as np, joblib, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
import pipeline as PL
from common import SEED, SHOTS, load_city

NJ = 4
PL.NJ = NJ; PL.P_MAD['n_jobs'] = NJ
RD = '/home/participant-f1/.h4d/R'; CD = RD + '/cache'; os.makedirs(CD, exist_ok=True)
CL = np.array([1, 2, 3, 4])


def tag(groups):
    return ''.join(groups)


# ----------------------------------------------------------------------------- data
def build(groups):
    """Madrid LGBM (P_MAD) on per-city z-scored features of `groups`; Amsterdam transfer representation Z. Cached."""
    t = tag(groups); fz, fm = f'{CD}/Z_{t}.npy', f'{CD}/mad_{t}.pkl'
    if os.path.exists(fz) and os.path.exists(fm):
        return np.load(fz), joblib.load(fm)
    t0 = time.time()
    mm, Xm = PL.features('Madrid', groups); am, Xa = PL.features('Amsterdam', groups)
    model = PL.madrid_model(Xm, mm.age_class.values)
    Z = PL.transfer_inputs(model, Xa)
    np.save(fz, Z); joblib.dump(model, fm)
    print(f'built {t}: feats {Xm.shape[1]} secs {int(time.time() - t0)}', flush=True)
    return Z, model


def ams_meta():
    am, _, _ = load_city('Amsterdam')
    return am, am.age_class.values, PL.ams_halves(am)


def draws(yp, trials=10, shots=SHOTS):
    """Exactly the support draws of common.fewshot_eval for labels yp. Yields (n, t, sup_local, q_local)."""
    rng = np.random.default_rng(SEED)
    for n in shots:
        for t in range(trials):
            sup = np.concatenate([rng.choice(np.where(yp == c)[0], n, replace=False) for c in [1, 2, 3, 4]])
            q = np.ones(len(yp), bool); q[sup] = False
            yield n, t, sup, np.where(q)[0]


def mf1(y, p, k=4):
    """Fast macro F1 over classes 1..k (same as sklearn average='macro' when all classes present in y or p)."""
    cm = np.bincount((y - 1) * k + (p - 1), minlength=k * k).reshape(k, k)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    d = 2 * tp + fp + fn
    present = (cm.sum(0) + cm.sum(1)) > 0
    f = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
    return float(f[present].mean())


# ----------------------------------------------------------------------------- adapt pieces
def lr_fit(X, y, C=0.2):
    return LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(X, y)


def ordinal_logp(Xs, ys, Xq, C=0.2):
    """Three cumulative binary LRs (y>1, y>2, y>3), monotonised, combined into 4 class log-probs."""
    q = np.stack([lr_fit(Xs, (ys > k).astype(int), C).predict_proba(Xq)[:, 1] for k in (1, 2, 3)], 1)
    q = np.minimum.accumulate(q, axis=1)
    P = np.stack([1 - q[:, 0], q[:, 0] - q[:, 1], q[:, 1] - q[:, 2], q[:, 2]], 1)
    P = np.clip(P, 1e-6, None)
    return np.log(P / P.sum(1, keepdims=True))


def oof_lr_logp(Xs, ys, C=0.2):
    """5-fold stratified out-of-fold LR log-probs on the support set (support labels only)."""
    L = np.zeros((len(ys), 4))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xs, ys):
        L[te] = np.log(lr_fit(Xs[tr], ys[tr], C).predict_proba(Xs[te]) + 1e-6)
    return L


GRID = np.array(sorted(np.round(np.arange(-1.5, 1.501, 0.1), 2), key=lambda v: (abs(v), v)))


def fit_bias(L, ys, rounds=3):
    """Per-class additive log-prob biases maximising support OOF macro F1 (coordinate ascent; class 1 fixed at 0;
    ties broken towards the smallest |bias|)."""
    b = np.zeros(4)
    for _ in range(rounds):
        for c in (1, 2, 3):
            sc = []
            for g in GRID:
                bb = b.copy(); bb[c] = g; sc.append(mf1(ys, CL[(L + bb).argmax(1)]))
            b[c] = GRID[int(np.argmax(sc))]
    return b


def softmax(S):
    S = S - S.max(1, keepdims=True); E = np.exp(S); return E / E.sum(1, keepdims=True)


def em_prior(P, iters=200):
    """Saerens et al. (2002) EM estimate of the target class priors; training prior = uniform (balanced weights)."""
    pi0 = np.full(4, 0.25); pi = pi0.copy()
    for _ in range(iters):
        Q = P * (pi / pi0); Q /= Q.sum(1, keepdims=True); new = Q.mean(0)
        if np.abs(new - pi).max() < 1e-7:
            pi = new; break
        pi = new
    return pi


def selftrain_lgbm_logp(Xs, ys, Xq, p_lr, frac=0.4, wsup=5.0):
    """pipeline.adapt_predict's self-training step (identical hyper-parameters)."""
    yh = CL[p_lr.argmax(1)]; conf = p_lr.max(1)
    sel = np.concatenate([np.where(yh == c)[0][np.argsort(-conf[yh == c])[:int(frac * (yh == c).sum())]] for c in CL])
    X2 = np.vstack([Xs, Xq[sel]]); y2 = np.concatenate([ys, yh[sel]])
    w = np.concatenate([np.full(len(ys), wsup), np.ones(len(sel))])
    g = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, colsample_bytree=0.5,
                           subsample=0.8, subsample_freq=1, class_weight='balanced', n_jobs=NJ, verbose=-1, random_state=0)
    g.fit(X2, y2, sample_weight=w)
    return np.log(g.predict_proba(Xq) + 1e-6)


def all_variants(Z, sup_g, ys, q_g, n_lr=44, C=0.2, blend=0.5, selftrain=True):
    """Every dev variant for one trial. Returns dict name -> (score matrix S over query, larger = more likely)."""
    Xs, Xq = Z[sup_g], Z[q_g]
    Xs_l, Xq_l = Xs[:, :n_lr], Xq[:, :n_lr]
    m = lr_fit(Xs_l, ys, C); p = m.predict_proba(Xq_l); S_lr = np.log(p + 1e-6)
    S_ord = ordinal_logp(Xs_l, ys, Xq_l, C)
    S_lrord = 0.5 * S_lr + 0.5 * S_ord
    b = fit_bias(oof_lr_logp(Xs_l, ys, C), ys)
    V = {'lr': S_lr, 'ord': S_ord, 'lrord': S_lrord, 'lr_bias': S_lr + b}
    if selftrain:
        S_g = selftrain_lgbm_logp(Xs, ys, Xq, p)
        V['def'] = blend * S_lr + (1 - blend) * S_g
        V['defo'] = blend * S_lrord + (1 - blend) * S_g
        V['def_bias'] = V['def'] + b
    for k in [k for k in ('lr', 'def') if k in V]:
        pi = em_prior(softmax(V[k]))
        V[k + '_em'] = V[k] + np.log(pi / 0.25)
        V[k + '_em05'] = V[k] + 0.5 * np.log(pi / 0.25)
    return V, b


# ----------------------------------------------------------------------------- stats
def paired(a, b, B=10000, seed=0):
    """a, b: per-trial scores (same draws). Returns mean diff (a-b), 95% bootstrap CI, #trials a>b, #trials."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(diff=float(d.mean()), ci=[float(lo), float(hi)], wins=int((d > 0).sum()), n=int(len(d)))


def to_jsonable(o):
    if isinstance(o, dict): return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    return o
