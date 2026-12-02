"""Stage 2: adapt the Madrid model to Amsterdam with n labelled pixels per class.

    python stage2_amsterdam.py --n 25 [--seed 42] [--selection random|representative] [--inductive] [--pool all|dev|test]

    from stage2_amsterdam import adapt
    r = adapt(25, seed=42, selection='random')       # -> dict(f1, pred, query_idx, support_idx, class_counts, ...)

How it works (transductive=True, the default and the submitted configuration)
  1. Madrid's view: the Stage 1 LightGBM gives 4 class log-probabilities for every Amsterdam pixel (standardised).
  2. Amsterdam's own view: 80 PCA components of the per-city z-scored Amsterdam features (fitted on all Amsterdam
     pixels, no labels).  Z = [4 log-probs | 80 PCs].
  3. A logistic regression (C=0.2, balanced) on [4 log-probs, first 40 PCs] of the n x 4 labelled pixels "corrects"
     Madrid's guess.
  4. Self-training: the most confident 40% of every predicted class among the unlabelled Amsterdam pixels become
     pseudo-labels; a small LightGBM is trained on support (weight 5) + pseudo-labels; its log-probs are blended 50/50
     with the logistic regression's.  PEAK RULE (if enabled): for n >= 50 the LightGBM also sees the full 1088-dim
     per-city-z feature matrix and uses 20% pseudo-labels.
  Uses the unlabelled FEATURES of all Amsterdam pixels (z-score, PCA, pseudo-labels), never their labels.

transductive=False (inductive fallback, for labelling a city one pixel at a time): Amsterdam features are z-scored with
  the SUPPORT mean/std only, group-A percentile ranks are taken against Madrid's per-year distribution, PCA is fitted on the
  support only, no self-training.  Uses nothing but the support pixels (and Madrid).

Selection
  random          n random pixels of each class (the organisers' protocol; needs the labels to stratify).
  representative  budget 4n labels in total: k-means with k = 4n on Z of the pool, label the pixel nearest each centroid
                  (class counts are whatever those pixels turn out to be).  A class with no labelled pixel gets 5 pseudo-
                  support pixels: the unlabelled pixels with the highest Madrid probability for it (not counted as labels).
Score = macro F1 on every pool pixel that was not labelled.
"""
import os, sys, argparse, time
import numpy as np, joblib, lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import f1_score
import features as FT

MODELS = os.path.join(FT.HERE, 'models')
CL = np.array([1, 2, 3, 4])
N_PCA, N_LR, C_LR = 80, 44, 0.2
BASE = dict(frac=0.4, wsup=5.0, full=False, blend=0.5)
PEAK_RULE = True                    # n >= 50: second-stage LGBM also sees the full features, frac 0.2 (decided on dev)
N_JOBS = int(os.environ.get('H4D_NJOBS', 12))
_S = {}                             # lazy state: model, Z, Xa, ya, meta


def settings(n):
    cfg = dict(BASE)
    if PEAK_RULE and n >= 50:
        cfg.update(full=True, frac=0.2)
    return cfg


# ------------------------------------------------------------------------------------------------ state
def _model():
    if 'model' not in _S:
        f = f'{MODELS}/madrid_lgbm.joblib'
        if not os.path.exists(f):
            import stage1_madrid
            stage1_madrid.train(cv=False, n_jobs=N_JOBS)
        _S['model'] = joblib.load(f)
        _S['model'].set_params(n_jobs=N_JOBS)
    return _S['model']


def state():
    """Amsterdam transfer representation Z (cached per model file) + per-city-z features + labels."""
    if 'Z' not in _S:
        meta, Xa = FT.features('Amsterdam')
        model = _model()
        fz = f'{FT.CACHE}/Amsterdam_Z.npy'
        if os.path.exists(fz) and os.path.getmtime(fz) > os.path.getmtime(f'{MODELS}/madrid_lgbm.joblib'):
            Z = np.load(fz)
        else:
            LP = np.log(model.predict_proba(Xa) + 1e-6)
            LP = (LP - LP.mean(0)) / (LP.std(0) + 1e-9)
            PC = PCA(N_PCA, random_state=FT.SEED).fit_transform(Xa)
            PC = PC / (PC[:, :1].std() + 1e-9)
            Z = np.hstack([LP, PC]).astype(np.float32); np.save(fz, Z)
        _S.update(Z=Z, Xa=Xa, meta=meta, ya=meta.age_class.values, prior=_softmax(Z[:, :4].astype(np.float64)))
    return _S


def _softmax(S):
    S = S - S.max(1, keepdims=True); E = np.exp(S); return E / E.sum(1, keepdims=True)


def _lgbm():
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, colsample_bytree=0.5,
                              subsample=0.8, subsample_freq=1, class_weight='balanced', n_jobs=N_JOBS, verbose=-1, random_state=0)


# ------------------------------------------------------------------------------------------------ adaptation
def adapt_transductive(sup_idx, ys, q_idx, n):
    s = state(); Z, Xa = s['Z'], s['Xa']; cfg = settings(n)
    Xs, Xq = Z[sup_idx], Z[q_idx]
    m = LogisticRegression(C=C_LR, max_iter=3000, class_weight='balanced').fit(Xs[:, :N_LR], ys)
    p = m.predict_proba(Xq[:, :N_LR]); cl = m.classes_; yh = cl[p.argmax(1)]; conf = p.max(1)
    sel = np.concatenate([np.where(yh == c)[0][np.argsort(-conf[yh == c])[:int(cfg['frac'] * (yh == c).sum())]] for c in cl])
    y2 = np.concatenate([ys, yh[sel]]); w = np.concatenate([np.full(len(ys), cfg['wsup']), np.ones(len(sel))])
    if cfg['full']:
        A, Aq = np.hstack([Xs, Xa[sup_idx]]), np.hstack([Xq, Xa[q_idx]])
    else:
        A, Aq = Xs, Xq
    g = _lgbm().fit(np.vstack([A, Aq[sel]]), y2, sample_weight=w)
    S = cfg['blend'] * np.log(p + 1e-6) + (1 - cfg['blend']) * np.log(g.predict_proba(Aq) + 1e-6)
    return cl[S.argmax(1)]


def _inductive_raw():
    """Raw Amsterdam features with group-A ranks against Madrid's distribution (no Amsterdam-wide statistics)."""
    if 'XR' not in _S:
        f = f'{FT.CACHE}/Amsterdam_featA_madref.npy'
        if not os.path.exists(f):
            _, ca, _ = FT.load_city('Amsterdam'); _, cm, _ = FT.load_city('Madrid')
            np.save(f, FT.featsA(ca, ref_cube=cm).to_numpy(np.float32))
        parts = [np.load(f) if g == 'A' else FT.raw_group('Amsterdam', g) for g in FT.GROUPS]
        _S['XR'] = np.hstack(parts).astype(np.float64)
    return _S['XR']


def adapt_inductive(sup_idx, ys, q_idx, n_pca=40):
    XR = _inductive_raw(); model = _model()
    Xs = XR[sup_idx]; mu, sd = np.nanmean(Xs, 0), np.nanstd(Xs, 0)
    z = lambda X: np.clip(np.nan_to_num((X - mu) / (sd + 1e-9), nan=0.0, posinf=0.0, neginf=0.0), -10, 10).astype(np.float32)
    Zs, Zq = z(Xs), z(XR[q_idx])
    Ls, Lq = np.log(model.predict_proba(Zs) + 1e-6), np.log(model.predict_proba(Zq) + 1e-6)
    m, s = Ls.mean(0), Ls.std(0) + 1e-9; Ls, Lq = (Ls - m) / s, (Lq - m) / s
    pca = PCA(min(n_pca, len(ys) - 1), random_state=FT.SEED).fit(Zs)
    Ps, Pq = pca.transform(Zs), pca.transform(Zq); sc = Ps[:, :1].std() + 1e-9
    lr = LogisticRegression(C=C_LR, max_iter=3000, class_weight='balanced').fit(np.hstack([Ls, Ps / sc]), ys)
    return lr.predict(np.hstack([Lq, Pq / sc]))


def predict(support_idx, support_labels, query_idx, n=None, transductive=True):
    """Adapt with labels you supply (e.g. from a field survey) and label query_idx (row indices into the Amsterdam table)."""
    support_idx, ys, query_idx = np.asarray(support_idx), np.asarray(support_labels), np.asarray(query_idx)
    n = n if n is not None else max(1, len(ys) // 4)
    if len(np.unique(ys)) < 2:
        return np.full(len(query_idx), ys[0])
    return adapt_transductive(support_idx, ys, query_idx, n) if transductive else adapt_inductive(support_idx, ys, query_idx)


# ------------------------------------------------------------------------------------------------ selection
def select_random(ya, pool, n, seed):
    rng = np.random.default_rng(seed); yp = ya[pool]
    return np.concatenate([pool[rng.choice(np.where(yp == c)[0], n, replace=False)] for c in CL])


def select_representative(Z, pool, n, seed):
    k = 4 * n; X = Z[pool]
    km = KMeans(k, n_init=1, random_state=seed).fit(X) if k <= 200 else \
        MiniBatchKMeans(k, batch_size=4096, n_init=3, random_state=seed).fit(X)
    D = km.transform(X); taken = np.zeros(len(pool), bool); out = []
    for j in np.random.default_rng(seed).permutation(k):
        i = next(i for i in np.argsort(D[:, j]) if not taken[i]); taken[i] = True; out.append(pool[i])
    return np.array(out)


def adapt(n, seed=42, selection='random', transductive=True, pool='all'):
    """Draw/choose the support set inside pool ('all' | 'dev' | 'test' | index array), adapt, and score on the
    remaining pool pixels. Returns dict(f1, pred, query_idx, support_idx, n_labels, class_counts, missing_classes)."""
    s = state(); ya = s['ya']
    pool = FT.ams_halves(s['meta'])[pool] if isinstance(pool, str) else np.asarray(pool)
    if selection == 'random':
        sel = select_random(ya, pool, n, seed)
    elif selection == 'representative':
        if not transductive:
            raise ValueError('representative selection clusters the unlabelled pool; use transductive=True')
        sel = select_representative(s['Z'], pool, n, seed)
    else:
        raise ValueError(selection)
    ys = ya[sel]; q = np.setdiff1d(pool, sel)
    miss = [c for c in CL if c not in ys]; sup, ysup = sel, ys
    if miss:                                   # only possible with representative selection
        extra = [q[np.argsort(-s['prior'][q, c - 1])[:5]] for c in miss]
        sup = np.concatenate([sel] + extra); ysup = np.concatenate([ys] + [np.full(5, c) for c in miss])
    pred = predict(sup, ysup, q, n, transductive)
    return dict(f1=float(f1_score(ya[q], pred, average='macro')), pred=pred, query_idx=q, support_idx=sel,
                n_labels=int(len(sel)), class_counts=[int((ys == c).sum()) for c in CL], missing_classes=len(miss))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=25)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--selection', default='random', choices=['random', 'representative'])
    ap.add_argument('--inductive', action='store_true')
    ap.add_argument('--pool', default='all')
    a = ap.parse_args()
    t = time.time()
    r = adapt(a.n, a.seed, a.selection, not a.inductive, a.pool)
    print(f"n={a.n} seed={a.seed} selection={a.selection} transductive={not a.inductive} pool={a.pool}: "
          f"macro F1 {r['f1']:.4f} on {len(r['query_idx'])} pixels | labels {r['n_labels']} {r['class_counts']} | {time.time() - t:.0f}s")
