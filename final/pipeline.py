"""Combined pipeline: city-invariant features (A) + change-point features (B) + optional Presto (C)
-> Madrid LightGBM -> Amsterdam few-shot correction with self-training (A's transfer step).

Honesty: hyper-parameters were picked by the tracks on the full Amsterdam set, so here Amsterdam is split
into two halves by ~1 km spatial block. 'dev' = where tuning is allowed, 'test' = report-only.
Support and query are both drawn inside one half; unlabelled features of all Amsterdam pixels may be used
(per-city z-score, PCA, pseudo-labels), never their labels.
"""
import sys, os, time, json, hashlib
sys.path.insert(0, '/home/participant-f1/team'); sys.path.insert(0, '/home/participant-f1/team/A'); sys.path.insert(0, '/home/participant-f1/team/B')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from common import load_city, madrid_cv, fewshot_eval, summary, SEED, SHOTS
import featsA as FA
import B_change

NJ = 12
FEAT_CACHE = '/home/participant-f1/team/cache'


def city_z(X):
    X = np.asarray(X, dtype=np.float64)
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    Z = (X - mu) / (sd + 1e-9)
    return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def presto(meta, city):
    df = pd.read_parquet(f'/home/participant-f1/team/C/presto_{city}.parquet')
    df = meta[['px_key', 'py_key']].merge(df, on=['px_key', 'py_key'], how='left')
    return df.drop(columns=['px_key', 'py_key']).to_numpy(np.float32)


def features(city, groups=('A', 'B')):
    """Per-city z-scored feature matrix (unsupervised, uses only this city's pixels)."""
    meta, cube, obs = load_city(city)
    parts = []
    for g in groups:
        f = f'{FEAT_CACHE}/{city}_feat{g}.npy'
        if not os.path.exists(f):
            if g == 'A':
                X = FA.featsA(cube).to_numpy(np.float32)
            elif g == 'B':
                X = B_change.change_features(cube, obs).to_numpy(np.float32)
            elif g == 'C':
                X = presto(meta, city)
            np.save(f, X)
        parts.append(city_z(np.load(f)))
    return meta, np.hstack(parts)


P_MAD = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.5, class_weight='balanced', n_jobs=NJ, verbose=-1, random_state=SEED)


def madrid_model(Xm, ym):
    return lgb.LGBMClassifier(**P_MAD).fit(Xm, ym)


def transfer_inputs(model, Xa, n_pca=80):
    """Amsterdam representation: [4 Madrid log-probs, n_pca PCA comps fitted on all Amsterdam pixels]."""
    LP = np.log(model.predict_proba(Xa) + 1e-6)
    LP = (LP - LP.mean(0)) / (LP.std(0) + 1e-9)
    PC = PCA(n_pca, random_state=SEED).fit_transform(Xa)
    PC = PC / (PC[:, :1].std() + 1e-9)
    return np.hstack([LP, PC]).astype(np.float32)


def adapt_predict(Z, sup_idx, ys, q_idx, C=0.2, frac=0.4, wsup=5.0, blend=0.5, n_lr=44):
    """Track A's step: LR on [logP, PCA40] from support; pseudo-label the most confident 40% of all
    unlabelled Amsterdam pixels per class; LGBM on support (x5 weight) + pseudo-labels; blend log-probs."""
    Xs, Xq = Z[sup_idx], Z[q_idx]
    m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Xs[:, :n_lr], ys)
    p = m.predict_proba(Xq[:, :n_lr]); cl = m.classes_; yh = cl[p.argmax(1)]; conf = p.max(1)
    sel = np.concatenate([np.where(yh == c)[0][np.argsort(-conf[yh == c])[:int(frac * (yh == c).sum())]] for c in cl])
    X2 = np.vstack([Xs, Xq[sel]]); y2 = np.concatenate([ys, yh[sel]])
    w = np.concatenate([np.full(len(ys), wsup), np.ones(len(sel))])
    g = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, colsample_bytree=0.5,
                           subsample=0.8, subsample_freq=1, class_weight='balanced', n_jobs=NJ, verbose=-1, random_state=0)
    g.fit(X2, y2, sample_weight=w)
    pg = g.predict_proba(Xq)
    return cl[(blend * np.log(p + 1e-6) + (1 - blend) * np.log(pg + 1e-6)).argmax(1)]


def ams_halves(meta):
    h = np.array([int(hashlib.md5(b.encode()).hexdigest(), 16) % 2 for b in meta.block.values])
    return {'dev': np.where(h == 0)[0], 'test': np.where(h == 1)[0], 'all': np.arange(len(meta))}


def eval_ams(Z, ya, idx_pool, trials=10, **kw):
    """fewshot_eval restricted to a pool of Amsterdam pixels (support+query from the pool)."""
    yp = ya[idx_pool]
    def ap(Xs, ys, Xq):
        return adapt_predict(Z, idx_pool[Xs[:, 0].astype(int)], ys, idx_pool[Xq[:, 0].astype(int)], **kw)
    return fewshot_eval(ap, np.arange(len(yp))[:, None].astype(float), yp, trials=trials)


def run(name, groups, do_madrid_cv=True, pools=('test',), trials=10, notes='', **kw):
    t = time.time()
    mm, Xm = features('Madrid', groups); am, Xa = features('Amsterdam', groups)
    ym, gm, ya = mm.age_class.values, mm.block.values, am.age_class.values
    mad = None
    if do_madrid_cv:
        mad = madrid_cv(lambda a, b, c: lgb.LGBMClassifier(**P_MAD).fit(a, b).predict(c), Xm, ym, gm, n_repeats=1)
    model = madrid_model(Xm, ym)
    Z = transfer_inputs(model, Xa)
    zero = f1_score(ya, model.predict(Xa), average='macro')
    halves = ams_halves(am)
    out = {}
    for pool in pools:
        ams = eval_ams(Z, ya, halves[pool], trials=trials, **kw)
        out[pool] = summary(f'{name}_{pool}', mad, ams, notes=f'{notes} | groups={groups} pool={pool} zero-shot={zero:.3f} {kw}')
    print(f'  zero-shot {zero:.3f}  feats {Xm.shape[1]}  secs {int(time.time() - t)}')
    return out
