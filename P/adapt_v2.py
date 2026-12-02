"""n-dependent Amsterdam adaptation (v2). Stage 1: logistic regression on Z[:, :44] (Madrid log-probs + 40 PCA)
from the support set. Stage 2: pseudo-label the most confident 'frac' of every class among unlabelled Amsterdam
pixels, train a LightGBM on support (weight wsup) + pseudo-labels. Optional stage 3: Amsterdam-only LightGBM on
full features (support + pseudo-labels). Final = weighted sum of log-probs (wl, wg, w3).
Settings depend on n (labelled pixels per class) through RULES: the entry with the largest min_n <= n applies."""
import numpy as np, lightgbm as lgb
from sklearn.linear_model import LogisticRegression

NJ = 4
BASE = dict(C=0.2, frac=0.4, wsup=5.0, n_est=200, leaves=15, lr=0.05, full=False, wl=0.5, wg=0.5, w3=0.0, n_lr=44)
# Tuned on Amsterdam pool 'dev' only. n>=50 per class: second-stage LGBM also sees the full ABC per-city-z features
# (1207 dims) and uses fewer pseudo-labels (frac 0.2). n<50: unchanged original step (Z only, frac 0.4).
# Bigger LGBM (500 trees/31 leaves), LR/LGBM blend 0.3/0.7, and a third Amsterdam-only LGBM (w3) gave no dev gain.
RULES = [(0, {}), (50, dict(full=True, frac=0.2))]


def settings(n, rules=None):
    cfg = dict(BASE)
    for mn, upd in sorted(rules or RULES, key=lambda r: r[0]):
        if n >= mn:
            cfg.update(upd)
    return cfg


def _lgb(n_est, leaves, lr, cs=0.5, mcs=20):
    return lgb.LGBMClassifier(n_estimators=n_est, learning_rate=lr, num_leaves=leaves, min_child_samples=mcs, colsample_bytree=cs,
                              subsample=0.8, subsample_freq=1, class_weight='balanced', n_jobs=NJ, verbose=-1, random_state=0)


def adapt_predict_v2(Z, Xa_full, sup_idx, ys, q_idx, n=None, rules=None):
    cfg = settings(n if n is not None else len(ys) // 4, rules)
    Xs, Xq = Z[sup_idx], Z[q_idx]
    k = cfg['n_lr']
    m = LogisticRegression(C=cfg['C'], max_iter=3000, class_weight='balanced').fit(Xs[:, :k], ys)
    p = m.predict_proba(Xq[:, :k]); cl = m.classes_; yh = cl[p.argmax(1)]; conf = p.max(1)
    sel = np.concatenate([np.where(yh == c)[0][np.argsort(-conf[yh == c])[:int(cfg['frac'] * (yh == c).sum())]] for c in cl])
    y2 = np.concatenate([ys, yh[sel]])
    w = np.concatenate([np.full(len(ys), cfg['wsup']), np.ones(len(sel))])
    if cfg['full']:
        A = np.hstack([Z[sup_idx], Xa_full[sup_idx]]); Aq = np.hstack([Z[q_idx], Xa_full[q_idx]])
    else:
        A, Aq = Xs, Xq
    g = _lgb(cfg['n_est'], cfg['leaves'], cfg['lr']).fit(np.vstack([A, Aq[sel]]), y2, sample_weight=w)
    s = cfg['wl'] * np.log(p + 1e-6) + cfg['wg'] * np.log(g.predict_proba(Aq) + 1e-6)
    if cfg['w3'] > 0:
        F, Fq = Xa_full[sup_idx], Xa_full[q_idx]
        g3 = _lgb(cfg['n_est'], cfg['leaves'], cfg['lr'], cs=0.3).fit(np.vstack([F, Fq[sel]]), y2, sample_weight=w)
        s = s + cfg['w3'] * np.log(g3.predict_proba(Fq) + 1e-6)
    return cl[s.argmax(1)]
