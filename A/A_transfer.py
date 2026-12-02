# Track A best transfer step (recovered from kernel). Xs/Xq columns: first 4 = Madrid log-probs,
# next 40 = PCA comps (LR uses first 44), rest PCA up to 80. Same logic now lives in final/pipeline.py:adapt_predict.
import numpy as np, lightgbm as lgb
from sklearn.linear_model import LogisticRegression


def st_lgb(Xs, ys, Xq, C=0.2, frac=0.4, wsup=5.0, blend=0.5):
    m = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Xs[:, :44], ys)
    p = m.predict_proba(Xq[:, :44]); cl = m.classes_; yh = cl[p.argmax(1)]; conf = p.max(1)
    sel = np.concatenate([np.where(yh == c)[0][np.argsort(-conf[yh == c])[:int(frac * (yh == c).sum())]] for c in cl])
    X2 = np.vstack([Xs, Xq[sel]]); y2 = np.concatenate([ys, yh[sel]]); w = np.concatenate([np.full(len(ys), wsup), np.ones(len(sel))])
    g = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, class_weight='balanced', n_jobs=4, verbose=-1, random_state=0).fit(X2, y2, sample_weight=w)
    pg = g.predict_proba(Xq)
    return cl[(blend * np.log(p + 1e-6) + (1 - blend) * np.log(pg + 1e-6)).argmax(1)]
