
# Track B experiment driver (run after B_change.py is importable). Reproduces B_* results.
import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/participant-f1/.h4d'); sys.path.insert(0,'/home/participant-f1/.h4d/B')
from common import *
import numpy as np, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
import B_change
mm, mc, mo = load_city('Madrid'); am, ac, ao = load_city('Amsterdam')
ym, gm, ya = mm.age_class.values, mm.block.values, am.age_class.values
Fm = B_change.change_features(mc, mo); Fa = B_change.change_features(ac, ao)
Bm = baseline_features(mc); Ba = baseline_features(ac)
P = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, class_weight='balanced', n_jobs=4, verbose=-1, random_state=SEED)
def fp(Xtr,ytr,Xte): return lgb.LGBMClassifier(**P).fit(Xtr,ytr).predict(Xte)
def cz(X):
    X=np.asarray(X,dtype=np.float64); return (X-np.nanmean(X,0))/(np.nanstd(X,0)+1e-9)
Xm = np.hstack([Fm.values,Bm.values]); Xa = np.hstack([Fa.values,Ba.values])
mad = madrid_cv(fp, Xm, ym, gm, n_repeats=1)
zm, za = cz(Xm), cz(Xa)          # per-city standardisation (unsupervised, all Amsterdam pixels)
LP = np.log(lgb.LGBMClassifier(**P).fit(zm, ym).predict_proba(za)+1e-6)
IDX = np.arange(len(ya))[:,None].astype(float)
def mix(Xs,ys,Xq):
    i=Xs[:,0].astype(int); j=Xq[:,0].astype(int)
    cls=np.unique(ys); mu=np.stack([za[i][ys==c].mean(0) for c in cls])
    def feat(k): return np.hstack([LP[k], -((za[k][:,None,:]-mu[None])**2).sum(-1)/za.shape[1]])
    return LogisticRegression(C=1.0,max_iter=2000,class_weight='balanced').fit(feat(i),ys).predict(feat(j))
ams = fewshot_eval(mix, IDX, ya)
summary('B_CB_mix', mad, ams, notes='change+baseline feats; LR on [Madrid logprobs, -proto dist]; per-city z')
