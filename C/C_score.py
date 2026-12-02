
# Track C scoring helpers (Presto embeddings)
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def cols(df,kind):
    if kind=='E4': return [c for c in df.columns if c.startswith('w')]
    if kind=='E12': return [c for c in df.columns if c.startswith('s12')]
    if kind=='Eall': return [c for c in df.columns if c.startswith('w') or c.startswith('s12')]
def zcity(X):  # unsupervised per-city standardisation using ALL pixels of that city (no labels)
    return StandardScaler().fit_transform(X)
def proto(Xs,ys,Xq):
    cl=np.unique(ys); P=np.stack([Xs[ys==c].mean(0) for c in cl])
    d=((Xq[:,None,:]-P[None])**2).sum(-1); return cl[d.argmin(1)]
def make_lr(C=0.1):
    def f(Xs,ys,Xq):
        m=LogisticRegression(C=C,max_iter=2000,class_weight='balanced'); m.fit(Xs,ys); return m.predict(Xq)
    return f
def lgb_fp(Xtr,ytr,Xte):
    m=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=63,subsample=0.8,subsample_freq=1,colsample_bytree=0.5,class_weight='balanced',n_jobs=4,verbose=-1,random_state=42)
    m.fit(Xtr,ytr); return m.predict(Xte)
