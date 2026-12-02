
import sys, json, time
sys.path.insert(0,'/home/participant-f1/team'); sys.path.insert(0,'/home/participant-f1/team/final'); sys.path.insert(0,'/home/participant-f1/team/A'); sys.path.insert(0,'/home/participant-f1/team/B')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pipeline as PL
from common import *
import featsA as FA, B_change
PL.NJ = 4; PL.P_MAD['n_jobs'] = 4
OUT = '/home/participant-f1/team/E/'
t0 = time.time()
G = ('A', 'B', 'C')
mm, Xm = PL.features('Madrid', G); am, Xa = PL.features('Amsterdam', G)
ym, gm, ya = mm.age_class.values, mm.block.values, am.age_class.values
_, mc, mo = load_city('Madrid'); _, ac, ao = load_city('Amsterdam')
names = list(FA.featsA(mc[:50]).columns) + list(B_change.change_features(mc[:50], mo[:50]).columns) + ['presto_%d' % i for i in range(640)]
fam = np.array(['A_rank' if n.startswith('rk') else 'A_raw' for n in names[:448]] + ['B_change'] * 119 + ['C_presto'] * 640)
assert len(names) == Xm.shape[1], (len(names), Xm.shape)
print('feats ok', Xm.shape, flush=True)
# Madrid OOF final model
oof = np.zeros(len(ym), int); fold = np.zeros(len(ym), int)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
for k, (tr, te) in enumerate(cv.split(np.zeros(len(ym)), ym, gm)):
    oof[te] = lgb.LGBMClassifier(**PL.P_MAD).fit(Xm[tr], ym[tr]).predict(Xm[te]); fold[te] = k
    print('fold', k, int(time.time() - t0), flush=True)
model = PL.madrid_model(Xm, ym)
gain = model.booster_.feature_importance('gain')
print('madrid done', flush=True)
# baseline Madrid RF OOF
Bm = np.nan_to_num(np.asarray(baseline_features(mc), dtype=np.float64)); Ba = np.nan_to_num(np.asarray(baseline_features(ac), dtype=np.float64))
boof = np.zeros(len(ym), int)
for k, (tr, te) in enumerate(cv.split(np.zeros(len(ym)), ym, gm)):
    boof[te] = RandomForestClassifier(300, n_jobs=4, random_state=SEED).fit(Bm[tr], ym[tr]).predict(Bm[te])
    print('rf fold', k, int(time.time() - t0), flush=True)
# Amsterdam n=25, 10 trials on test pool
Z = PL.transfer_inputs(model, Xa)
pool = PL.ams_halves(am)['test']; yp = ya[pool]
sc = StandardScaler().fit(Bm); Sa = sc.transform(Ba)
rng = np.random.default_rng(SEED)
tq, tp, tb, tt = [], [], [], []
for t in range(10):
    sup = np.concatenate([rng.choice(np.where(yp == c)[0], 25, replace=False) for c in [1, 2, 3, 4]])
    q = np.ones(len(pool), bool); q[sup] = False; ql = np.where(q)[0]
    pred = PL.adapt_predict(Z, pool[sup], yp[sup], pool[ql])
    mu = np.stack([Sa[pool[sup]][yp[sup] == c].mean(0) for c in [1, 2, 3, 4]])
    d = ((Sa[pool[ql]][:, None, :] - mu[None]) ** 2).sum(-1)
    bp = d.argmin(1) + 1
    tq.append(pool[ql]); tp.append(pred); tb.append(bp); tt.append(np.full(len(ql), t))
    print('trial', t, int(time.time() - t0), flush=True)
np.savez(OUT + 'e1.npz', oof=oof, fold=fold, boof=boof, gain=gain, names=np.array(names), fam=fam, pool=pool,
         tq=np.concatenate(tq), tp=np.concatenate(tp), tb=np.concatenate(tb), tt=np.concatenate(tt))
print('DONE', int(time.time() - t0), flush=True)
