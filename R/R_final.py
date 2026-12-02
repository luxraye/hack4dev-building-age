"""Track R task 6+7: the ONE run on the held-out 'test' half (trials=10) for the frozen final config (final_config.py)
and the organiser-style baseline (common.baseline_features, Madrid-scaled, nearest class mean) on identical draws.
Paired per-trial differences + 95% bootstrap CIs per n. Also exports the Google-Earth audit CSV (task 7)."""
import json, time, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from R_lib import *
from common import baseline_features
import final_config as FC

t0 = time.time()
am, ya, halves = ams_meta()
pool = halves['test']; yp = ya[pool]
model, Z = FC.fit_madrid(cache_dir=CD)

# organiser-style baseline representation
mm, cm_, _ = load_city('Madrid'); _, ca_, _ = load_city('Amsterdam')
sc = StandardScaler().fit(baseline_features(cm_).to_numpy(np.float64))
XB = sc.transform(baseline_features(ca_).to_numpy(np.float64)); del cm_, ca_


def proto(Xs, ys, Xq):
    P = np.stack([Xs[ys == c].mean(0) for c in CL])
    return CL[((Xq[:, None, :] - P[None]) ** 2).sum(-1).argmin(1)]


Ff, Fb = np.zeros((len(SHOTS), 10)), np.zeros((len(SHOTS), 10))
audit = None
for n, t, sup, q in draws(yp, 10):
    i = SHOTS.index(n)
    pred, prob = FC.adapt(n, pool[sup], yp[sup], query_idx=pool[q], Z=Z)
    Ff[i, t] = mf1(yp[q], pred)
    Fb[i, t] = mf1(yp[q], proto(XB[pool[sup]], yp[sup], XB[pool[q]]))
    if n == 25 and t == 0:
        audit = (pool[q], pred, prob)
    if t == 0:
        print(n, round(Ff[i, 0], 4), round(Fb[i, 0], 4), int(time.time() - t0), flush=True)
np.savez(f'{RD}/R_test.npz', final=Ff, baseline=Fb)

res = {}
for nm, F in (('final', Ff), ('baseline', Fb)):
    ams = {str(n): dict(mean=float(F[i].mean()), std=float(F[i].std()), f1s=F[i].tolist()) for i, n in enumerate(SHOTS)}
    rec = dict(name=f'R_test_{nm}', pool='test', trials=10, config=FC.describe() if nm == 'final' else
               'organiser-style: 58 baseline feats, StandardScaler fitted on Madrid, nearest class mean on support',
               amsterdam=ams, ams_avg=float(F.mean()))
    json.dump(to_jsonable(rec), open(f'{RD}/R_test_{nm}.json', 'w'), indent=1)
    res[nm] = rec
cmp_ = {str(n): paired(Ff[i], Fb[i]) for i, n in enumerate(SHOTS)}
cmp_['avg'] = paired(Ff.mean(0), Fb.mean(0))
json.dump(to_jsonable(dict(name='R_test_paired', note='final minus baseline, paired by support draw (test half, 10 trials)',
                           paired=cmp_)), open(f'{RD}/R_test_paired.json', 'w'), indent=1)
for n in SHOTS:
    i = SHOTS.index(n); c = cmp_[str(n)]
    print(f"n={n:3d} final {Ff[i].mean():.4f}+-{Ff[i].std():.4f}  base {Fb[i].mean():.4f}+-{Fb[i].std():.4f}  "
          f"diff {c['diff']:+.4f} [{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}] wins {c['wins']}/10", flush=True)
c = cmp_['avg']; print(f"avg final {Ff.mean():.4f} base {Fb.mean():.4f} diff {c['diff']:+.4f} [{c['ci'][0]:+.4f},{c['ci'][1]:+.4f}]", flush=True)

# ---- task 7: audit export (one n=25 trial on test)
from pyproj import Transformer
qg, pred, prob = audit
tr = Transformer.from_crs(32631, 4326, always_xy=True)
yq = ya[qg]; conf = prob.max(1)
c2 = np.where(yq == 2)[0]
wrong = c2[pred[c2] != 2]; wrong = wrong[np.argsort(-conf[wrong])][:50]
right = c2[pred[c2] == 2]; right = np.random.default_rng(0).choice(right, min(25, len(right)), replace=False)
rows = []
for status, idx in (('misclassified_high_conf', wrong), ('correct_random', right)):
    for j in idx:
        g = qg[j]; r = am.iloc[g]
        lon, lat = tr.transform(float(r.pixel_x), float(r.pixel_y))
        rows.append(dict(status=status, px_key=int(r.px_key), py_key=int(r.py_key), pixel_x=float(r.pixel_x), pixel_y=float(r.pixel_y),
                         lat=round(lat, 6), lon=round(lon, 6), weighted_mean_year=float(r.weighted_mean_year), true_class=2,
                         pred_class=int(pred[j]), confidence=round(float(conf[j]), 4),
                         **{f'p{k}': round(float(prob[j, k - 1]), 4) for k in CL}))
pd.DataFrame(rows).to_csv(f'{RD}/R_audit_class2_n25.csv', index=False)
print('audit rows', len(rows), 'DONE', int(time.time() - t0), flush=True)
