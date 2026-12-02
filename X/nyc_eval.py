"""NYC third-city test, step 2: features + frozen-model evaluation (hub: /home/participant-f1/.h4d/X/nyc_eval.py).
Treats NYC as a new city with exactly the submission code: features.features('NYC') (group A with NYC-relative ranks +
Presto with lat/lon from EPSG:32618, per-city z), the FROZEN Stage 1 Madrid LightGBM (submission/models/madrid_lgbm.joblib),
and stage2_amsterdam.adapt() with its state (Z = [4 std log-probs | 80 PCs]) built for NYC by the same code as state().
Also: zero-shot (frozen model, no adaptation) and the organiser-style baseline (common.baseline_features, StandardScaler
fitted on Madrid, nearest class mean on the support) on identical random draws (trial t: seed 42 + t).
Writes X/results/NYC_*.json. Nothing in submission/ is written (cache dir = X/nyc_cache)."""
import os, sys, json, time
X_DIR = '/home/participant-f1/.h4d/X'
os.environ['H4D_CACHE'] = f'{X_DIR}/nyc_cache'
os.environ.setdefault('H4D_NJOBS', '12')
sys.path.insert(0, '/home/participant-f1/.h4d/submission'); sys.path.insert(1, '/home/participant-f1/.h4d')
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, confusion_matrix
import features as FT
FT.EPSG['NYC'] = 32618; FT.CLASS_EVENTS['NYC'] = 1945
import stage2_amsterdam as S2
import common as CM

T0 = time.time(); RES = f'{X_DIR}/results'; os.makedirs(RES, exist_ok=True)
CITY, TRIALS, SHOTS = 'NYC', 10, [5, 25, 50, 100, 200]
CL = np.array([1, 2, 3, 4])


def log(*a):
    print(f'[{int(time.time() - T0)}s]', *a, flush=True)


assert FT.CACHE == f'{X_DIR}/nyc_cache', FT.CACHE
meta, Xn = FT.features(CITY)                             # builds + caches NYC_featA.npy / NYC_featC.npy
y = meta.age_class.values
counts = {int(c): int((y == c).sum()) for c in CL}
log('NYC features', Xn.shape, 'class counts', counts)
model = S2._model()
assert model.n_features_in_ == Xn.shape[1], (model.n_features_in_, Xn.shape)

# ---- Stage 2 state for NYC: identical computation to stage2_amsterdam.state()
P = model.predict_proba(Xn)
LP = np.log(P + 1e-6); LP = (LP - LP.mean(0)) / (LP.std(0) + 1e-9)
PC = PCA(S2.N_PCA, random_state=FT.SEED).fit_transform(Xn); PC = PC / (PC[:, :1].std() + 1e-9)
Z = np.hstack([LP, PC]).astype(np.float32)
S2._S.update(Z=Z, Xa=Xn, meta=meta, ya=y, prior=S2._softmax(Z[:, :4].astype(np.float64)))

# ---- zero-shot
zs = model.classes_[P.argmax(1)]
zero = dict(f1=float(f1_score(y, zs, average='macro')), per_class=f1_score(y, zs, average=None, labels=CL).round(4).tolist(),
            pred_counts={int(c): int((zs == c).sum()) for c in CL},
            cm=confusion_matrix(y, zs, labels=CL, normalize='true').round(3).tolist())
log('zero-shot macro F1', round(zero['f1'], 4), zero['pred_counts'])

# ---- organiser-style baseline representation (Madrid-scaled 58 features)
_, cm_, _ = CM.load_city('Madrid'); _, cn_, _ = FT.load_city(CITY)
sc = StandardScaler().fit(CM.baseline_features(cm_).to_numpy(np.float64))
XB = np.nan_to_num(sc.transform(CM.baseline_features(cn_).to_numpy(np.float64))); del cm_, cn_


def proto(Xs, ys, Xq):
    Pm = np.stack([Xs[ys == c].mean(0) for c in CL])
    return CL[((Xq[:, None, :] - Pm[None]) ** 2).sum(-1).argmin(1)]


shots = [n for n in SHOTS if min(counts.values()) >= 3 * n]      # need >= 3n pixels per class (n=200 -> 600)
dropped = [n for n in SHOTS if n not in shots]
log('shots', shots, 'dropped', dropped)
F = {k: {n: [] for n in shots} for k in ('ours_random', 'ours_repr', 'baseline')}
extra = {n: [] for n in shots}
for n in shots:
    for t in range(TRIALS):
        r = S2.adapt(n, seed=FT.SEED + t, selection='random')
        sup, q = r['support_idx'], r['query_idx']
        F['ours_random'][n].append(r['f1'])
        F['baseline'][n].append(float(f1_score(y[q], proto(XB[sup], y[sup], XB[q]), average='macro')))
        rp = S2.adapt(n, seed=FT.SEED + t, selection='representative')
        F['ours_repr'][n].append(rp['f1']); extra[n].append(dict(class_counts=rp['class_counts'], missing=rp['missing_classes']))
    log(f'n={n}', ' '.join(f'{k} {np.mean(F[k][n]):.4f}+-{np.std(F[k][n]):.4f}' for k in F))

NOTES = {'ours_random': 'frozen Madrid LGBM + stage2_amsterdam.adapt (transductive, peak rule) on NYC, random n per class, seed 42+t',
         'ours_repr': 'same, selection=representative (k-means 4n on NYC Z); class_counts in extra',
         'baseline': 'organiser-style: 58 baseline feats, StandardScaler fitted on Madrid, nearest class mean; same draws as ours_random'}
info = json.load(open(f'{X_DIR}/nyc_cache/nyc_build_info.json'))
s1 = json.load(open('/home/participant-f1/.h4d/submission/models/stage1_info.json'))
for k in F:
    nyc = {str(n): dict(mean=float(np.mean(v)), std=float(np.std(v)), f1s=[float(a) for a in v]) for n, v in F[k].items()}
    rec = dict(name=f'NYC_{k}', time=time.strftime('%H:%M'), notes=NOTES[k], madrid=s1.get('madrid_cv'), nyc=nyc,
               nyc_avg=float(np.mean([nyc[s]['mean'] for s in nyc])), shots_dropped=dropped, class_counts=counts,
               zero_shot_f1=zero['f1'])
    if k == 'ours_repr':
        rec['extra'] = {str(n): v for n, v in extra.items()}
    if k != 'baseline':
        b = F['baseline']
        rec['wins_vs_baseline'] = {str(n): int(sum(a > c for a, c in zip(F[k][n], b[n]))) for n in shots}
    json.dump(rec, open(f'{RES}/NYC_{k}.json', 'w'), indent=1)
json.dump(dict(name='NYC_zeroshot', notes='frozen Madrid LGBM applied to NYC per-city-z features, all pixels', **zero),
          open(f'{RES}/NYC_zeroshot.json', 'w'), indent=1)
json.dump(dict(name='NYC_data', n_pixels=int(len(y)), **info), open(f'{RES}/NYC_data.json', 'w'), indent=1)
log('DONE')
