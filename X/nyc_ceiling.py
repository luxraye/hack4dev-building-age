"""NYC diagnostic (hub: /home/participant-f1/.h4d/X/nyc_ceiling.py): how separable are the NYC labels at all?
Fully supervised within-NYC spatial-block CV (3 folds, ~1 km blocks) with the Stage 1 LightGBM recipe on the same
1088 NYC features. Not a transfer result; an upper reference for the few-shot numbers. -> X/results/NYC_ceiling.json"""
import os, sys, json, time
X_DIR = '/home/participant-f1/.h4d/X'
os.environ['H4D_CACHE'] = f'{X_DIR}/nyc_cache'
sys.path.insert(0, '/home/participant-f1/.h4d/submission')
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, confusion_matrix
import features as FT
import stage1_madrid as S1
FT.EPSG['NYC'] = 32618; FT.CLASS_EVENTS['NYC'] = 1945
t0 = time.time()
meta, X = FT.features('NYC'); y = meta.age_class.values
f1s, yt, yp = [], [], []
for tr, te in StratifiedGroupKFold(3, shuffle=True, random_state=42).split(X, y, meta.block.values):
    p = S1.madrid_lgbm(12).fit(X[tr], y[tr]).predict(X[te])
    f1s.append(f1_score(y[te], p, average='macro')); yt += list(y[te]); yp += list(p)
    print(round(f1s[-1], 4), int(time.time() - t0), flush=True)
rec = dict(name='NYC_ceiling', notes='supervised within-NYC LGBM (Stage 1 params), 3-fold spatial-block CV, all NYC labels',
           mean=float(np.mean(f1s)), std=float(np.std(f1s)), f1s=[float(v) for v in f1s],
           per_class=f1_score(yt, yp, average=None, labels=[1, 2, 3, 4]).round(4).tolist(),
           cm=confusion_matrix(yt, yp, labels=[1, 2, 3, 4], normalize='true').round(3).tolist())
json.dump(rec, open(f'{X_DIR}/results/NYC_ceiling.json', 'w'), indent=1)
print('DONE', rec['mean'], rec['per_class'], flush=True)
