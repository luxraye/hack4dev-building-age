"""Madrid spatial-block CV with and without neighbour smoothing (reproduces the Madrid score in the results table).

    python madrid_cv_smoothed.py [--n_jobs 12]

5-fold StratifiedGroupKFold over ~1 km blocks (seed 42, the first repeat of stage1_madrid.spatial_cv). For every fold,
the Stage 1 LightGBM is trained on the other folds; its test-fold log-probabilities are then blended with the mean of
their 5x5 neighbours (r = 2, w = 0.5, the setting used for Amsterdam, chosen on the Amsterdam dev half). Only
predictions of test-fold pixels serve as neighbours; no labels are used. Writes outputs/madrid_cv_smoothed.json.
Measured on the hub (4 Dec 2026): 0.642 without smoothing, 0.659 +- 0.015 with smoothing, better on 5/5 folds.
"""
import os, json, argparse
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
import features as FT
import stage1_madrid as S1
import stage2_amsterdam as S2


def main(n_jobs=12, r=S2.R_SMOOTH, w=S2.W_SMOOTH):
    meta, X = FT.features('Madrid'); y = meta.age_class.values
    px, py = meta.px_key.values, meta.py_key.values
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=FT.SEED)
    raw, sm = [], []
    for k, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y, meta.block.values)):
        m = S1.madrid_lgbm(n_jobs).fit(X[tr], y[tr])
        P = np.zeros((len(y), 4)); P[te] = m.predict_proba(X[te])
        valid = np.zeros(len(y), bool); valid[te] = True
        S = S2.smooth_scores(np.log(P + 1e-6), px, py, valid, r, w)
        raw.append(f1_score(y[te], P[te].argmax(1) + 1, average='macro'))
        sm.append(f1_score(y[te], S[te].argmax(1) + 1, average='macro'))
        print(f'fold {k}: raw {raw[-1]:.4f}  smoothed {sm[-1]:.4f}', flush=True)
    s = lambda f: dict(mean=float(np.mean(f)), std=float(np.std(f)), f1s=[round(float(v), 4) for v in f])
    rec = dict(raw=s(raw), smoothed=s(sm), r=r, w=w, folds='StratifiedGroupKFold 5, ~1 km blocks, seed 42',
               smoothed_wins=int(np.sum(np.array(sm) > np.array(raw))))
    os.makedirs(os.path.join(FT.HERE, 'outputs'), exist_ok=True)
    json.dump(rec, open(os.path.join(FT.HERE, 'outputs', 'madrid_cv_smoothed.json'), 'w'), indent=1)
    print(f"Madrid spatial CV: raw {rec['raw']['mean']:.4f}, smoothed {rec['smoothed']['mean']:.4f} +- "
          f"{rec['smoothed']['std']:.4f} ({rec['smoothed_wins']}/5 folds better)")
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n_jobs', type=int, default=12)
    main(ap.parse_args().n_jobs)
