"""Stage 1: train the Madrid model on ALL Madrid pixels and save it.

    python stage1_madrid.py [--cv] [--n_jobs 12]

Saves  models/madrid_lgbm.joblib      LightGBM classifier (classes 1..4) on per-city z-scored [A | Presto] features
       models/city_scalers.npz        per-city mean/std of the raw features (Madrid_mu, Madrid_sd, Amsterdam_mu, ...)
--cv   also prints the spatial-block cross-validated macro F1 on Madrid (5 folds, whole ~1 km blocks held out).
"""
import os, json, time, argparse
import numpy as np, joblib, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
import features as FT

MODELS = os.path.join(FT.HERE, 'models')
P_MAD = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.5, class_weight='balanced', verbose=-1, random_state=FT.SEED)


def madrid_lgbm(n_jobs=12):
    return lgb.LGBMClassifier(**P_MAD, n_jobs=n_jobs)


def spatial_cv(X, y, groups, n_splits=5, repeats=1, n_jobs=12):
    f1s = []
    for r in range(repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=FT.SEED + r)
        for tr, te in cv.split(np.zeros(len(y)), y, groups):
            p = madrid_lgbm(n_jobs).fit(X[tr], y[tr]).predict(X[te])
            f1s.append(f1_score(y[te], p, average='macro'))
    return dict(mean=float(np.mean(f1s)), std=float(np.std(f1s)), f1s=[float(v) for v in f1s])


def scaler_stats():
    out = {}
    for city in ('Madrid', 'Amsterdam'):
        R = np.hstack([FT.raw_group(city, g) for g in FT.GROUPS]).astype(np.float64)
        out[f'{city}_mu'], out[f'{city}_sd'] = np.nanmean(R, 0), np.nanstd(R, 0)
    return out


def train(cv=False, n_jobs=12, cv_repeats=1):
    os.makedirs(MODELS, exist_ok=True); t = time.time()
    mm, Xm = FT.features('Madrid'); ym = mm.age_class.values
    res = {}
    if cv:
        res['madrid_cv'] = spatial_cv(Xm, ym, mm.block.values, repeats=cv_repeats, n_jobs=n_jobs)
        print(f"Madrid spatial-block CV macro F1: {res['madrid_cv']['mean']:.4f} +- {res['madrid_cv']['std']:.4f}", flush=True)
    model = madrid_lgbm(n_jobs).fit(Xm, ym)
    joblib.dump(model, f'{MODELS}/madrid_lgbm.joblib')
    np.savez(f'{MODELS}/city_scalers.npz', **scaler_stats())
    json.dump(dict(groups=FT.GROUPS, n_features=int(Xm.shape[1]), n_pixels=int(len(ym)), params=P_MAD, **res),
              open(f'{MODELS}/stage1_info.json', 'w'), indent=1)
    print(f'Stage 1 trained on {len(ym)} Madrid pixels x {Xm.shape[1]} features in {int(time.time() - t)}s -> {MODELS}', flush=True)
    return model, res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cv', action='store_true')
    ap.add_argument('--cv_repeats', type=int, default=1)
    ap.add_argument('--n_jobs', type=int, default=12)
    a = ap.parse_args()
    train(a.cv, a.n_jobs, a.cv_repeats)
