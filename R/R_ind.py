"""Track R task 5: inductive fallback (uses NO unlabelled Amsterdam pixels).
Per trial: Amsterdam raw features z-scored with SUPPORT mean/std only -> Madrid LGBM log-probs (standardised with support
stats) + PCA fitted on the support only -> LR (C=0.2, balanced). No pseudo-labels.
Two variants:
  ind_cityrank : featsA percentile ranks as cached (computed over ALL Amsterdam pixels -> still transductive in the ranks; caveat)
  ind_madrank  : featsA ranks recomputed relative to Madrid's per-year distribution (fully inductive)
usage: python R_ind.py --groups AB --trials 10"""
import argparse, json, time, numpy as np, pandas as pd
from R_lib import *
sys.path.insert(0, '/home/participant-f1/.h4d/A')
import featsA as FA

ap = argparse.ArgumentParser()
ap.add_argument('--groups', default='AB')
ap.add_argument('--trials', type=int, default=10)
ap.add_argument('--pool', default='dev')
a = ap.parse_args()
groups = tuple(a.groups)


def featsA_madref(cube_a, cube_m):
    """featsA with each pixel's per-year percentile computed against MADRID's distribution (no Amsterdam statistics)."""
    sa, sm = FA.series(cube_a), FA.series(cube_m); f = {}
    for k, x in sa.items():
        FA.stats(x, k + '_', f)
        ref = np.sort(sm[k], 0); r = np.empty_like(x)
        for t in range(x.shape[1]):
            lo = np.searchsorted(ref[:, t], x[:, t], 'left'); hi = np.searchsorted(ref[:, t], x[:, t], 'right')
            r[:, t] = (lo + hi) / 2 / len(ref)
        FA.stats(r, 'rk' + k + '_', f, steps=True)
    return pd.DataFrame(f).astype(np.float32)


def raw_ams(groups, madrank):
    parts = []
    for g in groups:
        if g == 'A' and madrank:
            f = f'{CD}/Amsterdam_featA_madref.npy'
            if not os.path.exists(f):
                _, ca, _ = load_city('Amsterdam'); _, cm, _ = load_city('Madrid')
                X = featsA_madref(ca, cm).to_numpy(np.float32)
                assert X.shape[1] == np.load(f'{PL.FEAT_CACHE}/Amsterdam_featA.npy', mmap_mode='r').shape[1]
                np.save(f, X)
            parts.append(np.load(f))
        else:
            parts.append(np.load(f'{PL.FEAT_CACHE}/Amsterdam_feat{g}.npy'))
    return np.hstack(parts).astype(np.float64)


def inductive_scores(model, XR, sup_g, ys, q_g, n_pca=40, C=0.2):
    Xs = XR[sup_g]
    mu, sd = np.nanmean(Xs, 0), np.nanstd(Xs, 0)
    z = lambda X: np.clip(np.nan_to_num((X - mu) / (sd + 1e-9), nan=0.0, posinf=0.0, neginf=0.0), -10, 10).astype(np.float32)
    Zs, Zq = z(Xs), z(XR[q_g])
    Ls, Lq = np.log(model.predict_proba(Zs) + 1e-6), np.log(model.predict_proba(Zq) + 1e-6)
    m, s = Ls.mean(0), Ls.std(0) + 1e-9
    Ls, Lq = (Ls - m) / s, (Lq - m) / s
    k = min(n_pca, len(ys) - 1)
    pca = PCA(k, random_state=SEED).fit(Zs)
    Ps, Pq = pca.transform(Zs), pca.transform(Zq); sc = Ps[:, :1].std() + 1e-9
    Ws, Wq = np.hstack([Ls, Ps / sc]), np.hstack([Lq, Pq / sc])
    lr = lr_fit(Ws, ys, C)
    return np.log(lr.predict_proba(Wq) + 1e-6)


if __name__ == '__main__':
    am, ya, halves = ams_meta()
    pool = halves[a.pool]; yp = ya[pool]
    _, model = build(groups)
    XRs = {'ind_cityrank': raw_ams(groups, False), 'ind_madrank': raw_ams(groups, True)}
    F = {k: np.zeros((len(SHOTS), a.trials)) for k in XRs}
    t0 = time.time()
    for n, t, sup, q in draws(yp, a.trials):
        for k, XR in XRs.items():
            S = inductive_scores(model, XR, pool[sup], yp[sup], pool[q])
            F[k][SHOTS.index(n), t] = mf1(yp[q], CL[S.argmax(1)])
        if t == 0:
            print(n, {k: round(v[SHOTS.index(n), 0], 4) for k, v in F.items()}, int(time.time() - t0), flush=True)
    sfx = '' if a.trials == 10 else f'_t{a.trials}'
    np.savez(f'{RD}/R_ind_{a.groups}_{a.pool}{sfx}.npz', **F)
    rec = dict(name=f'R_ind_{a.groups}_{a.pool}', groups=groups, pool=a.pool, trials=a.trials,
               notes='inductive fallback: support-only z-score/PCA, no pseudo-labels; ind_cityrank keeps city-wide percentile ranks (transductive caveat), ind_madrank ranks vs Madrid distribution',
               variants={k: {str(n): dict(mean=float(v[i].mean()), std=float(v[i].std()), f1s=v[i].tolist()) for i, n in enumerate(SHOTS)}
                         | {'avg': float(v.mean())} for k, v in F.items()})
    json.dump(to_jsonable(rec), open(f'{RD}/R_ind_{a.groups}_{a.pool}{sfx}.json', 'w'), indent=1)
    print({k: round(v.mean(), 4) for k, v in F.items()}, 'DONE', flush=True)
