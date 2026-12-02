"""Shared data + evaluation harness for the team. Every experiment uses this so scores are comparable.

Usage:
    import sys; sys.path.insert(0, '/home/participant-f1/team')
    from common import *
    m_meta, m_cube, m_obs = load_city('Madrid')      # cube: (N, 42 years, 6 bands), gap-filled
    a_meta, a_cube, a_obs = load_city('Amsterdam')
"""
import os, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, confusion_matrix

SEED = 42
BANDS = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
CLASS_EVENTS = {'Amsterdam': 1945, 'Madrid': 1960}
BLUE_MAX = 15000
DATA = '/home/participant-f1/Building_Age_Classification/data'
TEAM = '/home/participant-f1/team'
CACHE = f'{TEAM}/cache'
RESULTS = f'{TEAM}/results'
SHOTS = [5, 25, 50, 100, 200]
BLOCK = 33                                 # spatial block = 33 px * 30 m ~ 1 km
YEARS = np.arange(1983, 2025)
os.makedirs(CACHE, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)


def age_class(year, city):
    ev = CLASS_EVENTS[city]
    return np.digitize(year, [ev, 1984, 2004], right=True) + 1   # 1..4, right-closed like pd.cut


def _build(city):
    path = f"{DATA}/{'madrid_train' if city == 'Madrid' else 'amsterdam_data'}.parquet"
    df = pd.read_parquet(path)
    out = df[['px_key', 'py_key', 'year', 'weighted_mean_year', 'coverage', 'pixel_x', 'pixel_y']].copy()
    for b in BANDS:
        col = np.full(len(df), np.nan)
        for s in (1, 2, 3):
            bc, qc = f'{b}_{s}', f'qa_valid_{s}'
            if bc in df and qc in df:
                v = df[qc].fillna(False).to_numpy(bool)
                col = np.where(np.isnan(col) & v, df[bc].to_numpy(float), col)
        out[b] = col
    out = out.dropna(subset=BANDS)
    out = out[out['Blue'] <= BLUE_MAX]
    meta = (out.groupby(['px_key', 'py_key'])
               .agg(weighted_mean_year=('weighted_mean_year', 'first'), coverage=('coverage', 'first'),
                    pixel_x=('pixel_x', 'first'), pixel_y=('pixel_y', 'first'))
               .reset_index())
    meta['city'] = city
    meta['age_class'] = age_class(meta['weighted_mean_year'].to_numpy(), city)
    meta['block'] = (meta['px_key'] // BLOCK).astype(str) + '_' + (meta['py_key'] // BLOCK).astype(str)
    idx = pd.MultiIndex.from_frame(meta[['px_key', 'py_key']])
    cube = np.full((len(meta), len(YEARS), len(BANDS)), np.nan, dtype=np.float32)
    out = out.drop_duplicates(['px_key', 'py_key', 'year'])
    rows = idx.get_indexer(pd.MultiIndex.from_frame(out[['px_key', 'py_key']]))
    cols = out['year'].to_numpy() - YEARS[0]
    ok = (rows >= 0) & (cols >= 0) & (cols < len(YEARS))
    cube[rows[ok], cols[ok], :] = out.loc[ok, BANDS].to_numpy(np.float32)
    obs = ~np.isnan(cube[:, :, 0])
    for b in range(len(BANDS)):
        cube[:, :, b] = pd.DataFrame(cube[:, :, b]).interpolate(axis=1, limit_direction='both').to_numpy()
    return meta, cube, obs


def load_city(city):
    """Returns meta (DataFrame, one row per pixel), cube (N, 42, 6) gap-filled float32, obs (N, 42) bool observed mask."""
    f = f'{CACHE}/{city}.npz'
    if not os.path.exists(f):
        meta, cube, obs = _build(city)
        meta.to_parquet(f'{CACHE}/{city}_meta.parquet')
        np.savez_compressed(f, cube=cube, obs=obs)
    z = np.load(f)
    meta = pd.read_parquet(f'{CACHE}/{city}_meta.parquet')
    return meta, z['cube'], z['obs']


def indices(cube):
    """Spectral indices per year. Returns dict name -> (N, T)."""
    B, G, R, N, S1, S2 = [cube[:, :, i] for i in range(6)]
    e = 1e-6
    return {'NDVI': (N - R) / (N + R + e), 'NDBI': (S1 - N) / (S1 + N + e), 'UI': (S2 - N) / (S2 + N + e),
            'MNDWI': (G - S1) / (G + S1 + e), 'BSI': ((S1 + R) - (N + B)) / ((S1 + R) + (N + B) + e)}


def baseline_features(cube):
    """Replicates the organisers' notebook-3 features (58; the 2 coverage flags are omitted)."""
    early, late = YEARS <= 2003, YEARS >= 2004
    f = {}
    for i, b in enumerate(BANDS):
        x = cube[:, :, i]
        f[f'{b}_mean'], f[f'{b}_std'] = x.mean(1), x.std(1, ddof=1)
        f[f'{b}_early_mean'], f[f'{b}_early_std'] = x[:, early].mean(1), x[:, early].std(1, ddof=1)
        f[f'{b}_late_mean'], f[f'{b}_late_std'] = x[:, late].mean(1), x[:, late].std(1, ddof=1)
        d = np.diff(x, axis=1)
        f[f'd_{b}_mean'], f[f'd_{b}_std'] = d.mean(1), d.std(1, ddof=1)
    for k, v in indices(cube).items():
        f[f'{k}_mean'], f[f'{k}_std'] = v.mean(1), v.std(1, ddof=1)
    return pd.DataFrame(f)


def madrid_cv(fit_predict, X, y, groups, n_splits=5, n_repeats=2):
    """Spatial-block CV (whole ~1 km blocks held out). fit_predict(Xtr, ytr, Xte) -> y_pred.
    Returns dict(mean, std, f1s, cm) with row-normalised confusion matrix pooled over folds."""
    f1s, yt, yp = [], [], []
    isdf = isinstance(X, pd.DataFrame)
    for r in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED + r)
        for tr, te in cv.split(np.zeros(len(y)), y, groups):
            Xtr = X.iloc[tr] if isdf else X[tr]
            Xte = X.iloc[te] if isdf else X[te]
            p = fit_predict(Xtr, y[tr], Xte)
            f1s.append(f1_score(y[te], p, average='macro')); yt += list(y[te]); yp += list(p)
    cm = confusion_matrix(yt, yp, labels=[1, 2, 3, 4], normalize='true')
    return dict(mean=float(np.mean(f1s)), std=float(np.std(f1s)), f1s=[float(v) for v in f1s], cm=cm.round(3).tolist())


def fewshot_eval(adapt_predict, X, y, shots=SHOTS, trials=10):
    """Amsterdam few-shot protocol (as organiser notebook 4). adapt_predict(X_support, y_support, X_query) -> y_pred.
    Support = n random pixels per class; query = all remaining pixels. Returns {n: dict(mean, std, f1s)}."""
    isdf = isinstance(X, pd.DataFrame)
    rng = np.random.default_rng(SEED)
    out = {}
    for n in shots:
        f1s = []
        for t in range(trials):
            sup = np.concatenate([rng.choice(np.where(y == c)[0], n, replace=False) for c in [1, 2, 3, 4]])
            q = np.ones(len(y), bool); q[sup] = False
            Xs = X.iloc[sup] if isdf else X[sup]
            Xq = X.iloc[np.where(q)[0]] if isdf else X[q]
            p = adapt_predict(Xs, y[sup], Xq)
            f1s.append(f1_score(y[q], p, average='macro'))
        out[n] = dict(mean=float(np.mean(f1s)), std=float(np.std(f1s)), f1s=[float(v) for v in f1s])
    return out


def summary(name, madrid=None, ams=None, notes=''):
    """Print a one-line summary and save results/<name>.json."""
    rec = dict(name=name, time=time.strftime('%H:%M'), notes=notes, madrid=madrid, amsterdam=ams)
    if ams:
        rec['ams_avg'] = float(np.mean([ams[n]['mean'] for n in ams]))
    json.dump(rec, open(f'{RESULTS}/{name}.json', 'w'), indent=1, default=str)
    line = f"{name:28s} | Madrid {madrid['mean']:.3f}+-{madrid['std']:.3f}" if madrid else f'{name:28s} | Madrid   -  '
    if ams:
        line += ' | Ams ' + ' '.join(f"{n}:{ams[n]['mean']:.3f}" for n in ams) + f" | avg {rec['ams_avg']:.3f}"
    print(line)
    return rec


def leaderboard():
    import glob
    rows = []
    for f in sorted(glob.glob(f'{RESULTS}/*.json')):
        r = json.load(open(f))
        row = dict(name=r['name'], time=r['time'], notes=r.get('notes', ''), madrid=(r['madrid'] or {}).get('mean'), ams_avg=r.get('ams_avg'))
        for n, v in (r.get('amsterdam') or {}).items():
            row[f'ams_{n}'] = v['mean']
        rows.append(row)
    return pd.DataFrame(rows).sort_values('ams_avg', ascending=False)
