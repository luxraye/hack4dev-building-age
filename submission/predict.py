"""Inference on new data, e.g. the organisers' held-out Madrid / Amsterdam test sets.

    python predict.py --test madrid_test.parquet --city Madrid --out pred_madrid.csv
    python predict.py --test amsterdam_test.parquet --city Amsterdam --n 25 --seed 42 --out pred_ams.csv
          [--selection random|representative] [--inductive] [--no_smooth] [--transfer amsterdam_data.parquet] [--n_jobs 6]

    from predict import predict_file
    r = predict_file('amsterdam_test.parquet', 'Amsterdam', n=25, seed=42, out_csv='pred.csv')   # r['f1'], r['cm'], r['df']

Input: one parquet in the organiser layout (one row per pixel-year: px_key, py_key, year, pixel_x, pixel_y, coverage,
Blue_1..SWIR2_3, qa_valid_1..3, optionally weighted_mean_year). Output CSV: px_key, py_key, pred_class (1-4), confidence
(the winning class probability / normalised score). If weighted_mean_year is present, macro F1 and the confusion matrix
are printed.

Nothing here changes the model: the data cube, group-A and Presto features, Stage 1 and Stage 2 are the functions of
features.py / stage1_madrid.py / stage2_amsterdam.py. The only new step is how a NEW pixel is placed in its city:
  * group-A percentile ranks: a test pixel is ranked against the TRAINING file's per-year distribution of that city
    (features.pct_rank with ref = training cube: midpoint of np.searchsorted left/right, which equals the within-city
    rank used in training for any pixel that is itself in the training file);
  * per-city z-score: with the training file's mean / std (= models/city_scalers.npz for the shipped files).
  So a small test file (e.g. 500 pixels) cannot distort ranks or z-scores.

Madrid    the shipped Stage 1 LightGBM (models/madrid_lgbm.joblib) is applied to the test pixels (Stage 1 has no
          adaptation step; --n/--seed/--no_smooth are ignored).
Amsterdam Stage 2 is adapted with n labelled pixels per class drawn (seed) from the transfer file (amsterdam_data.parquet,
          the provided labelled Amsterdam data). The transductive steps (PCA, Madrid log-prob standardisation,
          self-training pseudo-labels, neighbour smoothing) use the unlabelled pixels of BOTH the transfer file and the
          test file; no test label is ever used. Pixels of the test file that also occur in the transfer file are
          removed from the transfer side (they can never be labelled support).
"""
import os, time, argparse
import numpy as np, pandas as pd, joblib
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, confusion_matrix
import features as FT
import stage2_amsterdam as S2

CL = np.array([1, 2, 3, 4])
_MEMO = {}


# ------------------------------------------------------------------------------------------------ raw data
def load_raw(src, city):
    """features._build for any organiser-format parquet path or DataFrame -> meta, cube (N, 42, 6), obs.
    weighted_mean_year is optional (age_class = 0 when it is missing)."""
    df = pd.read_parquet(src) if isinstance(src, str) else src
    has_y = 'weighted_mean_year' in df
    cols = ['px_key', 'py_key', 'year', 'coverage', 'pixel_x', 'pixel_y'] + (['weighted_mean_year'] if has_y else [])
    out = df[[c for c in cols if c in df]].copy()
    if not has_y:
        out['weighted_mean_year'] = np.nan
    if 'coverage' not in out:
        out['coverage'] = np.nan
    for b in FT.BANDS:                              # first QA-valid of the (up to 3) observations per year
        col = np.full(len(df), np.nan)
        for s in (1, 2, 3):
            bc, qc = f'{b}_{s}', f'qa_valid_{s}'
            if bc in df and qc in df:
                v = df[qc].fillna(False).to_numpy(bool)
                col = np.where(np.isnan(col) & v, df[bc].to_numpy(float), col)
        out[b] = col
    out = out.dropna(subset=FT.BANDS)
    out = out[out['Blue'] <= FT.BLUE_MAX]
    meta = (out.groupby(['px_key', 'py_key'])
               .agg(weighted_mean_year=('weighted_mean_year', 'first'), coverage=('coverage', 'first'),
                    pixel_x=('pixel_x', 'first'), pixel_y=('pixel_y', 'first')).reset_index())
    meta['city'] = city
    y = meta['weighted_mean_year'].to_numpy(float)
    meta['age_class'] = np.where(np.isnan(y), 0, FT.age_class(np.nan_to_num(y), city)).astype(int)
    meta['block'] = (meta['px_key'] // FT.BLOCK).astype(str) + '_' + (meta['py_key'] // FT.BLOCK).astype(str)
    idx = pd.MultiIndex.from_frame(meta[['px_key', 'py_key']])
    cube = np.full((len(meta), len(FT.YEARS), len(FT.BANDS)), np.nan, dtype=np.float32)
    out = out.drop_duplicates(['px_key', 'py_key', 'year'])
    rows = idx.get_indexer(pd.MultiIndex.from_frame(out[['px_key', 'py_key']]))
    c = out['year'].to_numpy() - FT.YEARS[0]
    ok = (rows >= 0) & (c >= 0) & (c < len(FT.YEARS))
    cube[rows[ok], c[ok], :] = out.loc[ok, FT.BANDS].to_numpy(np.float32)
    obs = ~np.isnan(cube[:, :, 0])
    for b in range(len(FT.BANDS)):
        cube[:, :, b] = pd.DataFrame(cube[:, :, b]).interpolate(axis=1, limit_direction='both').to_numpy()
    return meta, cube, obs


# ------------------------------------------------------------------------------------------------ reference city
def reference(city, train=None, threads=6):
    """The training-city reference: meta, cube (per-year rank distributions), raw [A | Presto] features, mean / std.
    train=None: the provided file of the city (madrid_train / amsterdam_data, from the feature cache);
    otherwise a parquet path / DataFrame in the organiser layout."""
    key = ('ref', city, train if isinstance(train, str) or train is None else id(train))
    if key in _MEMO:
        return _MEMO[key]
    if train is None:
        meta, cube, _ = FT.load_city(city)
        R = np.hstack([FT.raw_group(city, g) for g in FT.GROUPS]).astype(np.float32)
    else:
        meta, cube, _ = load_raw(train, city)
        R = np.hstack([FT.featsA(cube).to_numpy(np.float32),
                       FT.presto_embeddings(meta, cube, city, threads=threads)]).astype(np.float32)
    R64 = R.astype(np.float64)
    ref = dict(city=city, meta=meta, cube=cube, R=R, mu=np.nanmean(R64, 0), sd=np.nanstd(R64, 0))
    del R64
    _MEMO[key] = ref
    return ref


def zref(R, ref):
    """Per-city z-score with the REFERENCE (training-file) mean / std (same formula as features.city_z)."""
    X = np.asarray(R, dtype=np.float64)
    return np.nan_to_num((X - ref['mu']) / (ref['sd'] + 1e-9), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def raw_new(meta, cube, ref, threads=6, rank_cube=None):
    """Raw [A | Presto] features of new pixels; group-A ranks against rank_cube (default: the reference city)."""
    A = FT.featsA(cube, ref_cube=ref['cube'] if rank_cube is None else rank_cube).to_numpy(np.float32)
    C = FT.presto_embeddings(meta, cube, ref['city'], threads=threads)
    return np.hstack([A, C]).astype(np.float32)


def _test_data(test, city, ref, threads):
    key = ('test', city, test if isinstance(test, str) else id(test), id(ref))
    if key not in _MEMO:
        meta, cube, _ = load_raw(test, city)
        _MEMO[key] = (meta, cube, raw_new(meta, cube, ref, threads))
    return _MEMO[key]


def _softmax(S):
    S = S - S.max(1, keepdims=True); E = np.exp(S); return E / E.sum(1, keepdims=True)


# ------------------------------------------------------------------------------------------------ cities
def _predict_madrid(Xq, model_path):
    model = joblib.load(model_path or f'{S2.MODELS}/madrid_lgbm.joblib'); model.set_params(n_jobs=S2.N_JOBS)
    P = model.predict_proba(Xq)
    return model.classes_[P.argmax(1)], P.max(1)


def _predict_amsterdam(mq, cq, Rq, ref, n, seed, selection, transductive, smooth, model_path, threads):
    mt = ref['meta']
    kq = set(zip(mq.px_key.values, mq.py_key.values))
    keep = np.array([k not in kq for k in zip(mt.px_key.values, mt.py_key.values)], bool)   # drop overlapping pixels
    nT = int(keep.sum())
    model = joblib.load(model_path or f'{S2.MODELS}/madrid_lgbm.joblib'); model.set_params(n_jobs=S2.N_JOBS)
    meta_all = pd.concat([mt.loc[keep, ['px_key', 'py_key']], mq[['px_key', 'py_key']]], ignore_index=True)
    ya = np.concatenate([mt.age_class.values[keep], np.zeros(len(mq), int)])
    X_all = np.vstack([zref(ref['R'][keep], ref), zref(Rq, ref)])
    LP = np.log(model.predict_proba(X_all) + 1e-6)                    # = stage2_amsterdam.state(), on transfer + test
    LP = (LP - LP.mean(0)) / (LP.std(0) + 1e-9)
    PC = PCA(S2.N_PCA, random_state=FT.SEED).fit_transform(X_all)
    PC = PC / (PC[:, :1].std() + 1e-9)
    Z = np.hstack([LP, PC]).astype(np.float32)
    S2._S.clear()
    S2._S.update(model=model, Z=Z, Xa=X_all, meta=meta_all, ya=ya, prior=S2._softmax(Z[:, :4].astype(np.float64)))
    pool = np.arange(nT)                                               # support comes from the labelled transfer file
    if selection == 'random':
        sup = S2.select_random(ya, pool, n, seed)
    else:
        sup = S2.select_representative(Z, pool, n, seed)
    ys = ya[sup]
    miss = [c for c in CL if c not in ys]
    q = np.setdiff1d(np.arange(len(ya)), sup)                          # every unlabelled pixel, transfer + test
    supx, ysx = sup, ys
    if miss:                                                           # as stage2_amsterdam.adapt
        extra = [q[np.argsort(-S2._S['prior'][q, c - 1])[:5]] for c in miss]
        supx = np.concatenate([sup] + extra); ysx = np.concatenate([ys] + [np.full(5, c) for c in miss])
        q = np.setdiff1d(q, supx)
    test_rows = np.arange(nT, len(ya))
    if not transductive:
        cm_ = FT.load_city('Madrid')[1]                                # inductive: group-A ranks against Madrid
        nA = Rq.shape[1] - 640
        XR_T = (S2._inductive_raw()[np.where(keep)[0]] if 'Amsterdam_default' in ref
                else np.hstack([FT.featsA(ref['cube'][keep], ref_cube=cm_).to_numpy(np.float32), ref['R'][keep][:, nA:]]))
        XR_Q = np.hstack([FT.featsA(cq, ref_cube=cm_).to_numpy(np.float32), Rq[:, nA:]])
        S2._S['XR'] = np.vstack([XR_T, XR_Q]).astype(np.float64)
        pred = S2.adapt_inductive(supx, ysx, test_rows)
        return pred, np.full(len(pred), np.nan), dict(n_transfer=nT, n_overlap=int((~keep).sum()), support=sup)
    cap = {}
    orig = S2.smooth_scores

    def _cap(*a, **k):
        cap['S'] = orig(*a, **k); return cap['S']
    S2.smooth_scores = _cap
    try:   # smooth=False == smoothing weight 0 (identical argmax), so the final scores can be captured for confidence
        pq = S2.adapt_transductive(supx, ysx, q, n, smooth=True, r=S2.R_SMOOTH, w=S2.W_SMOOTH if smooth else 0.0)
    finally:
        S2.smooth_scores = orig
    pos = np.searchsorted(q, test_rows)
    assert np.array_equal(q[pos], test_rows)
    conf = _softmax(cap['S'][test_rows]).max(1)
    return pq[pos], conf, dict(n_transfer=nT, n_overlap=int((~keep).sum()), support=sup)


# ------------------------------------------------------------------------------------------------ entry point
def predict_file(test_parquet, city, n=25, seed=42, selection='random', transductive=True, smooth=True, out_csv=None,
                 train=None, model_path=None, ref=None, n_jobs=6, verbose=True):
    """Predict every pixel of an organiser-format parquet. train: the city's labelled training / transfer file
    (default: madrid_train.parquet or amsterdam_data.parquet via the feature cache); ref: a prebuilt reference()."""
    t0 = time.time(); S2.N_JOBS = n_jobs
    ref = ref or reference(city, train, n_jobs)
    if train is None and city == 'Amsterdam':
        ref['Amsterdam_default'] = True
    mq, cq, Rq = _test_data(test_parquet, city, ref, n_jobs)
    if city == 'Madrid':
        pred, conf = _predict_madrid(zref(Rq, ref), model_path); info = {}
    elif city == 'Amsterdam':
        pred, conf, info = _predict_amsterdam(mq, cq, Rq, ref, n, seed, selection, transductive, smooth, model_path, n_jobs)
    else:
        raise ValueError(city)
    df = pd.DataFrame(dict(px_key=mq.px_key.values, py_key=mq.py_key.values, pred_class=pred.astype(int),
                           confidence=np.round(conf, 4)))
    if out_csv:
        df.to_csv(out_csv, index=False)
    res = dict(df=df, n_pixels=len(df), seconds=round(time.time() - t0, 1), **{k: v for k, v in info.items() if k != 'support'})
    y = mq.age_class.values; lab = y > 0
    if lab.any():
        res['f1'] = float(f1_score(y[lab], pred[lab], average='macro', labels=CL))
        res['cm'] = confusion_matrix(y[lab], pred[lab], labels=CL)
        res['n_labelled'] = int(lab.sum())
    if verbose:
        msg = f'{city}: {len(df)} test pixels'
        if city == 'Amsterdam':
            msg += f" | n={n} seed={seed} {selection} transductive={transductive} smooth={smooth and transductive}" \
                   f" | transfer pixels {info['n_transfer']} (overlap removed {info['n_overlap']})"
        print(msg + f" | {res['seconds']}s" + (f' -> {out_csv}' if out_csv else ''), flush=True)
        if 'f1' in res:
            cmn = res['cm'] / np.maximum(res['cm'].sum(1, keepdims=True), 1)
            print(f"macro F1 {res['f1']:.4f} on {res['n_labelled']} labelled pixels\nconfusion matrix (rows = true 1..4, "
                  f"cols = predicted 1..4), counts | row proportions:")
            for i in range(4):
                print('  ' + ' '.join(f'{v:6d}' for v in res['cm'][i]) + '  | ' + ' '.join(f'{v:.3f}' for v in cmn[i]))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', required=True, help='organiser-format parquet of the pixels to predict')
    ap.add_argument('--city', required=True, choices=['Madrid', 'Amsterdam'])
    ap.add_argument('--out', default='predictions.csv')
    ap.add_argument('--n', type=int, default=25)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--selection', default='random', choices=['random', 'representative'])
    ap.add_argument('--inductive', action='store_true')
    ap.add_argument('--no_smooth', dest='smooth', action='store_false')
    ap.add_argument('--train', '--transfer', dest='train', default=None,
                    help='labelled training (Madrid) / transfer (Amsterdam) file; default: the provided file via the cache')
    ap.add_argument('--model', default=None, help='Stage 1 model (default models/madrid_lgbm.joblib)')
    ap.add_argument('--n_jobs', type=int, default=6)
    a = ap.parse_args()
    predict_file(a.test, a.city, a.n, a.seed, a.selection, not a.inductive, a.smooth, a.out, a.train, a.model,
                 n_jobs=a.n_jobs)
