"""Per-city feature matrices for the building-age transfer model.

    meta, cube, obs = load_city('Madrid')        # one row per 30 m pixel; cube (N, 42 years, 6 bands) gap-filled
    meta, X = features('Amsterdam')              # per-city z-scored [A (448) | Presto (640)] = 1088 columns

Feature groups
  A  ('city-invariant' summary features, Track A): 14 annual series (6 bands, NDVI, NDBI, UI, MNDWI, BSI, brightness,
     log SWIR2/SWIR1, log Red/Blue) on Landsat reflectance, each summarised over 1983-2024 (mean, std, early/mid/late
     means and their differences, trend, largest 4-year step up/down and its year) both on the raw value and on the
     pixel's within-year percentile rank among ALL pixels of its own city.
  C  Presto embeddings (Track C): the NASA Harvest Presto encoder (pretrained on Sentinel-2/1 monthly series) applied
     to our Landsat series: 4 ten-year windows (month fixed to 6) + one 12-step sequence (months 0..11), 128 dims each.
Both groups are z-scored within each city (mean/std over that city's pixels; uses no labels).

Presto setup (once):
    git clone https://github.com/nasaharvest/presto            # into PRESTO_DIR (default: <this folder>/presto)
    weights: PRESTO_DIR/data/default_model.pt  (shipped in the repo, 3.3 MB)
    pip install pyproj torch einops

Environment variables (all optional):
    H4D_DATA    folder with madrid_train.parquet / amsterdam_data.parquet (organiser files)
    H4D_CACHE   cache folder for cubes and feature matrices (default <this folder>/cache)
    PRESTO_DIR  clone of github.com/nasaharvest/presto
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('H4D_DATA', '/home/participant-f1/Building_Age_Classification/data')
CACHE = os.environ.get('H4D_CACHE', os.path.join(HERE, 'cache'))
PRESTO_DIR = os.environ.get('PRESTO_DIR', os.path.join(HERE, 'presto'))
os.makedirs(CACHE, exist_ok=True)

SEED = 42
BANDS = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
YEARS = np.arange(1983, 2025)
CLASS_EVENTS = {'Amsterdam': 1945, 'Madrid': 1960}
EPSG = {'Madrid': 32630, 'Amsterdam': 32631}      # UTM zones of the organiser pixel_x / pixel_y
BLUE_MAX = 15000
BLOCK = 33                                          # 33 px * 30 m ~ 1 km spatial blocks (for CV / dev-test split)
GROUPS = ('A', 'C')


# =============================================================================================== data cube
def age_class(year, city):
    return np.digitize(year, [CLASS_EVENTS[city], 1984, 2004], right=True) + 1


def _build(city):
    df = pd.read_parquet(f"{DATA}/{'madrid_train' if city == 'Madrid' else 'amsterdam_data'}.parquet")
    out = df[['px_key', 'py_key', 'year', 'weighted_mean_year', 'coverage', 'pixel_x', 'pixel_y']].copy()
    for b in BANDS:                                 # first QA-valid of the (up to 3) observations per year
        col = np.full(len(df), np.nan)
        for s in (1, 2, 3):
            bc, qc = f'{b}_{s}', f'qa_valid_{s}'
            if bc in df and qc in df:
                v = df[qc].fillna(False).to_numpy(bool)
                col = np.where(np.isnan(col) & v, df[bc].to_numpy(float), col)
        out[b] = col
    out = out.dropna(subset=BANDS)
    out = out[out['Blue'] <= BLUE_MAX]              # cloud / saturation screen
    meta = (out.groupby(['px_key', 'py_key'])
               .agg(weighted_mean_year=('weighted_mean_year', 'first'), coverage=('coverage', 'first'),
                    pixel_x=('pixel_x', 'first'), pixel_y=('pixel_y', 'first')).reset_index())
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
    for b in range(len(BANDS)):                     # linear gap filling along time
        cube[:, :, b] = pd.DataFrame(cube[:, :, b]).interpolate(axis=1, limit_direction='both').to_numpy()
    return meta, cube, obs


def load_city(city):
    """meta (one row per pixel), cube (N, 42, 6) gap-filled float32 (OLI DN scale), obs (N, 42) observed mask. Cached."""
    f = f'{CACHE}/{city}.npz'
    if not os.path.exists(f):
        meta, cube, obs = _build(city)
        meta.to_parquet(f'{CACHE}/{city}_meta.parquet')
        np.savez_compressed(f, cube=cube, obs=obs)
    z = np.load(f)
    return pd.read_parquet(f'{CACHE}/{city}_meta.parquet'), z['cube'], z['obs']


# =============================================================================================== group A
def series(cube):
    r = np.clip(cube.astype(np.float32) * 2.75e-5 - 0.2, 1e-3, None)    # Landsat C2 L2 DN -> surface reflectance
    B, G, R, N, S1, S2 = [r[:, :, i] for i in range(6)]
    d = lambda a, b: (a - b) / (a + b)
    s = {b: r[:, :, i] for i, b in enumerate(BANDS)}
    s.update(NDVI=d(N, R), NDBI=d(S1, N), UI=d(S2, N), MNDWI=d(G, S1),
             BSI=d(S1 + R, N + B), BRIGHT=r.mean(2), S2S1=np.log(S2 / S1), RB=np.log(R / B))
    return s


def pct_rank(x, ref=None):
    """Within-year percentile of each pixel among the city's pixels (ref=None) or against a reference city's
    per-year distribution ref (inductive variant)."""
    out = np.empty_like(x)
    for t in range(x.shape[1]):
        if ref is None:
            out[:, t] = (rankdata(x[:, t]) - 0.5) / x.shape[0]
        else:
            rs = np.sort(ref[:, t])
            out[:, t] = (np.searchsorted(rs, x[:, t], 'left') + np.searchsorted(rs, x[:, t], 'right')) / 2 / len(rs)
    return out


E_ = YEARS <= 1993; M_ = (YEARS >= 1994) & (YEARS <= 2004); L_ = YEARS >= 2014
TC = (YEARS - YEARS.mean()) / ((YEARS - YEARS.mean()) ** 2).sum()
Y04 = YEARS[YEARS <= 2004]; TC04 = (Y04 - Y04.mean()) / ((Y04 - Y04.mean()) ** 2).sum()


def stats(x, p, f, steps=True):
    f[p + 'mean'] = x.mean(1); f[p + 'std'] = x.std(1)
    e, m, l = x[:, E_].mean(1), x[:, M_].mean(1), x[:, L_].mean(1)
    f[p + 'early'] = e; f[p + 'mid'] = m; f[p + 'late'] = l
    f[p + 'l_e'] = l - e; f[p + 'm_e'] = m - e; f[p + 'l_m'] = l - m
    f[p + 'slope'] = x @ TC
    f[p + 'slope_pre04'] = x[:, YEARS <= 2004] @ TC04
    if steps:
        k = 4; c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, 1)], 1)
        ts = np.arange(k, x.shape[1] - k + 1)
        st = np.stack([(c[:, t + k] - c[:, t]) / k - (c[:, t] - c[:, t - k]) / k for t in ts], 1)
        i_up, i_dn = st.argmax(1), st.argmin(1)
        f[p + 'stepup'] = st.max(1); f[p + 'stepup_yr'] = YEARS[ts[i_up]]
        f[p + 'stepdn'] = st.min(1); f[p + 'stepdn_yr'] = YEARS[ts[i_dn]]
        a = np.abs(st); ia = a.argmax(1)
        f[p + 'stepabs_yr'] = YEARS[ts[ia]]; f[p + 'stepabs_rel'] = a.max(1) / (x.std(1) + 1e-6)
    return f


def featsA(cube, ref_cube=None):
    """448 features. ref_cube=None: percentile ranks within the pixel's own city (default, as trained).
    ref_cube=<Madrid cube>: ranks against Madrid's per-year distribution (fully inductive fallback)."""
    s = series(cube); sr = series(ref_cube) if ref_cube is not None else None; f = {}
    for k, x in s.items():
        stats(x, k + '_', f)
        stats(pct_rank(x, None if sr is None else sr[k]), 'rk' + k + '_', f, steps=True)
    return pd.DataFrame(f).astype(np.float32)


# =============================================================================================== group C (Presto)
# Landsat -> Presto band mapping (done automatically below; nothing to configure).
# Presto's 17 input channels (BANDS_GROUPS_IDX in presto/single_file_presto.py):
#   0-1 S1 VV,VH | 2-4 S2 B2,B3,B4 (RGB) | 5-7 S2 B5,B6,B7 (red edge) | 8 S2 B8 (NIR) | 9 S2 B8A | 10-11 S2 B11,B12 (SWIR)
#   12-13 ERA5 temp,precip | 14-15 SRTM elev,slope | 16 NDVI
#   Landsat band (our order)   ->  Sentinel-2 band  ->  Presto channel
#   Blue                       ->  B2               ->  2
#   Green                      ->  B3               ->  3
#   Red                        ->  B4               ->  4
#   NIR                        ->  B8               ->  8
#   SWIR1                      ->  B11              ->  10
#   SWIR2                      ->  B12              ->  11
#   NDVI computed from NIR, Red ->  16
# All other channels (S1, red edge, B8A, ERA5, SRTM) are zero and masked, which Presto supports by design
# (it was pretrained with random channel masking). Checked against BANDS_GROUPS_IDX of the public Presto repo;
# verify_presto.py confirms the embeddings reproduce the team's cached ones.
OUR_TO_PRESTO = [2, 3, 4, 8, 10, 11]
WINDOWS = [(1984, 1993), (1994, 2003), (2004, 2013), (2014, 2023)]


def load_presto():
    import torch
    sys.path.insert(0, PRESTO_DIR)
    import single_file_presto as sfp
    m = sfp.Presto.construct()
    m.load_state_dict(torch.load(os.path.join(PRESTO_DIR, 'data', 'default_model.pt'), map_location='cpu'))
    m.eval()
    return m.encoder


def to_presto_x(cube):
    """Landsat DN -> reflectance (= Presto's S2 DN/1e4 scale); our 6 bands -> S2 B2,B3,B4,B8,B11,B12 + NDVI.
    All other Presto channels (S1, red-edge, B8A, ERA5, SRTM) are masked."""
    refl = np.clip(cube * 2.75e-5 - 0.2, 0, 1)
    N, T, _ = refl.shape
    x = np.zeros((N, T, 17), np.float32); x[:, :, OUR_TO_PRESTO] = refl
    nir, red = refl[:, :, 3], refl[:, :, 2]
    x[:, :, 16] = (nir - red) / (nir + red + 1e-6)
    mask = np.ones((N, T, 17), np.float32); mask[:, :, OUR_TO_PRESTO + [16]] = 0
    return x, mask


def latlon(meta, epsg):
    from pyproj import Transformer
    t = Transformer.from_crs(epsg, 4326, always_xy=True)
    lon, lat = t.transform(meta.pixel_x.values, meta.pixel_y.values)
    return np.stack([lat, lon], 1).astype(np.float32)


def _embed(enc, x, mask, ll, month=6, bs=4096):
    import torch
    N, T, _ = x.shape; out = []
    with torch.no_grad():
        for i in range(0, N, bs):
            xb = torch.from_numpy(x[i:i + bs]); mb = torch.from_numpy(mask[i:i + bs]); n = len(xb)
            dw = torch.full((n, T), 9, dtype=torch.long)                       # dynamic world: 9 = unknown
            mo = (torch.full((n, T), month, dtype=torch.long) if isinstance(month, int)
                  else torch.from_numpy(np.tile(month, (n, 1))).long())
            out.append(enc(xb, dynamic_world=dw, latlons=torch.from_numpy(ll[i:i + bs]), mask=mb, month=mo).numpy())
    return np.concatenate(out)


def presto_embeddings(meta, cube, city, enc=None, threads=12):
    """(N, 640) float32: 4 decade windows (month=6) x 128 + 12-step sequence (months 0..11) x 128."""
    import torch
    torch.set_num_threads(threads)
    enc = enc or load_presto()
    x, mask = to_presto_x(cube); ll = latlon(meta, EPSG[city]); parts = []
    for a, b in WINDOWS:
        idx = np.where((YEARS >= a) & (YEARS <= b))[0]
        parts.append(_embed(enc, x[:, idx], mask[:, idx], ll))
    idx = np.round(np.linspace(1, 41, 12)).astype(int)                         # ~every 3.6 years 1984..2024
    parts.append(_embed(enc, x[:, idx], mask[:, idx], ll, month=np.arange(12)))
    return np.hstack(parts).astype(np.float32)


# =============================================================================================== assembly
def city_z(X):
    X = np.asarray(X, dtype=np.float64)
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    return np.nan_to_num((X - mu) / (sd + 1e-9), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def raw_group(city, g, verbose=True):
    """Unscaled feature group g ('A' or 'C') for every pixel of the city (cached as <city>_feat<g>.npy)."""
    f = f'{CACHE}/{city}_feat{g}.npy'
    if not os.path.exists(f):
        t = time.time(); meta, cube, _ = load_city(city)
        X = featsA(cube).to_numpy(np.float32) if g == 'A' else presto_embeddings(meta, cube, city)
        np.save(f, X)
        if verbose:
            print(f'  built {city} group {g}: {X.shape} in {int(time.time() - t)}s', flush=True)
    return np.load(f)


def features(city, groups=GROUPS):
    """meta, X: per-city z-scored concatenation of the feature groups (unsupervised; uses only this city's pixels)."""
    meta, _, _ = load_city(city)
    return meta, np.hstack([city_z(raw_group(city, g)) for g in groups])


def ams_halves(meta):
    """Track R's honest split of Amsterdam into two halves by ~1 km block ('dev' for tuning, 'test' report-only)."""
    import hashlib
    h = np.array([int(hashlib.md5(b.encode()).hexdigest(), 16) % 2 for b in meta.block.values])
    return {'dev': np.where(h == 0)[0], 'test': np.where(h == 1)[0], 'all': np.arange(len(meta))}


if __name__ == '__main__':
    for c in ('Madrid', 'Amsterdam'):
        m, X = features(c)
        print(c, X.shape, 'class counts', np.bincount(m.age_class.values)[1:].tolist())
