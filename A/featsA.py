
import numpy as np, pandas as pd
from scipy.stats import rankdata
YEARS = np.arange(1983, 2025)
BANDS = ['Blue','Green','Red','NIR','SWIR1','SWIR2']

def series(cube):
    r = np.clip(cube.astype(np.float32) * 2.75e-5 - 0.2, 1e-3, None)
    B, G, R, N, S1, S2 = [r[:, :, i] for i in range(6)]
    d = lambda a, b: (a - b) / (a + b)
    s = {b: r[:, :, i] for i, b in enumerate(BANDS)}
    s.update(NDVI=d(N, R), NDBI=d(S1, N), UI=d(S2, N), MNDWI=d(G, S1),
             BSI=d(S1 + R, N + B), BRIGHT=r.mean(2), S2S1=np.log(S2 / S1), RB=np.log(R / B))
    return s

def pct_rank(x):
    # within-year percentile of each pixel among the city's pixels
    out = np.empty_like(x)
    for t in range(x.shape[1]):
        out[:, t] = (rankdata(x[:, t]) - 0.5) / x.shape[0]
    return out

E = YEARS <= 1993; M = (YEARS >= 1994) & (YEARS <= 2004); L = YEARS >= 2014
tc = (YEARS - YEARS.mean()) / ((YEARS - YEARS.mean())**2).sum()

def stats(x, p, f, steps=True):
    f[p+'mean'] = x.mean(1); f[p+'std'] = x.std(1)
    e, m, l = x[:, E].mean(1), x[:, M].mean(1), x[:, L].mean(1)
    f[p+'early'] = e; f[p+'mid'] = m; f[p+'late'] = l
    f[p+'l_e'] = l - e; f[p+'m_e'] = m - e; f[p+'l_m'] = l - m
    f[p+'slope'] = x @ tc
    f[p+'slope_pre04'] = x[:, YEARS <= 2004] @ ((YEARS[YEARS<=2004]-YEARS[YEARS<=2004].mean())/((YEARS[YEARS<=2004]-YEARS[YEARS<=2004].mean())**2).sum())
    if steps:
        k = 4; c = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, 1)], 1)
        ts = np.arange(k, x.shape[1] - k + 1)
        st = np.stack([(c[:, t+k] - c[:, t]) / k - (c[:, t] - c[:, t-k]) / k for t in ts], 1)
        i_up, i_dn = st.argmax(1), st.argmin(1)
        f[p+'stepup'] = st.max(1); f[p+'stepup_yr'] = YEARS[ts[i_up]]
        f[p+'stepdn'] = st.min(1); f[p+'stepdn_yr'] = YEARS[ts[i_dn]]
        a = np.abs(st); ia = a.argmax(1)
        f[p+'stepabs_yr'] = YEARS[ts[ia]]; f[p+'stepabs_rel'] = a.max(1) / (x.std(1) + 1e-6)
    return f

def featsA(cube, rank=True, absf=True):
    s = series(cube); f = {}
    for k, x in s.items():
        if absf: stats(x, k + '_', f)
        if rank: stats(pct_rank(x), 'rk' + k + '_', f, steps=True)
    return pd.DataFrame(f).astype(np.float32)

def city_z(X):
    X = np.asarray(X, dtype=np.float64)
    return ((X - X.mean(0)) / (X.std(0) + 1e-9)).astype(np.float32)
