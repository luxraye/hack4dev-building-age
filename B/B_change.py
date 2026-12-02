
import numpy as np, pandas as pd
import sys; sys.path.insert(0,'/home/participant-f1/.h4d')
from common import indices, YEARS, BANDS

def seg_scan(x, w, minseg=3):
    # x,w: (N,T). For each split k (post segment starts at k), weighted SSE of 2-segment step fit.
    N,T = x.shape
    W = np.cumsum(w,1); S = np.cumsum(w*x,1); Q = np.cumsum(w*x*x,1)
    Wt, St, Qt = W[:,-1:], S[:,-1:], Q[:,-1:]
    sse_tot = Qt - St**2/Wt
    ks = np.arange(minseg, T-minseg+1)
    W1, S1, Q1 = W[:,ks-1], S[:,ks-1], Q[:,ks-1]
    W2, S2, Q2 = Wt-W1, St-S1, Qt-Q1
    m1, m2 = S1/W1, S2/W2
    sse = (Q1 - S1*m1) + (Q2 - S2*m2)
    red = (sse_tot - sse)           # SSE reduction
    return ks, red, m1, m2, sse_tot[:,0]

def series_dict(cube):
    d = {b: np.log1p(np.clip(cube[:,:,i],0,None)) for i,b in enumerate(BANDS)}
    d.update({k: v for k,v in indices(cube).items()})
    return d

def change_features(cube, obs, w_interp=0.3, minseg=3):
    N,T,_ = cube.shape
    w = np.where(obs, 1.0, w_interp).astype(np.float64)
    F = {}
    joint = 0
    for name, s in series_dict(cube).items():
        s = s.astype(np.float64)
        ks, red, m1, m2, tot = seg_scan(s, w, minseg)
        j = red.argmax(1); r = np.arange(N)
        sd = np.sqrt(tot/ w.sum(1)) + 1e-9
        F[name+'_byear'] = YEARS[ks[j]]
        F[name+'_bconf'] = red[r,j]/(tot+1e-12)
        dlt = m2[r,j]-m1[r,j]
        F[name+'_bdelta'] = dlt
        F[name+'_bdelta_n'] = dlt/sd
        F[name+'_pre'] = m1[r,j]; F[name+'_post'] = m2[r,j]
        joint = joint + red/(tot[:,None]+1e-12)
        # year-on-year jumps on 3-yr smoothed series
        sm = np.apply_along_axis(lambda v: np.convolve(v, np.ones(3)/3, mode='same'), 1, s) if False else None
        k3 = np.ones(3)/3
        p = np.pad(s, ((0,0),(1,1)), mode='edge')
        sm = (p[:,:-2]+p[:,1:-1]+p[:,2:])/3
        dy = np.diff(sm,1)
        ja = np.abs(dy).argmax(1)
        F[name+'_jump'] = dy[r,ja]/sd; F[name+'_jyear'] = YEARS[ja+1]
        # rolling variance (window 5)
        c = np.lib.stride_tricks.sliding_window_view(s,5,axis=1).var(-1)
        jv = c.argmax(1)
        F[name+'_rvmax'] = c[r,jv]/(sd**2); F[name+'_rvyear'] = YEARS[jv+2]
    nser = len(series_dict(cube[:1]))
    jj = joint.argmax(1); r = np.arange(N)
    F['J_byear'] = YEARS[ks[jj]]; F['J_bconf'] = joint[r,jj]/nser
    # second-best joint break far (>=6y) from first
    m = np.abs(ks[None,:]-ks[jj][:,None])>=6
    j2 = np.where(m, joint, -1).argmax(1)
    F['J_byear2'] = YEARS[ks[j2]]; F['J_bconf2'] = joint[r,j2]/nser
    # profile of joint confidence curve by era (mean SSE-reduction in windows) - city-independent shape
    for a,b in [(1984,1994),(1994,2004),(2004,2014),(2014,2022)]:
        sel = (YEARS[ks]>=a)&(YEARS[ks]<b)
        F['J_curve_%d'%a] = joint[:,sel].max(1)/nser
    F['obs_frac'] = obs.mean(1)
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k,v in F.items()})
