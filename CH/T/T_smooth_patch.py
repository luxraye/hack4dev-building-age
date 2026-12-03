"""CH/T keeper: spatial neighbour smoothing of the final Amsterdam class scores (post-processing, no labels used).

Plug-in for submission/stage2_amsterdam.py (adapt_transductive) and P/adapt_v2.py (adapt_predict_v2):
the incumbent's final score matrix S = wl*log p_LR + wg*log p_LGBM is computed for EVERY non-support Amsterdam pixel
(query + any pixels outside the pool; their features only), then

    S' = (1 - w) * logsoftmax(S) + w * mean_{neighbours within Chebyshev radius r, self & support excluded} logsoftmax(S)

and the prediction is argmax S'. Pixels without neighbours keep S. Support pixels keep their own labels.
R and W are set from the dev sweep (see T_run.py / S_dev.json / S2_dev.json).
"""
import numpy as np
from scipy.ndimage import convolve

R_SMOOTH, W_SMOOTH = 2, 0.5          # 5x5 window, 50% neighbour weight (dev: plateau r=2..4 at w=0.5, all +0.020..+0.022)


def log_softmax(S):
    S = S - S.max(1, keepdims=True)
    return S - np.log(np.exp(S).sum(1, keepdims=True))


def smooth_scores(S_all, px_key, py_key, valid, r=R_SMOOTH, w=W_SMOOTH):
    """S_all: (N, K) scores for all N Amsterdam pixels (rows of invalid pixels are ignored as neighbours).
    px_key, py_key: integer grid coordinates of the N pixels (meta.px_key, meta.py_key).
    valid: (N,) bool, True for pixels whose PREDICTIONS may serve as neighbours (all non-support pixels)."""
    px = np.asarray(px_key) - np.min(px_key); py = np.asarray(py_key) - np.min(py_key)
    H, W = px.max() + 1, py.max() + 1
    L = log_softmax(np.asarray(S_all, dtype=np.float64))
    k = np.ones((2 * r + 1, 2 * r + 1)); k[r, r] = 0
    cnt = np.zeros((H, W)); cnt[px[valid], py[valid]] = 1
    C = convolve(cnt, k, mode='constant')[px, py]
    out = L.copy()
    for c in range(L.shape[1]):
        g = np.zeros((H, W)); g[px[valid], py[valid]] = L[valid, c]
        nb = convolve(g, k, mode='constant')[px, py]
        out[:, c] = np.where(C > 0, (1 - w) * L[:, c] + w * nb / np.maximum(C, 1), L[:, c])
    return out


# ---- how it plugs into stage2_amsterdam.adapt_transductive (replace its last two lines) ----------------------------
#   other = np.setdiff1d(np.arange(len(Z)), np.concatenate([sup_idx, q_idx]))     # rest of Amsterdam (features only)
#   allq = np.concatenate([q_idx, other])
#   Aall = np.hstack([Z[allq], Xa[allq]]) if cfg['full'] else Z[allq]
#   p_all = m.predict_proba(Z[allq, :N_LR])                                         # m = the support LR
#   S_all = np.zeros((len(Z), 4))
#   S_all[allq] = cfg['blend'] * np.log(p_all + 1e-6) + (1 - cfg['blend']) * np.log(g.predict_proba(Aall) + 1e-6)
#   valid = np.ones(len(Z), bool); valid[sup_idx] = False
#   meta = s['meta']
#   S_sm = smooth_scores(S_all, meta.px_key.values, meta.py_key.values, valid)
#   return cl[S_sm[q_idx].argmax(1)]
# (pseudo-label selection stays on q_idx exactly as before; only prediction is extended to `other`.)
