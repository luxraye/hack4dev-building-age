"""FROZEN final configuration (submission core).  Chosen on the Amsterdam 'dev' half only (Track R, kill rule:
keep a change only if dev n-averaged macro F1 improves >= 0.005 with the same sign in >= 8/10 paired trials).

API
    model, Z = fit_madrid()                       # Madrid LightGBM + Amsterdam transfer representation Z
    pred, prob = adapt(n, support_idx, support_labels, query_idx=None, Z=Z)
        support_idx    : row indices into the Amsterdam pixel table (common.load_city('Amsterdam') order)
        support_labels : their age classes (1..4)
        query_idx      : pixels to label (default: every Amsterdam pixel not in the support)
        returns predicted class (1..4) and class probabilities (4 columns, classes 1..4) for query_idx

Transductive by design: Z uses the UNLABELLED features of all Amsterdam pixels (per-city z-score, PCA) and the
self-training step pseudo-labels the query pixels.  No Amsterdam labels other than the support are ever used.
"""
import os, sys
sys.path.insert(0, '/home/participant-f1/.h4d'); sys.path.insert(0, '/home/participant-f1/.h4d/final')
import numpy as np, joblib
import pipeline as PL
from R_lib import lr_fit, selftrain_lgbm_logp, softmax, CL, NJ

# ---------------------------------------------------------------- frozen decisions (filled from R_dev_decisions.json)
GROUPS = ('A', 'C')          # feature groups: AC passed the kill rule vs A (+0.0057, 8/10); adding B on top (ABC) gave only +0.0022 -> killed
C, N_LR, BLEND = 0.2, 44, 0.5
SELFTRAIN = {5: True, 25: True, 50: True, 100: True, 200: True}   # n-rule: self-training kept at every n (removing it lost 0.010-0.020 at each n, 0/10 wins)
# killed on dev: support-CV per-class log-prob biases, EM prior correction (full / half), ordinal cumulative LRs (alone / blended)


def selftrain_for(n):
    ks = sorted(SELFTRAIN)
    return SELFTRAIN[min(ks, key=lambda k: abs(np.log(k) - np.log(max(n, 1))))]


def describe():
    return dict(groups=GROUPS, C=C, n_lr=N_LR, blend=BLEND, selftrain=SELFTRAIN,
                post='none', note='LR on [4 Madrid log-probs, 40 PCs]; optional LGBM self-training (40%/class pseudo-labels, support x5) blended 50/50 in log space')


def fit_madrid(groups=None, cache_dir=None):
    groups = groups or GROUPS
    tg = ''.join(groups)
    if cache_dir and os.path.exists(f'{cache_dir}/mad_{tg}.pkl') and os.path.exists(f'{cache_dir}/Z_{tg}.npy'):
        return joblib.load(f'{cache_dir}/mad_{tg}.pkl'), np.load(f'{cache_dir}/Z_{tg}.npy')
    mm, Xm = PL.features('Madrid', groups); _, Xa = PL.features('Amsterdam', groups)
    model = PL.madrid_model(Xm, mm.age_class.values)
    Z = PL.transfer_inputs(model, Xa)
    return model, Z


def adapt(n, support_idx, support_labels, query_idx=None, Z=None):
    support_idx = np.asarray(support_idx); ys = np.asarray(support_labels)
    if query_idx is None:
        m = np.ones(len(Z), bool); m[support_idx] = False; query_idx = np.where(m)[0]
    Xs, Xq = Z[support_idx], Z[query_idx]
    p = lr_fit(Xs[:, :N_LR], ys, C).predict_proba(Xq[:, :N_LR])
    S = np.log(p + 1e-6)
    if selftrain_for(n):
        S = BLEND * S + (1 - BLEND) * selftrain_lgbm_logp(Xs, ys, Xq, p)
    prob = softmax(S)
    return CL[S.argmax(1)], prob
