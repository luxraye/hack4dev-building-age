"""Track R dev runs (tasks 1-4): for each feature-group config, all adapt variants on the 'dev' half, identical paired draws.
usage: python R_dev.py --groups A AB AC ABC --trials 10 [--verify]"""
import argparse, json, time, numpy as np
from R_lib import *

ap = argparse.ArgumentParser()
ap.add_argument('--groups', nargs='+', default=['A', 'AB', 'AC', 'ABC'])
ap.add_argument('--trials', type=int, default=10)
ap.add_argument('--verify', action='store_true')
ap.add_argument('--pool', default='dev')
a = ap.parse_args()
assert a.pool == 'dev'

am, ya, halves = ams_meta()
pool = halves['dev']; yp = ya[pool]
for gs in a.groups:
    groups = tuple(gs)
    t0 = time.time()
    Z, model = build(groups)
    F, B = {}, {}
    for n, t, sup, q in draws(yp, a.trials):
        V, b = all_variants(Z, pool[sup], yp[sup], pool[q])
        for k, S in V.items():
            F.setdefault(k, np.zeros((len(SHOTS), a.trials)))[SHOTS.index(n), t] = mf1(yp[q], CL[S.argmax(1)])
        B.setdefault(n, []).append(b.tolist())
        if t == 0:
            print(f'{gs} n={n} def={F["def"][SHOTS.index(n), 0]:.4f} lr={F["lr"][SHOTS.index(n), 0]:.4f} secs {int(time.time() - t0)}', flush=True)
    sfx = '' if a.trials == 10 else f'_t{a.trials}'
    np.savez(f'{RD}/R_dev_{gs}{sfx}.npz', **F)
    rec = dict(name=f'R_dev_{gs}', groups=groups, pool='dev', trials=a.trials,
               notes='dev half; transductive (unlabelled Ams features for z-score/PCA/pseudo-labels); variants of the adapt step',
               variants={k: {str(n): dict(mean=float(v[i].mean()), std=float(v[i].std()), f1s=v[i].tolist()) for i, n in enumerate(SHOTS)}
                         | {'avg': float(v.mean())} for k, v in F.items()},
               bias_mean={str(n): np.mean(B[n], 0).round(3).tolist() for n in B})
    json.dump(to_jsonable(rec), open(f'{RD}/R_dev_{gs}{sfx}.json', 'w'), indent=1)
    print(gs, ' '.join(f'{k}:{v.mean():.4f}' for k, v in F.items()), f'secs {int(time.time() - t0)}', flush=True)
    if a.verify:
        r = PL.eval_ams(Z, ya, pool, trials=a.trials)
        print('verify pipeline.eval_ams def per n:', [round(r[n]['mean'], 4) for n in SHOTS],
              ' mine:', [round(F['def'][i].mean(), 4) for i in range(len(SHOTS))], flush=True)
        # draws identical to common.fewshot_eval?
        rec_sup = []
        from common import fewshot_eval
        fewshot_eval(lambda Xs, ys, Xq: (rec_sup.append(Xs[:, 0].astype(int)), np.ones(len(Xq), int))[1],
                     np.arange(len(yp))[:, None].astype(float), yp, trials=a.trials)
        mine = [s for _, _, s, _ in draws(yp, a.trials)]
        print('draws identical to fewshot_eval:', all(np.array_equal(x, y) for x, y in zip(rec_sup, mine)), flush=True)
print('DONE', flush=True)
