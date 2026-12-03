"""FINAL2: the submitted code (submission/stage2_amsterdam.py, neighbour smoothing integrated) on the Amsterdam halves.
    python final2_run.py dev    # verification: integrated code, smooth on/off, common.fewshot_eval draws on the dev pool;
                                # must reproduce CH/T (inc .6994, sm2_w0.5 .7203) within ~0.002
    python final2_run.py test   # ONE confirmation on the test pool: FINAL2_random_test (same draws as FINAL_random_test
                                # and R_test_baseline -> paired) and FINAL2_repr_test (S2.adapt representative, seeds 0..9,
                                # identical selection to FINAL_repr_test)
Results via common.summary (.h4d/results/FINAL2_*.json) + paired stats in .h4d/results/FINAL2_<stage>_paired.json"""
import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '8'); os.environ['H4D_NJOBS'] = '8'
B = '/home/participant-f1/.h4d'
for p in (B, B + '/final', B + '/P', B + '/R', B + '/submission'):
    sys.path.insert(0, p)
import numpy as np
import R_lib as RL
import features as FT
import stage2_amsterdam as S2
from common import summary, SHOTS

stage = sys.argv[1]
t0 = time.time()
log = lambda *a: print(f'[{int(time.time() - t0)}s]', *a, flush=True)
MADRID = dict(mean=0.6423, std=0.0139, note='R_madrid_cv: spatial-block CV 5x2, groups AC (unchanged by Stage 2)')
s = S2.state(); ya = s['ya']; halves = FT.ams_halves(s['meta'])
am, ya_rl, halves_rl = RL.ams_meta()
Zrl, _ = RL.build(('A', 'C'))
log('Z', s['Z'].shape, 'max|Z_S2 - Z_RL|', float(np.abs(s['Z'] - Zrl).max()), 'labels equal', bool((ya == ya_rl).all()),
    'halves equal', all(np.array_equal(halves[k], halves_rl[k]) for k in ('dev', 'test')))
CFG = ('submission/stage2_amsterdam.py: LR(C=.2) on [4 Madrid logP, 40 PCs] + self-training LGBM (support x5, 50/50 log '
       'blend), peak rule n>=50 (+full feats, frac .2), neighbour smoothing r=2 (5x5), w=0.5 on log-softmax scores of all '
       'non-support Amsterdam pixels (predictions only)')


def run_random(pool, smooth_variants):
    yp = ya[pool]; F = {k: np.zeros((len(SHOTS), 10)) for k in smooth_variants}
    for n, t, sup, q in RL.draws(yp, 10, SHOTS):
        for k, sm in smooth_variants.items():
            pred = S2.adapt_transductive(pool[sup], yp[sup], pool[q], n, smooth=sm)
            F[k][SHOTS.index(n), t] = RL.mf1(yp[q], pred)
        if t == 9:
            log(f'n={n} ' + ' '.join(f'{k}:{F[k][SHOTS.index(n)].mean():.4f}' for k in F))
    return F


def ams_dict(Fk):
    return {n: dict(mean=float(Fk[i].mean()), std=float(Fk[i].std()), f1s=Fk[i].tolist()) for i, n in enumerate(SHOTS)}


def paired_all(a, b):
    c = {str(n): RL.paired(a[i], b[i]) for i, n in enumerate(SHOTS)}
    c['avg'] = RL.paired(a.mean(0), b.mean(0)); return c


if stage == 'dev':
    F = run_random(halves['dev'], {'smooth': True, 'nosmooth': False})
    ref = dict(inc={'5': .6227, '25': .6801, '50': .7117, '100': .7323, '200': .7502, 'avg': .6994},
               sm2_w05={'5': .6467, '25': .7065, '50': .7301, '100': .7503, '200': .7679, 'avg': .7203})
    out = dict(name='FINAL2_dev_verify', pool='dev', trials=10, shots=SHOTS, f1s={k: v for k, v in F.items()},
               mean={k: {**{str(n): float(v[i].mean()) for i, n in enumerate(SHOTS)}, 'avg': float(v.mean())} for k, v in F.items()},
               challenger_ref=ref, paired_smooth_minus_nosmooth=paired_all(F['smooth'], F['nosmooth']))
    for k, rk in (('smooth', 'sm2_w05'), ('nosmooth', 'inc')):
        d = {kk: out['mean'][k][kk] - ref[rk][kk] for kk in ref[rk]}
        out[f'diff_vs_challenger_{k}'] = d
        log(k, ' '.join(f'{out["mean"][k][kk]:.4f}' for kk in ref[rk]), '| vs CH/T', ' '.join(f'{v:+.4f}' for v in d.values()))
    c = out['paired_smooth_minus_nosmooth']['avg']; log(f"smooth-nosmooth avg {c['diff']:+.4f} {c['ci']} wins {c['wins']}")
    summary('FINAL2_dev_verify', MADRID, ams_dict(F['smooth']), notes=CFG + ' | pool=dev, 10 trials, fewshot_eval draws (verification of the integration)')
elif stage == 'test':
    pool = halves['test']
    F = run_random(pool, {'smooth': True})['smooth']
    summary('FINAL2_random_test', MADRID, ams_dict(F), notes=CFG + ' | pool=test, 10 trials, random n per class (organiser protocol; same draws as FINAL_random_test and R_test_baseline) | transductive')
    old = json.load(open(B + '/results/FINAL_random_test.json'))['amsterdam']
    Fo = np.array([old[str(n)]['f1s'] for n in SHOTS])
    pr = dict(vs_FINAL_random_test=paired_all(F, Fo))
    try:
        bl = json.load(open(B + '/results/R_test_baseline.json'))
        blA = bl.get('amsterdam', bl)
        Fb = np.array([blA[str(n)]['f1s'] for n in SHOTS]); pr['vs_R_test_baseline'] = paired_all(F, Fb)
    except Exception as e:
        log('baseline pairing skipped:', repr(e)[:200])
    for k, c in pr.items():
        log(k, ' '.join(f"{n}:{c[n]['diff']:+.4f}({c[n]['wins']})" for n in c))
    R = {}
    for n in SHOTS:
        rr = [S2.adapt(n, seed=sd, selection='representative', pool='test') for sd in range(10)]
        f1s = [r['f1'] for r in rr]
        R[n] = dict(mean=float(np.mean(f1s)), std=float(np.std(f1s)), f1s=f1s,
                    class_counts_mean=np.mean([r['class_counts'] for r in rr], 0).round(1).tolist(),
                    missing_classes_mean=float(np.mean([r['missing_classes'] for r in rr])))
        log(f'repr n={n} {R[n]["mean"]:.4f}+-{R[n]["std"]:.4f} counts {R[n]["class_counts_mean"]}')
    summary('FINAL2_repr_test', MADRID, R, notes=CFG + ' | pool=test, 10 seeds (0..9), representative selection: budget 4n, k-means(k=4n) on Z nearest-to-centroid, missing-class fallback 5 prior pseudo-support (identical selection to FINAL_repr_test) | transductive')
    oldr = json.load(open(B + '/results/FINAL_repr_test.json'))['amsterdam']
    pr['repr_vs_FINAL_repr_test'] = paired_all(np.array([R[n]['f1s'] for n in SHOTS]), np.array([oldr[str(n)]['f1s'] for n in SHOTS]))
    c = pr['repr_vs_FINAL_repr_test']; log('repr vs FINAL_repr', ' '.join(f"{n}:{c[n]['diff']:+.4f}({c[n]['wins']})" for n in c))
    json.dump(RL.to_jsonable(pr), open(B + '/results/FINAL2_test_paired.json', 'w'), indent=1)
if stage == 'dev':
    json.dump(RL.to_jsonable(out), open(B + '/results/FINAL2_dev_verify_paired.json', 'w'), indent=1)
log('DONE')
