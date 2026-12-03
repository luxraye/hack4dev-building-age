"""End-to-end: features -> Stage 1 (Madrid, spatial CV) -> Stage 2 (Amsterdam, n = 5/25/50/100/200) -> table + plot.

    python run_all.py                         # full run: Madrid CV + 10 trials per n, random per-class support, all Amsterdam
    python run_all.py --trials 2 --shots 5,50 --no_cv          # quick smoke test
    python run_all.py --selection representative --pool test    # other protocols
    python run_all.py --no_smooth                                # without neighbour smoothing (r, w: --r 2 --w 0.5)

Trial t uses seed 42 + t (support draw / k-means init); everything else is seeded with 42.
Outputs (outputs/): results_<tag>.json, results_<tag>.md (table), f1_vs_log2n_<tag>.png
"""
import os, json, time, argparse
import numpy as np
import features as FT
import stage1_madrid as S1
import stage2_amsterdam as S2

OUT = os.path.join(FT.HERE, 'outputs')
BASELINE = {5: 0.544, 25: 0.599, 50: 0.608, 100: 0.613, 200: 0.615}   # organisers' notebook (RF + nearest class mean)


def main(a):
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    shots = [int(v) for v in a.shots.split(',')]
    tag = a.tag or f'{a.selection}_{a.pool}{"" if not a.inductive else "_inductive"}{"" if a.smooth else "_nosmooth"}'
    for city in ('Madrid', 'Amsterdam'):                       # features (cached after the first run)
        FT.features(city)
    print(f'features ready [{int(time.time() - t0)}s]', flush=True)
    mad = None
    if a.cv or not os.path.exists(f'{S1.MODELS}/madrid_lgbm.joblib'):
        _, res = S1.train(cv=a.cv, n_jobs=a.n_jobs)
        mad = res.get('madrid_cv')
    elif os.path.exists(f'{S1.MODELS}/stage1_info.json'):
        mad = json.load(open(f'{S1.MODELS}/stage1_info.json')).get('madrid_cv')
    print(f'stage 1 ready [{int(time.time() - t0)}s]', flush=True)
    ams = {}
    for n in shots:
        r = [S2.adapt(n, seed=42 + t, selection=a.selection, transductive=not a.inductive, pool=a.pool,
                      smooth=a.smooth, r=a.r, w=a.w) for t in range(a.trials)]
        f = np.array([x['f1'] for x in r])
        ams[n] = dict(mean=float(f.mean()), std=float(f.std()), f1s=f.round(4).tolist(),
                      labels=float(np.mean([x['n_labels'] for x in r])))
        print(f'  n={n:3d}: {f.mean():.4f} +- {f.std():.4f}  ({a.trials} trials) [{int(time.time() - t0)}s]', flush=True)
    rec = dict(tag=tag, selection=a.selection, pool=a.pool, transductive=not a.inductive, trials=a.trials,
               peak_rule=S2.PEAK_RULE, smooth=dict(on=bool(a.smooth and not a.inductive), r=a.r, w=a.w), madrid_cv=mad, amsterdam=ams, ams_avg=float(np.mean([v['mean'] for v in ams.values()])),
               seconds=int(time.time() - t0))
    json.dump(rec, open(f'{OUT}/results_{tag}.json', 'w'), indent=1)
    lines = ['| | Madrid (spatial CV) | ' + ' | '.join(f'Ams n={n}' for n in shots) + ' | Ams avg |',
             '|---' * (len(shots) + 3) + '|',
             '| ours | ' + (f"{mad['mean']:.3f} ± {mad['std']:.3f}" if mad else '–') + ' | '
             + ' | '.join(f"{ams[n]['mean']:.3f} ± {ams[n]['std']:.3f}" for n in shots) + f" | {rec['ams_avg']:.3f} |",
             '| organiser baseline | 0.594 (our spatial CV) | ' + ' | '.join(f'{BASELINE.get(n, float("nan")):.3f}' for n in shots) + ' | |']
    open(f'{OUT}/results_{tag}.md', 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        x = np.log2(shots)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(x, [ams[n]['mean'] for n in shots], yerr=[ams[n]['std'] for n in shots], marker='o', capsize=4,
                    color='#1f4e79', label=f'ours ({a.selection}, {"transductive" if not a.inductive else "inductive"}'
                          f'{", smoothed" if a.smooth and not a.inductive else ""})')
        bx = [n for n in shots if n in BASELINE]
        ax.plot(np.log2(bx), [BASELINE[n] for n in bx], ls='--', marker='s', color='#999999', label='organiser baseline')
        ax.set_xticks(x); ax.set_xticklabels([str(n) for n in shots])
        ax.set_xlabel('labelled Amsterdam pixels per class, n (log2 scale)'); ax.set_ylabel('macro F1 (Amsterdam)')
        ax.set_title('Amsterdam macro F1 vs log2(n)'); ax.grid(alpha=.3); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(f'{OUT}/f1_vs_log2n_{tag}.png', dpi=150)
    except Exception as e:  # plotting is optional
        print('plot skipped:', e)
    print(f'DONE in {int(time.time() - t0)}s -> {OUT}', flush=True)
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shots', default='5,25,50,100,200')
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--selection', default='random', choices=['random', 'representative'])
    ap.add_argument('--pool', default='all', help="'all' (organiser protocol) | 'dev' | 'test' (our held-out half)")
    ap.add_argument('--inductive', action='store_true')
    ap.add_argument('--no_smooth', dest='smooth', action='store_false', help='disable neighbour smoothing (transductive only)')
    ap.add_argument('--r', type=int, default=S2.R_SMOOTH)
    ap.add_argument('--w', type=float, default=S2.W_SMOOTH)
    ap.add_argument('--no_cv', dest='cv', action='store_false')
    ap.add_argument('--n_jobs', type=int, default=12)
    ap.add_argument('--tag', default='')
    main(ap.parse_args())
