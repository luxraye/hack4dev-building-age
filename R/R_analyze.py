"""Track R: paired dev comparisons + kill rule (keep a change only if dev avg macro F1 improves >= 0.005 and the
per-trial difference of the n-averaged score is positive in >= 8/10 trials). Writes R_dev_decisions.json."""
import json, glob, numpy as np
from R_lib import RD, SHOTS, paired, to_jsonable

F = {g: dict(np.load(f'{RD}/R_dev_{g}.npz')) for g in ['A', 'AB', 'AC', 'ABC'] if glob.glob(f'{RD}/R_dev_{g}.npz')}
for f in glob.glob(f'{RD}/R_ind_*_dev.npz'):
    g = f.split('R_ind_')[1].split('_dev')[0]
    for k, v in np.load(f).items(): F.setdefault(g, {})[k] = v


def comp(a, b):
    """a, b: (5, trials) arrays. Per-n paired stats + n-averaged paired stats + kill-rule verdict."""
    r = {str(n): paired(a[i], b[i]) for i, n in enumerate(SHOTS)}
    r['avg'] = paired(a.mean(0), b.mean(0))
    r['keep'] = bool(r['avg']['diff'] >= 0.005 and r['avg']['wins'] >= 8)
    return r


def ms(a):
    return {str(n): f'{a[i].mean():.4f}+-{a[i].std():.4f}' for i, n in enumerate(SHOTS)} | {'avg': f'{a.mean():.4f}'}


def line(lbl, r):
    return f'{lbl:28s} ' + ' '.join(f"{n}:{r[str(n)]['diff']:+.4f}({r[str(n)]['wins']})" for n in SHOTS) + \
        f" | avg {r['avg']['diff']:+.4f} [{r['avg']['ci'][0]:+.4f},{r['avg']['ci'][1]:+.4f}] wins {r['avg']['wins']} keep={r['keep']}"


scores = {g: {k: ms(v) for k, v in d.items()} for g, d in F.items()}
out = {'rule': 'keep iff n-averaged paired diff >= 0.005 and wins >= 8/10; per-n entries: [diff, wins]; avg: diff, 95% bootstrap CI, wins',
       'comparisons': {}}
C = out['comparisons']
for g in F:
    if g != 'A' and 'def' in F[g] and 'A' in F:
        C[f'groups {g} vs A (def)'] = comp(F[g]['def'], F['A']['def'])
for g in F:
    d = F[g]
    pairs = [('lr', 'def', 'noST'), ('def_bias', 'def', 'bias'), ('def_em', 'def', 'EM'), ('def_em05', 'def', 'EM0.5'),
             ('lr_bias', 'lr', 'bias|LR'), ('lr_em', 'lr', 'EM|LR'), ('lr_em05', 'lr', 'EM0.5|LR'), ('ord', 'lr', 'ordinal-only|LR'),
             ('lrord', 'lr', 'LR+ordinal|LR'), ('defo', 'def', 'LR+ordinal+ST'),
             ('ind_cityrank', 'def', 'inductive(cityrank) vs def'), ('ind_madrank', 'def', 'inductive(madrank) vs def')]
    for x, y, lbl in pairs:
        if x in d and y in d:
            C[f'{g}: {lbl}'] = comp(d[x], d[y])
for k, r in C.items():
    print(line(k, r))
print()
for g, d in scores.items():
    for k in ('def', 'lr', 'ind_cityrank', 'ind_madrank'):
        if k in d: print(g, k, d[k])
def compact(r):
    c = {str(n): [round(r[str(n)]['diff'], 4), r[str(n)]['wins']] for n in SHOTS}
    c['avg'] = dict(diff=round(r['avg']['diff'], 4), ci=[round(v, 4) for v in r['avg']['ci']], wins=r['avg']['wins'])
    c['keep'] = r['keep']
    return c


out['comparisons'] = {k: compact(r) for k, r in C.items()}
json.dump(to_jsonable(out), open(f'{RD}/R_dev_decisions.json', 'w'), separators=(',', ':'))
