"""Print a ranked table of all experiments in results/ (works anywhere, no data needed)."""
import glob, json, os

here = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in glob.glob(os.path.join(here, 'results', '*.json')):
    r = json.load(open(f))
    a = r.get('amsterdam') or {}
    rows.append((r.get('ams_avg') or 0, r['name'], (r.get('madrid') or {}).get('mean'),
                 [a.get(n, a.get(int(n)) if n.isdigit() else None) for n in ['5', '25', '50', '100', '200']]))
rows.sort(key=lambda x: -x[0])
print(f"{'experiment':28s} {'Madrid':>7s} {'n=5':>6s} {'n=25':>6s} {'n=50':>6s} {'n=100':>6s} {'n=200':>6s} {'avg':>6s}")
for avg, name, mad, ams in rows:
    f = lambda v: f"{v['mean']:.3f}" if isinstance(v, dict) else '   -  '
    print(f"{name:28s} {mad if mad is None else round(mad, 3)!s:>7s} " + ' '.join(f"{f(v):>6s}" for v in ams) + f" {avg:6.3f}")
