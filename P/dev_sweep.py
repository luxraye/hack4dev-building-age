
from pcommon import *
am,Xa,Z,ya,H=load()
SH=[50,100,200]
V = {
 'full_f.2': dict(full=True, frac=0.2),
 'full_wg.7': dict(full=True, wl=0.3, wg=0.7),
 'full_w3': dict(full=True, wl=0.34, wg=0.33, w3=0.33),
 'full_f.2_wg.7': dict(full=True, frac=0.2, wl=0.3, wg=0.7),
 'full_wsup2': dict(full=True, wsup=2.0),
 'base': {},
 'full': dict(full=True),
 'full_big': dict(full=True, n_est=500, leaves=31),
 'big': dict(n_est=500, leaves=31),
 'full_big_f.2': dict(full=True, n_est=500, leaves=31, frac=0.2),
 'full_big_wg.7': dict(full=True, n_est=500, leaves=31, wl=0.3, wg=0.7),
 'full_big_w3': dict(full=True, n_est=500, leaves=31, wl=0.34, wg=0.33, w3=0.33),
 'w3_only_big': dict(n_est=500, leaves=31, wl=0.34, wg=0.33, w3=0.33),
 'full_big_wsup2': dict(full=True, n_est=500, leaves=31, wsup=2.0),
 'full_big_f.2_wg.7': dict(full=True, n_est=500, leaves=31, frac=0.2, wl=0.3, wg=0.7),
}
import sys
names = sys.argv[1:] or list(V)
for nm in names:
    t=time.time(); r=eval_v2(Z,Xa,ya,H['dev'],5,[(50,V[nm])],SH)
    print(nm, ' '.join(f'{k}:{v[chr(109)+chr(101)+chr(97)+chr(110)]:.4f}' for k,v in r.items()), int(time.time()-t), flush=True)
