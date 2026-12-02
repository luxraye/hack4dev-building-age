
from pcommon import *
t=time.time(); am,Xa,Z,ya,H=load(); print('loaded',Xa.shape,Z.shape,int(time.time()-t),flush=True)
t=time.time(); r=eval_v2(Z,Xa,ya,H['dev'],2,None,[50]); print(type(r), str(r)[:600], int(time.time()-t),flush=True)
