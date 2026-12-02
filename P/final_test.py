
from pcommon import *
am,Xa,Z,ya,H=load()
t=time.time(); ams=eval_v2(Z,Xa,ya,H['test'],10,None)
print({k:round(v['mean'],4) for k,v in ams.items()}, int(time.time()-t), flush=True)
summary('P_final_test', None, ams, notes='adapt_v2 rule: n>=50 -> LGBM on [Z, full ABC feats], frac 0.2; n<50 original | groups=ABC pool=test 10 trials | per-city-z/PCA/pseudo-labels use unlabelled Amsterdam features only')
