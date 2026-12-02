import sys, os, time, json
sys.path.insert(0,'/home/participant-f1/.h4d'); sys.path.insert(0,'/home/participant-f1/.h4d/final'); sys.path.insert(0,'/home/participant-f1/.h4d/P')
sys.path.insert(0,'/home/participant-f1/.h4d/A'); sys.path.insert(0,'/home/participant-f1/.h4d/B')
import numpy as np
import pipeline as PL
PL.NJ = 4; PL.P_MAD['n_jobs'] = 4
import adapt_v2 as AV
from common import fewshot_eval, summary
D = '/home/participant-f1/.h4d/P'

def load():
    mm, Xm = PL.features('Madrid', ('A','B','C')); am, Xa = PL.features('Amsterdam', ('A','B','C'))
    if os.path.exists(D + '/Z.npy'):
        Z = np.load(D + '/Z.npy')
    else:
        model = PL.madrid_model(Xm, mm.age_class.values); Z = PL.transfer_inputs(model, Xa); np.save(D + '/Z.npy', Z)
    return am, Xa, Z, am.age_class.values, PL.ams_halves(am)

def eval_v2(Z, Xa, ya, pool, trials, rules=None, shots=[5, 25, 50, 100, 200]):
    yp = ya[pool]
    def ap(Xs, ys, Xq):
        return AV.adapt_predict_v2(Z, Xa, pool[Xs[:, 0].astype(int)], ys, pool[Xq[:, 0].astype(int)], len(ys) // 4, rules)
    return fewshot_eval(ap, np.arange(len(yp))[:, None].astype(float), yp, trials=trials, shots=shots)
