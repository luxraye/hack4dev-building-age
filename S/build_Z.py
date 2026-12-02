"""Build and cache the Amsterdam transfer representation Z of final/pipeline.py (groups=('A',))."""
import sys, time, numpy as np
sys.path.insert(0, '/home/participant-f1/team/final')
import pipeline as PL
PL.NJ = 8; PL.P_MAD['n_jobs'] = 8
t = time.time()
mm, Xm = PL.features('Madrid', ('A',)); am, Xa = PL.features('Amsterdam', ('A',))
model = PL.madrid_model(Xm, mm.age_class.values)
Z = PL.transfer_inputs(model, Xa)
P0 = model.predict_proba(Xa).astype(np.float32)
D = '/home/participant-f1/team/S/'
np.save(D + 'Z.npy', Z); np.save(D + 'P0.npy', P0); np.save(D + 'ya.npy', am.age_class.values)
h = PL.ams_halves(am)
np.save(D + 'pool_test.npy', h['test']); np.save(D + 'pool_dev.npy', h['dev'])
np.save(D + 'block.npy', np.unique(np.asarray([str(v) for v in am.block.values]), return_inverse=True)[1].astype(np.int64))
print('Z', Z.shape, 'secs', int(time.time() - t)); print('DONE')
