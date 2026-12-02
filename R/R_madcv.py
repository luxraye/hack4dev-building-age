"""Track R task 6: Madrid spatial-block CV, 5 folds x 2 repeats, for the final Madrid model (LGBM P_MAD on final groups)
and the organiser RF baseline (RF300 balanced, 58 baseline feats). Same folds (common.madrid_cv seeds) -> paired by fold."""
import json, time, numpy as np, lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from R_lib import *
from common import madrid_cv, baseline_features
import final_config as FC

t0 = time.time()
mm, Xm = PL.features('Madrid', FC.GROUPS); ym, gm = mm.age_class.values, mm.block.values
fin = madrid_cv(lambda a, b, c: lgb.LGBMClassifier(**PL.P_MAD).fit(a, b).predict(c), Xm, ym, gm, n_repeats=2)
print('final', round(fin['mean'], 4), round(fin['std'], 4), int(time.time() - t0), flush=True)
del Xm
_, cm_, _ = load_city('Madrid'); XB = baseline_features(cm_).to_numpy(np.float32); del cm_
rf = madrid_cv(lambda a, b, c: RandomForestClassifier(300, class_weight='balanced', n_jobs=NJ, random_state=SEED).fit(a, b).predict(c),
               XB, ym, gm, n_repeats=2)
print('rf', round(rf['mean'], 4), round(rf['std'], 4), int(time.time() - t0), flush=True)
pc = paired(fin['f1s'], rf['f1s'])
json.dump(to_jsonable(dict(name='R_madrid_cv', groups=FC.GROUPS, folds='StratifiedGroupKFold 5 x 2 repeats (~1 km blocks)',
                           final=fin, rf_baseline=rf, paired_final_minus_rf=pc)), open(f'{RD}/R_madrid_cv.json', 'w'), indent=1)
print('paired', pc, 'DONE', flush=True)
