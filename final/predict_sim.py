"""Simulated held-out test sets for submission/predict.py (+ final Amsterdam n=25 confusion matrix).
    python predict_sim.py check   # 500 in-file pixels per city: reference-based features == cached features
    python predict_sim.py ams     # Amsterdam 'test' half as a raw test parquet, 'dev' half as the transfer file, n=25 x 3 seeds
    python predict_sim.py mad     # Madrid: spatial fold 0 of 5 (20% of blocks) held out; temporary Stage 1 on the other 80%
    python predict_sim.py cm      # FINAL2 test pool, n=25 random, 10 trials (same draws): pooled confusion matrix
Temporary files go to final/tmp_pred_<stage>/ and are deleted at the end of each stage. Results -> results/PRED_<stage>.json"""
import os, sys, json, time, shutil
os.environ.setdefault('OMP_NUM_THREADS', '6'); os.environ['H4D_NJOBS'] = '6'
B = '/home/participant-f1/.h4d'
sys.path.insert(0, B + '/submission')
import numpy as np, pandas as pd, joblib
from sklearn.metrics import f1_score, confusion_matrix
import features as FT
import stage1_madrid as S1
import stage2_amsterdam as S2
import predict as PR

stage = sys.argv[1]
TMP = B + f'/final/tmp_pred_{stage}'; os.makedirs(TMP, exist_ok=True)
t0 = time.time(); OUT = {}
log = lambda *a: print(f'[{int(time.time() - t0)}s]', *a, flush=True)
CL = [1, 2, 3, 4]
RAW = {'Madrid': f'{FT.DATA}/madrid_train.parquet', 'Amsterdam': f'{FT.DATA}/amsterdam_data.parquet'}


def write_subset(city, meta_rows, path, drop_label=False):
    df = pd.read_parquet(RAW[city])
    keys = pd.MultiIndex.from_frame(meta_rows[['px_key', 'py_key']])
    sub = df[pd.MultiIndex.from_frame(df[['px_key', 'py_key']]).isin(keys)]
    if drop_label:
        sub = sub.drop(columns=['weighted_mean_year'])
    sub.to_parquet(path); return len(sub)


def rowcm(cm):
    return (cm / np.maximum(cm.sum(1, keepdims=True), 1)).round(3).tolist()


if stage == 'check':
    for city in ('Amsterdam', 'Madrid'):
        ref = PR.reference(city)
        rng = np.random.default_rng(0); rows = np.sort(rng.choice(len(ref['meta']), 500, replace=False))
        p = f'{TMP}/{city}_in500.parquet'; write_subset(city, ref['meta'].iloc[rows], p)
        mq, cq, Rq = PR._test_data(p, city, ref, 6)
        assert np.array_equal(mq[['px_key', 'py_key']].values, ref['meta'].iloc[rows][['px_key', 'py_key']].values)
        dA = np.abs(Rq[:, :448] - ref['R'][rows, :448]); dC = np.abs(Rq[:, 448:] - ref['R'][rows, 448:])
        dZ = np.abs(PR.zref(Rq, ref) - PR.zref(ref['R'][rows], ref))
        rk = [i for i, c in enumerate(FT.featsA(cq[:2]).columns) if c.startswith('rk')]
        OUT[city] = dict(maxabs_A=float(dA.max()), maxabs_A_rank=float(dA[:, rk].max()), maxabs_presto=float(dC.max()),
                         maxabs_z=float(dZ.max()), mean_abs_z=float(dZ.mean()))
        if city == 'Madrid':
            r = PR.predict_file(p, 'Madrid', out_csv=f'{TMP}/m.csv', ref=ref)
            model = joblib.load(f'{S1.MODELS}/madrid_lgbm.joblib')
            p0 = model.predict(PR.zref(ref['R'][rows], ref))
            OUT[city].update(f1_in_sample=r['f1'], agree_with_cached=float((p0 == r['df'].pred_class.values).mean()))
        log(city, OUT[city])
    # smoke: no weighted_mean_year column (labels absent)
    p = f'{TMP}/Amsterdam_nolabel.parquet'; ref = PR.reference('Amsterdam')
    write_subset('Amsterdam', ref['meta'].iloc[:300], p, drop_label=True)
    r = PR.predict_file(p, 'Amsterdam', n=25, seed=42, out_csv=f'{TMP}/a.csv')
    OUT['no_label_smoke'] = dict(n=r['n_pixels'], has_f1='f1' in r, overlap_removed=r['n_overlap'],
                                 class_counts=np.bincount(r['df'].pred_class, minlength=5)[1:].tolist())
    r = PR.predict_file(p, 'Amsterdam', n=25, seed=42, transductive=False, out_csv=f'{TMP}/a.csv')
    OUT['no_label_inductive_smoke'] = dict(n=r['n_pixels'], class_counts=np.bincount(r['df'].pred_class, minlength=5)[1:].tolist())
    log(OUT['no_label_smoke'], OUT['no_label_inductive_smoke'])

elif stage == 'ams':
    s = S2.state(); meta = s['meta']; ya = s['ya']; H = FT.ams_halves(meta)
    ref_f1 = {}
    for sd in (42, 43, 44):                                  # same draws with the cached whole-city features (paired ref)
        sup = S2.select_random(ya, H['dev'], 25, sd); q = np.setdiff1d(np.arange(len(ya)), sup)
        pred = S2.adapt_transductive(sup, ya[sup], q, 25)
        te = np.isin(q, H['test']); ref_f1[sd] = float(f1_score(ya[q][te], pred[te], average='macro'))
    log('cached-feature reference', ref_f1)
    pt, pd_ = f'{TMP}/ams_test.parquet', f'{TMP}/ams_transfer.parquet'
    write_subset('Amsterdam', meta.iloc[H['test']], pt); write_subset('Amsterdam', meta.iloc[H['dev']], pd_)
    ref = PR.reference('Amsterdam', pd_, 6); log('transfer reference built', ref['R'].shape)
    assert np.array_equal(ref['meta'][['px_key', 'py_key']].values, meta.iloc[H['dev']][['px_key', 'py_key']].values)
    res = {}; cms = np.zeros((4, 4), int)
    for sd in (42, 43, 44):
        r = PR.predict_file(pt, 'Amsterdam', n=25, seed=sd, train=pd_, ref=ref, out_csv=f'{TMP}/ams_pred.csv')
        res[sd] = dict(f1=r['f1'], seconds=r['seconds'], cached_ref=ref_f1[sd], diff=r['f1'] - ref_f1[sd]); cms += r['cm']
        log(sd, res[sd])
    f = np.array([res[k]['f1'] for k in res]); g = np.array([ref_f1[k] for k in ref_f1])
    OUT.update(n=25, seeds=res, mean=float(f.mean()), std=float(f.std()), cached_mean=float(g.mean()),
               mean_diff=float((f - g).mean()), cm_rows=rowcm(cms), n_test=int(len(H['test'])), n_transfer=int(len(H['dev'])))
    mq, cq, Rq = PR._test_data(pt, 'Amsterdam', ref, 6)
    OUT['feature_shift_vs_citywide'] = dict(mean_abs_z_diff=float(np.abs(PR.zref(Rq, ref) - FT.city_z(PR.reference('Amsterdam')['R'])[H['test']]).mean()))
    rng = np.random.default_rng(1); small = meta.iloc[H['test']].iloc[np.sort(rng.choice(len(H['test']), 500, replace=False))]
    ps = f'{TMP}/ams_small.parquet'; write_subset('Amsterdam', small, ps)
    r = PR.predict_file(ps, 'Amsterdam', n=25, seed=42, train=pd_, ref=ref, out_csv=f'{TMP}/ams_small.csv')
    OUT['small500'] = dict(f1=r['f1'], seconds=r['seconds'], overlap_removed=r['n_overlap'])
    log('small', OUT['small500'])

elif stage == 'mad':
    from sklearn.model_selection import StratifiedGroupKFold
    mm, _, _ = FT.load_city('Madrid'); ym = mm.age_class.values
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=FT.SEED)
    tr, te = next(cv.split(np.zeros(len(ym)), ym, mm.block.values))           # = fold 0 of stage1_madrid.spatial_cv
    pt, ptr = f'{TMP}/mad_test.parquet', f'{TMP}/mad_train80.parquet'
    write_subset('Madrid', mm.iloc[te], pt); write_subset('Madrid', mm.iloc[tr], ptr); log('written', len(tr), len(te))
    ref = PR.reference('Madrid', ptr, 6); log('reference built', ref['R'].shape)
    assert np.array_equal(ref['meta'].age_class.values, ym[tr])
    model = S1.madrid_lgbm(6).fit(PR.zref(ref['R'], ref), ref['meta'].age_class.values)
    joblib.dump(model, f'{TMP}/madrid_lgbm_fold0.joblib'); log('temporary stage 1 trained')
    r = PR.predict_file(pt, 'Madrid', train=ptr, ref=ref, model_path=f'{TMP}/madrid_lgbm_fold0.joblib', out_csv=f'{TMP}/mad_pred.csv')
    info = json.load(open(f'{S1.MODELS}/stage1_info.json'))['madrid_cv']['f1s'][0]
    OUT.update(f1=r['f1'], cached_fold0=info, diff=r['f1'] - info, cm_rows=rowcm(r['cm']), n_test=int(len(te)),
               n_train=int(len(tr)), predict_seconds=r['seconds'])
    rng = np.random.default_rng(1); ps = f'{TMP}/mad_small.parquet'
    write_subset('Madrid', mm.iloc[te].iloc[np.sort(rng.choice(len(te), 500, replace=False))], ps)
    r2 = PR.predict_file(ps, 'Madrid', train=ptr, ref=ref, model_path=f'{TMP}/madrid_lgbm_fold0.joblib', out_csv=f'{TMP}/mad_small.csv')
    big = r['df'].set_index(['px_key', 'py_key']).loc[list(zip(r2['df'].px_key, r2['df'].py_key)), 'pred_class'].values
    OUT['small500'] = dict(f1=r2['f1'], agree_with_full_file=float((big == r2['df'].pred_class.values).mean()))
    log(OUT)

elif stage == 'cm':
    for p in (B, B + '/R'):
        sys.path.insert(0, p)
    import R_lib as RL
    from common import SHOTS
    s = S2.state(); ya = s['ya']; pool = FT.ams_halves(s['meta'])['test']; yp = ya[pool]
    ref = json.load(open(B + '/results/FINAL2_random_test.json'))['amsterdam']['25']['f1s']
    cm = np.zeros((4, 4), int); f1s = []
    for n, t, sup, q in RL.draws(yp, 10, SHOTS):
        if n != 25:
            continue
        pred = S2.adapt_transductive(pool[sup], yp[sup], pool[q], n)
        f1s.append(float(f1_score(yp[q], pred, average='macro'))); cm += confusion_matrix(yp[q], pred, labels=CL)
    OUT.update(n=25, trials=len(f1s), f1s=f1s, final2_f1s=ref, max_abs_diff_vs_final2=float(np.max(np.abs(np.array(f1s) - ref))),
               cm_counts=cm.tolist(), cm_rows=rowcm(cm), pooled_macro_f1_mean=float(np.mean(f1s)))
    log(OUT)

json.dump(OUT, open(f'{B}/results/PRED_{stage}.json', 'w'), indent=1, default=float)
shutil.rmtree(TMP, ignore_errors=True)
log('DONE', stage)
