"""Clean reproducibility run of submission/run_all.py from the RAW organiser parquet files (seed 42).
Copies the submission code into a fresh temporary folder (fresh feature cache + fresh models/), runs run_all.py
end-to-end (features -> Madrid spatial CV -> Stage 1 -> Stage 2 10 trials x 5 n on all Amsterdam -> table + plot),
then compares the rebuilt features with the cached ones, hashes the Stage-1 model and records package versions.
usage: python repro.py   (log: repro.log; report: repro_report.json; the temporary folder is deleted separately)"""
import os, sys, json, time, shutil, hashlib, subprocess, platform
import numpy as np
B = '/home/participant-f1/.h4d'; SUB = B + '/submission'; TMP = B + '/repro_tmp'
if os.path.exists(TMP):
    shutil.rmtree(TMP)
os.makedirs(TMP + '/cache')
for f in ('features.py', 'stage1_madrid.py', 'stage2_amsterdam.py', 'run_all.py'):
    shutil.copy2(f'{SUB}/{f}', f'{TMP}/{f}')
env = dict(os.environ, H4D_CACHE=TMP + '/cache', PRESTO_DIR=SUB + '/presto', H4D_NJOBS='8', OMP_NUM_THREADS='8',
           H4D_DATA='/home/participant-f1/Building_Age_Classification/data')
t0 = time.time()
with open(TMP + '/run_all.log', 'w') as lf:
    rc = subprocess.run([sys.executable, '-u', 'run_all.py', '--n_jobs', '8'], cwd=TMP, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
secs = time.time() - t0
print('run_all rc', rc, 'secs', int(secs), flush=True)
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
rep = dict(returncode=rc, seconds=int(secs), python=sys.version.split()[0], platform=platform.platform(),
           cpu_count=os.cpu_count(), n_jobs=8,
           sha256_new=sha(TMP + '/models/madrid_lgbm.joblib'), sha256_submission=sha(SUB + '/models/madrid_lgbm.joblib'))
rep['model_identical'] = rep['sha256_new'] == rep['sha256_submission']
diffs = {}
for c in ('Madrid', 'Amsterdam'):
    for g in ('A', 'C'):
        a = np.load(f'{TMP}/cache/{c}_feat{g}.npy')
        for ref in ('submission/cache', 'cache'):
            b = np.load(f'{B}/{ref}/{c}_feat{g}.npy')
            diffs[f'{c}_{g}_vs_{ref}'] = dict(shape_equal=a.shape == b.shape, nan_equal=bool((np.isnan(a) == np.isnan(b)).all()),
                                              max_abs=float(np.nanmax(np.abs(a - b))))
    ca, cb = np.load(f'{TMP}/cache/{c}.npz'), np.load(f'{SUB}/cache/{c}.npz')
    diffs[f'{c}_cube_vs_submission'] = {k: float(np.nanmax(np.abs(ca[k].astype(float) - cb[k].astype(float)))) for k in ca.files}
rep['feature_diffs'] = diffs
# Stage-1 models: compare predictions on Amsterdam (the transfer input)
import joblib
sys.path.insert(0, SUB)
Xa = np.load(f'{TMP}/cache/Amsterdam_Z.npy'); Xb = np.load(f'{SUB}/cache/Amsterdam_Z.npy')
rep['amsterdam_Z_max_abs_diff_vs_submission'] = float(np.abs(Xa - Xb).max())
fr = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout.splitlines()
keep = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'lightgbm', 'torch', 'pyarrow', 'pyproj', 'joblib', 'matplotlib', 'einops')
rep['pip_freeze'] = [l for l in fr if l.split('==')[0].split(' @')[0].lower() in keep]
rep['results'] = json.load(open(TMP + '/outputs/results_random_all.json'))
json.dump(rep, open(B + '/final/repro_report.json', 'w'), indent=1)
# publish outputs into the submission (old ones kept in final/bak_pre_smooth)
os.makedirs(B + '/final/bak_pre_smooth', exist_ok=True)
for f in ('outputs/results_random_all.json', 'outputs/results_random_all.md', 'outputs/f1_vs_log2n_random_all.png', 'full_run.log',
          'models/stage1_info.json'):
    if os.path.exists(f'{SUB}/{f}'):
        shutil.copy2(f'{SUB}/{f}', B + '/final/bak_pre_smooth/' + os.path.basename(f))
for f in ('results_random_all.json', 'results_random_all.md', 'f1_vs_log2n_random_all.png'):
    shutil.copy2(f'{TMP}/outputs/{f}', f'{SUB}/outputs/{f}')
shutil.copy2(TMP + '/run_all.log', SUB + '/full_run.log')
print(json.dumps({k: v for k, v in rep.items() if k not in ('results', 'feature_diffs')})[:1500])
print('DONE', flush=True)
