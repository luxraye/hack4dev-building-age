"""Check that features.presto_embeddings reproduces the team's cached Presto embeddings (Track C parquet files).

    python verify_presto.py /path/to/presto_dir_with_parquets [n_pixels]
"""
import sys
import numpy as np, pandas as pd
import features as FT

ref_dir = sys.argv[1] if len(sys.argv) > 1 else '/home/participant-f1/.h4d/C'
k = int(sys.argv[2]) if len(sys.argv) > 2 else 300
enc = FT.load_presto()
for city in ('Madrid', 'Amsterdam'):
    meta, cube, _ = FT.load_city(city)
    idx = np.sort(np.random.default_rng(0).choice(len(meta), k, replace=False))
    E = FT.presto_embeddings(meta.iloc[idx], cube[idx], city, enc=enc)
    ref = meta.iloc[idx][['px_key', 'py_key']].merge(pd.read_parquet(f'{ref_dir}/presto_{city}.parquet'), on=['px_key', 'py_key'], how='left')
    R = ref.drop(columns=['px_key', 'py_key']).to_numpy(np.float32)
    print(f'{city}: {k} pixels, {E.shape[1]} dims, max |diff| = {np.abs(E - R).max():.2e}, max |ref| = {np.abs(R).max():.2f}', flush=True)
