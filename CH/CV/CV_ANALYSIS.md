# Madrid CV score vs number of folds and repeats

Setup: RandomForest(n_estimators=500, class_weight='balanced', random_state=42, n_jobs=6), Madrid (76,263 px), organiser features via `common.baseline_features(cube)` = 58 features (the organiser's notebook uses ~60; its preprocessed_data.pkl is not on disk, so this is close but not identical). Random = RepeatedStratifiedKFold(random_state=42). Spatial = StratifiedGroupKFold over ~1 km blocks (meta.block), shuffle=True, seed 42+repeat. Metric: macro F1 per fit. SD = std across fits (ddof=1), SE = SD/sqrt(fits). Wall time is for the whole configuration on 6 cores shared with other jobs.

| Config | Random mean ± SD | SE | Spatial mean ± SD | SE | Gap | Wall random / spatial |
|---|---|---|---|---|---|---|
| 3×1 (3 fits) | 0.6265 ± 0.0036 | 0.0021 | 0.5895 ± 0.0118 | 0.0068 | +0.0370 | (first repeat of 3x3 run) |
| 3×3 (9 fits) | 0.6260 ± 0.0026 | 0.0009 | 0.5902 ± 0.0105 | 0.0035 | +0.0358 | 409 s / 344 s |
| 5×1 (5 fits) | 0.6315 ± 0.0047 | 0.0021 | 0.5944 ± 0.0130 | 0.0058 | +0.0371 | (first repeat of 5x5 run) |
| 5×5 (25 fits) | 0.6303 ± 0.0037 | 0.0007 | 0.5941 ± 0.0127 | 0.0025 | +0.0362 | 1172 s / 1152 s |
| 10×1 (10 fits) | 0.6324 ± 0.0066 | 0.0021 | 0.5953 ± 0.0249 | 0.0079 | +0.0372 | 540 s / 553 s |
| 10×2 (20 fits) | 0.6320 ± 0.0059 | 0.0013 | 0.5948 ± 0.0235 | 0.0053 | +0.0372 | 1055 s / 1068 s |

3x1 and 5x1 are the first repeat of the 3x3 / 5x5 runs (identical seeds and splits), so they were derived rather than refit. The 10x1 fits are the first 10 fits of 10x2.

Figure: cv_folds_repeats.png (thick marker + bar = mean ± SE; thin wide bar = ± SD across fits). Raw per-fit scores: cv_fits.json. Code: cv_folds_repeats.py, cv_10x2.py, analyze.py.

## Interpretation

- **Fewer repeats do not give a higher F1.** Within a fold count the mean barely moves with repeats: 5x1 0.6315 vs 5x5 0.6303; 3x1 0.6265 vs 3x3 0.6260; 10x1 0.6324 vs 10x2 0.6320 (random). Spatial is the same (0.5944 vs 0.5941; 0.5895 vs 0.5902). Differences are 0.0005-0.0015, well inside the SE of the few-fit runs. Repeats change the precision of the estimate (the SE shrinks from about 0.002 to 0.0007 for random 5 folds), not its expected value. A single lucky split can look higher, but that is noise.
- **More folds gives slightly higher F1** (more training data per fit): random 0.626 (3) -> 0.630 (5) -> 0.632 (10); spatial 0.590 -> 0.594 -> 0.595. Effect is about +0.004 to +0.006 from 3 to 10 folds, so it is small, and it is about the same size for both schemes.
- **The random-vs-spatial gap is large (about +0.036 F1) and did not grow with folds** in our data: +0.036, +0.036, +0.037 for 3, 5, 10 folds. This contradicts the expectation that leakage inflation rises with more folds. Random splits are still inflated by spatial leakage (neighbouring 30 m pixels in train and test), and spatial-block scores (about 0.59) are the more honest estimate for new locations, but the choice of fold count does not change how inflated random CV is, within this range.
- **Spatial CV is much noisier per fit** (SD 0.010-0.025 vs 0.003-0.006 random), and the noise grows with folds because the held-out fold is smaller and blocks vary in difficulty. 10-fold spatial has SD about 0.024 and individual folds from 0.548 to 0.633. Repeats help average over fold assignments, but fits are not independent (they share data), so SE is optimistic.
- **Coordinator's 0.6179 vs our 5x5 random 0.6303:** our value is 0.012 higher with the same protocol; the likely cause is the feature set (58 vs ~60 features, different/updated notebook features), not folds or repeats. We could not check this because the notebook's feature file is absent. Std (0.0037 vs their 0.0043) is similar.
- **Practical advice:** 5 folds x 1-2 repeats is enough for the mean; use spatial blocks for the headline number; report the spatial 5x5 figure (0.594 ± 0.013 SD) and avoid comparing numbers across different fold counts at the 0.005 level.
