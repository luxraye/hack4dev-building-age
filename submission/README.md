# Building age from 40 years of Landsat: Madrid → Amsterdam transfer (Hack4Dev 2026, Group Scyther)

This folder is the complete, runnable submission. It contains:

- **Stage 1**: a LightGBM classifier trained on all 76,263 Madrid pixels.
- **Stage 2**: a procedure that adapts the Madrid model to Amsterdam from *n* labelled pixels per class (n = 5, 25, 50, 100, 200).

## 1. How to run

```bash
# once: dependencies + the Presto foundation model (code + 3.3 MB weights, both in the public repo)
pip install numpy pandas scipy scikit-learn lightgbm torch einops pyproj pyarrow joblib matplotlib
git clone https://github.com/nasaharvest/presto            # inside this folder -> ./presto
#   weights used: ./presto/data/default_model.pt ; code used: ./presto/single_file_presto.py

# optional environment variables (defaults are the hackathon JupyterHub paths)
export H4D_DATA=/home/participant-f1/Building_Age_Classification/data   # madrid_train.parquet, amsterdam_data.parquet
export H4D_CACHE=$PWD/cache        # feature cache (≈ 600 MB)
export PRESTO_DIR=$PWD/presto

python run_all.py                  # everything: features, Madrid spatial CV, Stage 1, Stage 2 (10 trials x 5 n), table, plot
python run_all.py --trials 2 --shots 5,25 --no_cv            # 2-minute smoke test once features are cached

python stage1_madrid.py --cv       # Stage 1 only (+ spatial-block CV score) -> models/madrid_lgbm.joblib
python madrid_cv_smoothed.py        # Madrid spatial-block CV with and without neighbour smoothing (0.642 / 0.659)
python stage2_amsterdam.py --n 25 --seed 42                  # one adaptation, prints macro F1 on the unlabelled rest
python stage2_amsterdam.py --n 25 --selection representative # we choose which 4n pixels to label (k-means)
python stage2_amsterdam.py --n 25 --inductive                # fallback that uses no unlabelled Amsterdam pixels
python stage2_amsterdam.py --n 25 --no_smooth                # switch off neighbour smoothing (default on: --r 2 --w 0.5)
python verify_presto.py            # checks the Presto code reproduces the team's cached embeddings
```

**Presto band mapping (automatic).** `features.py` maps the six Landsat bands onto Presto's Sentinel-2 channels; nothing needs configuring. Blue → B2, Green → B3, Red → B4, NIR → B8, SWIR1 → B11, SWIR2 → B12, plus NDVI computed from NIR and Red. Presto's other channels (Sentinel-1 radar, red edge, B8A, ERA5 weather, SRTM elevation) are masked, which Presto supports because it was pretrained with random channel masking. Each square gets 640 numbers: four decade windows (1984–93, 1994–2003, 2004–13, 2014–23) × 128, plus one 12-step sequence across 1984–2024 × 128. `python verify_presto.py` checks that a fresh Presto install reproduces the team's cached embeddings.

In Python:

```python
from stage2_amsterdam import adapt, predict
r = adapt(25, seed=42, selection='random', transductive=True)   # r['f1'], r['pred'], r['query_idx'], r['support_idx']
r = adapt(25, smooth=False)                                       # without neighbour smoothing (r=2, w=0.5 by default)
pred = predict(my_support_idx, my_labels, my_query_idx)          # your own labels (row indices of the Amsterdam table)
```

**Seeds.** Everything is seeded with 42. In `run_all.py`, trial *t* draws its support set with seed 42 + *t*.

**Runtime.** Measured on the hackathon hub (16 CPU cores, no GPU, n_jobs = 12):

| Step | Time |
|---|---|
| Data cubes + group-A features, both cities | ≈ 1 min |
| Presto embeddings (Madrid 3.5 min, Amsterdam 1 min) | ≈ 4.5 min |
| Stage 1 training | ≈ 1.5 min |
| Madrid 5-fold spatial CV | ≈ 6 min |
| One Stage 2 adaptation | 1–10 s, depending on n |
| Full `run_all.py` with cached features | ≈ 11 min (≈ 3 min with `--no_cv`) |
| Full `run_all.py` from the raw parquet files (empty cache, n_jobs = 8) | ≈ 20 min (1,199 s: features 6 min, Madrid CV + Stage 1 10 min, Stage 2 4 min) |

Features are cached in `H4D_CACHE`. Peak RAM is under 10 GB.

**Trained Stage 1 model.** On the hub it is at `/home/participant-f1/.h4d/submission/models/madrid_lgbm.joblib`, together with `city_scalers.npz` (per-city feature mean and std) and `stage1_info.json`. It is not in git because of its size. `python stage1_madrid.py` rebuilds it deterministically.

**Tested versions.** See section 5 (Reproducibility).

### Predicting on new data / organiser held-out test sets

`predict.py` is the inference entry point. Its input is one parquet file in the organiser layout: one row per pixel-year,
with `px_key, py_key, year, pixel_x, pixel_y, coverage, Blue_1..SWIR2_3, qa_valid_1..3`. The column `weighted_mean_year`
is optional. The output is a CSV with `px_key, py_key, pred_class` (1–4) and `confidence` (the probability or normalised
score of the predicted class). If the test file contains `weighted_mean_year`, the script also prints the macro F1 and the
confusion matrix (counts and row proportions).

```bash
# Madrid: the shipped Stage 1 model (models/madrid_lgbm.joblib)
python predict.py --test madrid_test.parquet --city Madrid --out pred_madrid.csv

# Amsterdam: adapt Stage 2 with n = 25 random labelled pixels per class from amsterdam_data.parquet, then predict
python predict.py --test amsterdam_test.parquet --city Amsterdam --n 25 --seed 42 --out pred_amsterdam.csv
#   other options: --n 5|50|100|200, --selection representative, --inductive, --no_smooth,
#                  --transfer <other labelled Amsterdam file>, --n_jobs 6
```

```python
from predict import predict_file
r = predict_file('amsterdam_test.parquet', 'Amsterdam', n=25, seed=42, selection='random',
                 transductive=True, smooth=True, out_csv='pred_amsterdam.csv')   # r['df'], r['f1'], r['cm']
```

How new pixels are handled. This adds no new model logic: the features, Stage 1 and Stage 2 are the functions in
`features.py`, `stage1_madrid.py` and `stage2_amsterdam.py`.
- **Reference-based city-relative features.**
  - Group-A percentile ranks place each test pixel within the **training file's** per-year distribution of its city
    (`features.pct_rank` with a reference: the midpoint of `np.searchsorted` left and right).
  - The per-city z-score uses the training file's mean and standard deviation (`madrid_train.parquet` for Madrid,
    `amsterdam_data.parquet` for Amsterdam).
  - So a small test file cannot distort ranks or z-scores. For pixels that are in the training file, these features equal
    the cached training features: group A is identical (max abs diff 0.0), Presto differs by at most 1e-6 and the z-scores
    by at most 4e-6. The shipped model's predictions agree 100 % (`results/PRED_check.json`).
- **Presto** is run per pixel. Latitude and longitude come from `pixel_x`/`pixel_y` (EPSG 32630 for Madrid, 32631 for
  Amsterdam).
- **Madrid.** Stage 1 is applied directly. It has no adaptation step, so `--n`, `--seed` and `--no_smooth` are ignored.
- **Amsterdam.**
  - The n labelled pixels per class are drawn (with the given seed) from the transfer file only.
  - The transductive steps use the unlabelled pixels of both the transfer file and the test file, but never a test label.
    These steps are the standardisation of the Madrid log-probabilities, the PCA, the self-training pseudo-labels and the
    neighbour smoothing.
  - Test pixels that also occur in the transfer file are removed from the transfer side.

**Simulated held-out tests** (`../final/predict_sim.py`; temporary files deleted afterwards):

| Simulation | predict.py | Same split, cached features | Note |
|---|---|---|---|
| Amsterdam: test half (12,167 px) as raw test file; dev half (13,825 px) as the only transfer file; n = 25 random, seeds 42/43/44 | **0.646 ± 0.005** (0.640 / 0.648 / 0.651) | 0.648 (same draws) | −0.002 from reference-based features |
| Amsterdam: 500 random test-half pixels as test file | 0.623 (seed 42) | – | works with small files |
| Madrid: spatial fold 0 (20 % of ~1 km blocks, 15,255 px) held out; a temporary Stage 1 trained on the other 80 % | **0.628** | 0.627 (fold 0 of the shipped CV; CV mean 0.642) | +0.001 |
| Madrid: 500 random pixels of that fold | 0.666 | – | predictions are 100 % identical to those from the full fold file |

The Amsterdam simulation scores 0.646, below the headline 0.671 (`FINAL2_random_test`, n = 25). The difference comes from
the split, not from `predict.py`: the cached-feature pipeline scores the same 0.648 on this split. In the simulation, the
labels come from blocks that are spatially disjoint from the test pixels. In FINAL2 they are drawn inside the scored half.
A held-out test set with labels drawn elsewhere in the city is therefore expected to score about 0.02–0.03 lower.
In the Amsterdam simulation, the reference-based z-scores of the test pixels differ from the city-wide ones by 0.025 on
average (`results/PRED_ams.json`). `results/PRED_mad.json` holds the Madrid simulation.

**Runtime** (hub, n_jobs = 6, feature cache of the provided files present):

| Step | Time |
|---|---|
| Madrid, 15,255 test pixels (cube, group A, Presto, prediction) | 42 s |
| Amsterdam, 12,167 test pixels, first seed | 40 s |
| Amsterdam, each further seed on the same test file (in one Python session) | 5 s |
| 500-pixel test file | ≈ 4 s |
| Custom `--transfer` / `--train` file without a cache: features of that file (13.8k px; 61k px) | 45 s; 3 min |
| Empty cache: the features of the provided files are built once | ≈ 6 min |

## 2. Design in plain language

1. **Data.** Each pixel gets one cloud-screened summer reading per year for 1983–2024, with 6 bands. Gaps are filled linearly in time.
2. **City-proof features (group A, 448 numbers per pixel).**
   - We compute 14 yearly series: 6 bands, 5 indices, brightness and 2 band ratios.
   - Each series is summarised by its level, its trend, its early/mid/late averages and the size and year of its largest jump.
   - The same summaries are also computed on the pixel's **percentile rank within its own city that year**, for example "brighter than 80 % of Amsterdam in 1995". This removes city-wide differences in climate, materials and sensor calibration.
3. **Foundation-model features (group C, 640 numbers).**
   - We run NASA Harvest's pretrained **Presto** transformer on our Landsat series. Landsat bands are mapped to the matching Sentinel-2 bands, and the missing inputs are masked.
   - The model is run on 4 ten-year windows plus one 12-step sequence covering the whole record.
4. **Per-city standardisation.** Every feature is z-scored within its city.
5. **Stage 1 (Madrid).** A LightGBM classifier (500 trees, balanced classes) is trained on all Madrid pixels.
6. **Stage 2 ("Madrid guesses, Amsterdam corrects").**
   - The Madrid model scores every Amsterdam pixel.
   - A logistic regression, trained on the *n* × 4 labelled pixels, corrects that guess. Its inputs are the Madrid scores plus 40 principal components of Amsterdam's own features.
   - **Self-training:** the most confident 40 % of each predicted class become pseudo-labels for a small LightGBM. Its output is blended 50/50 with the logistic regression.
   - **Peak rule (n ≥ 50):** this LightGBM also sees all 1,088 features and uses only the top 20 % of pseudo-labels.
   - **Neighbour smoothing (default on).** Buildings of one age come in neighbourhoods. The blended class scores are
     computed for every unlabelled Amsterdam pixel and turned into log-probabilities. Each pixel's final score is
     half its own and half the average over the other unlabelled pixels in its 5 × 5 window (150 m × 150 m; `r = 2`,
     `w = 0.5`). Labelled pixels are never used as neighbours, and no neighbour's *label* is used, only predictions.
7. **Optional: choosing which pixels to label (`selection='representative'`).**
   - Instead of random pixels, we cluster Amsterdam into 4n groups (k-means on the Stage 2 representation) and label the pixel at the centre of each group.
   - The budget is the same, 4n labels, but the classes are no longer exactly balanced.

**Transductive vs. inductive.**
- **Transductive (default).** Stage 2 uses the *unlabelled* features of all Amsterdam pixels for the per-city z-score, the PCA, the pseudo-labels and the neighbour smoothing. It never uses their labels. This matches the real use case: all imagery of a new city is available, and only labels are scarce.
- **Inductive (`transductive=False`).** Standardisation and PCA come from the labelled pixels only, percentile ranks are taken against Madrid, and there is no self-training and **no neighbour smoothing** (smoothing needs predictions for the unlabelled neighbours). Use this when only the labelled pixels can be touched. On our dev half it scores 0.670 on average, vs. 0.700 for the transductive path without smoothing and 0.721 with it.

## 3. Evaluation protocol and honest validation

- **Madrid (Stage 1).** We use spatial-block cross-validation: whole ~1 km blocks are held out, 5 folds × 2 repeats. Random pixel splits inflate the score by about 0.035, because neighbouring pixels are near-duplicates.
- **Amsterdam (Stage 2).** We follow the organisers' protocol:
  - draw *n* random labelled pixels per class;
  - score macro F1 on all remaining pixels;
  - repeat 10 times per *n*.
- **Honest model choice.** Our methods were developed while looking at Amsterdam scores. To keep the reported numbers honest, Amsterdam is split into two halves by ~1 km block (`features.ams_halves`):
  - **dev half:** every design decision was made here, using a pre-registered kill rule. A change was kept only if it improved the n-averaged F1 by at least 0.005 *and* won at least 8 of 10 paired trials.
  - **test half:** touched once, for the frozen configuration.
- **Decisions made on dev:**
  - Feature groups A + C: +0.0057 vs. A alone, 8/10 wins. Adding change-point features on top was killed (+0.002).
  - Self-training is kept at every *n*. Removing it cost 0.010–0.020.
  - Peak rule: +0.0155 averaged over n = 50/100/200, 10/10 wins, so it was kept.
  - Neighbour smoothing (challenger round, track CH/T): +0.0209 n-averaged [95 % CI +0.0199, +0.0221], 10/10 paired wins;
    per n +0.024 / +0.026 / +0.018 / +0.018 / +0.018. r = 2..4 at w = 0.5 formed a plateau; we kept the smallest window.
    Re-run with the integrated submission code on the same draws: 0.649 / 0.706 / 0.729 / 0.749 / 0.769, avg 0.721,
    +0.0210 vs. no smoothing, 10/10 wins (`results/FINAL2_dev_verify*.json`).
  - Killed: bias calibration, EM prior correction, ordinal models; in the challenger round TabPFN v2 as the Stage 2
    classifier, metric learning, and XGBoost / CatBoost / ExtraTrees / ensembles for Stage 1 (Madrid CV 0.645 at best
    vs. 0.642, below the kill rule).
- **Protocol.** The organisers indicated that the labelled pixels are a **random sample of n per class**. Random
  per-class support is therefore our headline protocol. Choosing which pixels to label (representative selection) is an
  optional extension, off by default.
- **Results.** Final configuration (with neighbour smoothing), Amsterdam **test half**, 10 trials per *n*, mean ± std of
  macro F1 (`results/FINAL2_random_test.json`, `results/FINAL2_repr_test.json`):

| | Madrid (spatial CV) | n=5 | n=25 | n=50 | n=100 | n=200 | Avg |
|---|---|---|---|---|---|---|---|
| **Ours, random labels — HEADLINE (organisers' protocol)** | 0.659 ± 0.015 | 0.588 ± 0.038 | 0.671 ± 0.019 | 0.710 ± 0.011 | 0.739 ± 0.008 | 0.755 ± 0.005 | **0.692** |
| Ours, representative labels (optional extension: 4n labels, k-means) | 0.659 ± 0.015 | 0.643 ± 0.015 | 0.671 ± 0.006 | 0.705 ± 0.009 | 0.747 ± 0.006 | 0.767 ± 0.004 | 0.707 |
| Ours before neighbour smoothing, random labels (same draws) | 0.642 ± 0.014 | 0.574 ± 0.032 | 0.652 ± 0.016 | 0.695 ± 0.012 | 0.722 ± 0.006 | 0.739 ± 0.004 | 0.677 |
| Organiser-style baseline (same draws) | 0.593 ± 0.012 | 0.545 | 0.598 | 0.602 | 0.609 | 0.609 | 0.593 |

**Madrid with smoothing.** The Madrid figure in the first two rows applies the same neighbour smoothing (r = 2, w = 0.5, chosen on the Amsterdam dev half) to the out-of-fold predictions of 5-fold spatial-block CV: 0.642 without, 0.659 ± 0.015 with, better on 5/5 folds. Reproduce with `python madrid_cv_smoothed.py`. The Stage 1 model itself is unchanged.

On the test half, smoothing added +0.016 on average over the pre-smoothing model (same draws; 10/10 n-averaged wins,
per n +0.014 / +0.019 / +0.014 / +0.016 / +0.016). Its per-n gain on test is a little smaller than on dev (+0.021).
The "before smoothing" row used an earlier build of the Stage 1 model. That build differs only through ~1e-6 float noise
in the Presto features, so this comparison also contains the noise of retraining Stage 1.

On the same support draws, the frozen model *before* the peak rule was added beats the baseline in 9/10 trials at n = 5 and in 10/10 at every other n (see `results/R_test_paired.json`). The peak rule only changes n ≥ 50, where it improved the dev half in 10/10 paired draws. Self-training: removing it from the final A+C model cost 0.011–0.020 at every n on the dev half (`results/R_dev_decisions.json`, "AC: noST").

- **Full-city run.** `python run_all.py` uses the whole of Amsterdam, as the organisers will (seed 42 + t for trial t,
  from the raw parquet files, see section 5). It gives:

| | Madrid (spatial CV, 5 folds) | n=5 | n=25 | n=50 | n=100 | n=200 | Avg |
|---|---|---|---|---|---|---|---|
| **Ours, all Amsterdam, random labels (with smoothing)** | 0.641 ± 0.013 | 0.629 ± 0.020 | 0.693 ± 0.009 | 0.713 ± 0.009 | 0.738 ± 0.007 | 0.755 ± 0.003 | **0.705** |
| Ours, all Amsterdam, random labels, before smoothing | 0.641 ± 0.013 | 0.607 ± 0.018 | 0.668 ± 0.009 | 0.695 ± 0.009 | 0.722 ± 0.006 | 0.736 ± 0.004 | 0.686 |
| Organisers' published baseline | – | 0.544 | 0.599 | 0.608 | 0.613 | 0.615 | 0.596 |

These full-city numbers are slightly optimistic, because the hyper-parameters were chosen on half of these pixels. The test-half table above is the honest estimate.

**Confusion matrices of the final model** (row-normalised: each row is a true class and sums to 1; columns are the
predicted class). Madrid: out-of-fold predictions of the A + C LightGBM, spatial-block CV 5 folds × 2 repeats
(`results/R_madrid_cv.json`, `final`). Amsterdam: held-out test half, n = 25 random labels per class, pooled over the same
10 draws as `FINAL2_random_test` (they reproduce its per-trial F1 exactly, mean 0.671; `results/PRED_cm.json`).

| True class | Madrid → 1 | → 2 | → 3 | → 4 | Amsterdam (n=25) → 1 | → 2 | → 3 | → 4 |
|---|---|---|---|---|---|---|---|---|
| 1 (Madrid < 1960, Amsterdam < 1945) | **0.537** | 0.364 | 0.057 | 0.042 | **0.732** | 0.213 | 0.040 | 0.015 |
| 2 (to 1984) | 0.152 | **0.703** | 0.095 | 0.050 | 0.252 | **0.636** | 0.082 | 0.030 |
| 3 (1984–2004) | 0.052 | 0.197 | **0.633** | 0.119 | 0.076 | 0.219 | **0.641** | 0.065 |
| 4 (2004–2024) | 0.028 | 0.133 | 0.163 | **0.676** | 0.032 | 0.168 | 0.132 | **0.668** |

**Known limits.**
- Most remaining errors are class 1 ↔ 2 confusions (pre-1945/60 vs. post-war to 1984). Construction before 1984 left no trace in the Landsat record.
- Labels are area-weighted mean years, so mixed-age pixels near class boundaries are inherently ambiguous.

## 4. Files

| File | Purpose |
|---|---|
| `features.py` | Data cube from the organiser parquet files, group-A features, Presto embeddings, per-city z-score, dev/test split |
| `stage1_madrid.py` | Trains and saves the Madrid LightGBM (+ spatial CV with `--cv`) |
| `stage2_amsterdam.py` | `adapt(n, seed, selection, transductive, pool, smooth, r, w)`, `predict(...)`, `smooth_scores(...)`; CLI |
| `predict.py` | Inference on new organiser-format parquet files (held-out test sets): `predict_file(...)`; CLI |
| `../final/predict_sim.py` | Simulated held-out tests for `predict.py` and the final Amsterdam confusion matrix (`results/PRED_*.json`) |
| `run_all.py` | End-to-end run → `outputs/results_*.md/json`, `outputs/f1_vs_log2n_*.png` |
| `smoke.sh`, `smoke.log`, `models/stage1_info.json` | The hub smoke test (before smoothing) and the Stage 1 info |
| `full_run.log`, `outputs/results_random_all.{md,json}`, `outputs/f1_vs_log2n_random_all.png` | The clean end-to-end run from the raw files (section 5) |
| `../final/final2_run.py`, `../final/repro.py` | Dev verification + one test confirmation (FINAL2) and the reproducibility run |
| `verify_presto.py` | Re-embeds 300 random pixels per city and compares with the cached embeddings (max abs diff ≈ 1e-6) |

## 5. Reproducibility

A clean end-to-end run (`../final/repro.py`) copied the four `.py` files into an empty folder and pointed `H4D_CACHE` at a new,
empty cache. It then ran `python run_all.py --n_jobs 8` from the raw organiser parquet files (`madrid_train.parquet`,
`amsterdam_data.parquet`), with seed 42. It rebuilt the cubes, group-A and Presto features, ran the Madrid spatial CV, trained
Stage 1 and ran Stage 2 (10 trials × 5 n, all Amsterdam, smoothing on). Its log is `full_run.log`; its outputs are
`outputs/results_random_all.{md,json}` and `outputs/f1_vs_log2n_random_all.png`.

- **Outcome.** Return code 0. Total runtime **1,199 s (≈ 20 min)** on the hub (16 cores shared with another job, n_jobs = 8).
- **Rebuilt features vs. the cached ones.**
  - Against the submission cache, every array is identical (max abs diff **0.0**): Madrid and Amsterdam cubes,
    observation masks, group A (448 columns) and Presto (640 columns).
  - Against the team's older research cache, group A is identical and Presto differs by at most 1.4e-6 (float32 noise).
- **Results.** Madrid spatial CV 0.6415 ± 0.0130, the same value as `models/stage1_info.json`. Amsterdam:
  0.629 / 0.693 / 0.713 / 0.738 / 0.755, avg 0.705 (section 3, full-city table).
- **Stage 1 model.**
  - sha256 of the freshly trained `madrid_lgbm.joblib`: `c20b0f6ca0700de766e27a466624a1e7b662f25a045ae3837e80492edb69fd22`.
  - sha256 of the shipped `models/madrid_lgbm.joblib` (trained with n_jobs = 12, used for the FINAL2 numbers):
    `3320ab80b1ae2faf36eef26d69a8eb806d0cd0a46c08aa9766ee3ec701c7bda5`.
  - The files differ byte-wise because the pickle stores `n_jobs` and LightGBM's thread count changes the last digits of
    some stored floats. Their predicted probabilities on all Amsterdam pixels agree to 2e-15, and the predicted classes
    agree 100 %.
- **Environment.** Python 3.12.3 (Linux x86_64, glibc 2.39). `pip freeze`: einops==0.8.2, joblib==1.6.0,
  lightgbm==4.7.0, matplotlib==3.11.2, numpy==2.5.5, pandas==3.1.1, pyarrow==26.0.1, pyproj==3.8.0,
  scikit-learn==1.9.1, scipy==1.18.1, torch==2.15.0+cpu. Presto: the public `nasaharvest/presto` repo,
  `data/default_model.pt`.
- **Dev verification of the integrated code** (`../final/final2_run.py dev`): same support draws as the challenger
  round, avg 0.7206 vs. 0.7203 for CH/T. The ≤ 0.003 per-n differences come from the Stage 1 rebuild noise described
  above. With the challenger's own Stage 1 output, n = 5 and 25 reproduce CH/T exactly (0.6467, 0.7065).
