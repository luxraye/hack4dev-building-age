# Building age from 40 years of Landsat: Madrid → Amsterdam transfer (Hack4Dev 2026, team "Madrid")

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
python stage2_amsterdam.py --n 25 --seed 42                  # one adaptation, prints macro F1 on the unlabelled rest
python stage2_amsterdam.py --n 25 --selection representative # we choose which 4n pixels to label (k-means)
python stage2_amsterdam.py --n 25 --inductive                # fallback that uses no unlabelled Amsterdam pixels
python verify_presto.py            # checks the Presto code reproduces the team's cached embeddings
```

In Python:

```python
from stage2_amsterdam import adapt, predict
r = adapt(25, seed=42, selection='random', transductive=True)   # r['f1'], r['pred'], r['query_idx'], r['support_idx']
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

Features are cached in `H4D_CACHE`. Peak RAM is under 10 GB.

**Trained Stage 1 model.** On the hub it is at `/home/participant-f1/.h4d/submission/models/madrid_lgbm.joblib`, together with `city_scalers.npz` (per-city feature mean and std) and `stage1_info.json`. It is not in git because of its size. `python stage1_madrid.py` rebuilds it deterministically.

**Tested versions.** Python 3.12.3, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, torch 2.15.0+cpu, einops 0.8.2, pyproj 3.8.0, pyarrow 26.0.1, joblib 1.6.0, matplotlib 3.11.2.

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
7. **Optional: choosing which pixels to label (`selection='representative'`).**
   - Instead of random pixels, we cluster Amsterdam into 4n groups (k-means on the Stage 2 representation) and label the pixel at the centre of each group.
   - The budget is the same, 4n labels, but the classes are no longer exactly balanced.

**Transductive vs. inductive.**
- **Transductive (default).** Stage 2 uses the *unlabelled* features of all Amsterdam pixels for the per-city z-score, the PCA and the pseudo-labels. It never uses their labels. This matches the real use case: all imagery of a new city is available, and only labels are scarce.
- **Inductive (`transductive=False`).** Standardisation and PCA come from the labelled pixels only, percentile ranks are taken against Madrid, and there is no self-training. Use this when only the labelled pixels can be touched. On our dev half it scores about 0.02 lower on average (0.670 vs. 0.691).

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
  - Killed: bias calibration, EM prior correction, ordinal models.
- **Results.** Final configuration, Amsterdam **test half**, 10 trials per *n*, mean ± std of macro F1:

| | Madrid (spatial CV) | n=5 | n=25 | n=50 | n=100 | n=200 | Avg |
|---|---|---|---|---|---|---|---|
| **Ours, random labels (organisers' protocol)** | 0.642 ± 0.014 | 0.574 ± 0.032 | 0.652 ± 0.016 | 0.695 ± 0.012 | 0.722 ± 0.006 | 0.739 ± 0.004 | **0.677** |
| Ours, representative labels (4n, k-means) | 0.642 ± 0.014 | 0.596 ± 0.036 | 0.652 ± 0.007 | 0.701 ± 0.010 | 0.734 ± 0.004 | 0.758 ± 0.002 | **0.688** |
| Organiser-style baseline (same draws) | 0.593 ± 0.012 | 0.545 | 0.598 | 0.602 | 0.609 | 0.609 | 0.593 |

On the same support draws, the frozen model *before* the peak rule was added beats the baseline in 9/10 trials at n = 5 and in 10/10 at every other n (see `results/R_test_paired.json`). The peak rule only changes n ≥ 50, where it improved the dev half in 10/10 paired draws. Self-training: removing it from the final A+C model cost 0.011–0.020 at every n on the dev half (`results/R_dev_decisions.json`, "AC: noST").

- **Full-city run.** `python run_all.py` uses the whole of Amsterdam, as the organisers will. It gives:

| | Madrid (spatial CV, 5 folds) | n=5 | n=25 | n=50 | n=100 | n=200 | Avg |
|---|---|---|---|---|---|---|---|
| Ours, all Amsterdam, random labels | 0.641 ± 0.013 | 0.607 ± 0.018 | 0.668 ± 0.009 | 0.695 ± 0.009 | 0.722 ± 0.006 | 0.736 ± 0.004 | 0.686 |
| Organisers' published baseline | – | 0.544 | 0.599 | 0.608 | 0.613 | 0.615 | 0.596 |

These full-city numbers are slightly optimistic, because the hyper-parameters were chosen on half of these pixels. The test-half table above is the honest estimate.

**Known limits.**
- Most remaining errors are class 1 ↔ 2 confusions (pre-1945/60 vs. post-war to 1984). Construction before 1984 left no trace in the Landsat record.
- Labels are area-weighted mean years, so mixed-age pixels near class boundaries are inherently ambiguous.

## 4. Files

| File | Purpose |
|---|---|
| `features.py` | Data cube from the organiser parquet files, group-A features, Presto embeddings, per-city z-score, dev/test split |
| `stage1_madrid.py` | Trains and saves the Madrid LightGBM (+ spatial CV with `--cv`) |
| `stage2_amsterdam.py` | `adapt(n, seed, selection, transductive, pool)` and `predict(...)`; CLI |
| `run_all.py` | End-to-end run → `outputs/results_*.md/json`, `outputs/f1_vs_log2n_*.png` |
| `smoke.sh`, `smoke.log`, `full_run.log`, `outputs/`, `models/stage1_info.json` | The hub smoke test and full run (logs and result tables) |
| `verify_presto.py` | Re-embeds 300 random pixels per city and compares with the cached embeddings (max abs diff ≈ 1e-6) |
