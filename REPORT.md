# Hack4Dev 2026: Building Age Classification
## Challenge brief and progress report

*Status as of Wednesday 2 December 2026, night (Day 2 of 4); Parts 1-3 written at 18:40, final results added below. Team "Madrid", University of Botswana.*

---

## Part 1: The challenge

### 1.1 Context

The **Hack4Dev Data Science Hackathon Programme (Regional Hackathons 2026)** runs from 1 to 4 December 2026 at the University of Botswana (UB Unipod). Its partners are Hack4Dev, DARA (Development in Africa with Radio Astronomy) and UB. Student teams have four days to build and present a machine-learning model that estimates **building age from satellite data**.

Why it matters: urban planning, disaster-risk models, energy-efficiency policy and infrastructure management all need to know when buildings were built. Many cities, particularly fast-growing ones, have incomplete or out-of-date building registers. Satellite imagery is free and global. If age can be inferred from it, a city with poor records could map its building stock cheaply.

### 1.2 The data

The data is not photographs. It is **numbers derived from NASA/USGS Landsat satellites**:

- Each city is divided into **30 m × 30 m squares (pixels)**. Only squares with at least 15% building coverage are included.
- For each square there is one summer reading per year from **1984 to 2024**. Each reading has **6 spectral bands**: Blue, Green, Red, Near-infrared (NIR), and two Short-wave-infrared bands (SWIR1, SWIR2). That gives about 40 years × 6 "colours" per square.
- The label is the area-weighted mean construction year of the buildings in the square, binned into **4 age classes**:

| Class | Madrid | Amsterdam |
|---|---|---|
| 1 | before 1960 | before 1945 |
| 2 | 1960–1984 | 1945–1984 |
| 3 | 1984–2004 | 1984–2004 |
| 4 | 2004–2024 | 2004–2024 |

The class 1/2 boundary marks a historic construction shift in each city: Franco-era mass concrete housing in Madrid, and post-war reconstruction in Amsterdam.

| City | Squares | Class 1 | Class 2 | Class 3 | Class 4 |
|---|---|---|---|---|---|
| Madrid (training city) | 76,263 | 13,794 | 27,152 | 18,672 | 16,645 |
| Amsterdam (transfer city) | 25,992 | 7,568 | 8,802 | 6,745 | 2,877 |

### 1.3 The actual task: learn in one city, adapt to another

This is a **cross-city transfer** problem, not just a classification problem:

1. **Stage 1:** train a model on **Madrid**, which has plenty of labelled data.
2. **Stage 2:** adapt it to **Amsterdam** using only **5, 25, 50, 100 or 200 labelled squares per class**. That gives five Amsterdam models.
3. The organisers score everything on **hidden test sets** from both cities.

The underlying goal is a model that could be deployed in any city (the brief names Tokyo, São Paulo and Nairobi; Gaborone is an obvious local example) with minimal local labelling. Madrid and Amsterdam differ a lot in climate, materials (concrete and stucco vs. brick) and density, so a model that only memorises Madrid will fail in Amsterdam.

**Metric: macro F1.** This is the F1 score averaged equally over the 4 classes, so the rare classes count as much as the common ones. 0.25 is roughly chance level and 1.0 is perfect.

### 1.4 Deliverables

1. The trained Stage 1 (Madrid) model.
2. Runnable training code that adapts it to Amsterdam, parameterised by the number of labels per class (`n`), with a fixed random seed.
3. A PowerPoint presentation: a 150-word abstract on slide 1, design decisions, what worked and what didn't, a results table (Madrid plus 5 Amsterdam scores, with error bars), and a plot of F1 vs. log₂(sample size).
4. A written justification of at most 300 words.

### 1.5 Prizes (a team can win several)

| Prize | Scored on |
|---|---|
| Best average F1 | Mean over the five Amsterdam models |
| Best peak F1 | Best single Amsterdam model (in practice, n = 200) |
| **Best low-data F1** | **Amsterdam with 25 labels per class.** The brief calls this the hardest prize. |
| Best originality | Abstract and presentation, judged qualitatively |

Judging dimensions: model performance and validation rigour, feature engineering and methodology, error analysis and practicality, and teamwork and presentation.

### 1.6 What the organisers provided

Four starter notebooks: introduction, data reading, preprocessing (58–60 summary features per square) and modelling (a Random Forest). They also provided a working JupyterHub with 16 CPU cores, 122 GB RAM and no GPU.

---

## Part 2: What we have done

### 2.1 Infrastructure

- **Working environment:** the organisers' JupyterHub. We installed LightGBM, XGBoost, PyTorch (CPU) and Hugging Face tools.
- **Shared data cube:** a clean, gap-filled array of 42 years × 6 bands for every square in both cities. Class counts match the organisers' exactly.
- **Shared evaluation harness (`common.py`):** every experiment is scored with the same code, and results go to a leaderboard folder.
- **GitHub:** a private repository, `luxraye/hack4dev-building-age`, holds all code and results. The organisers' data is not included.
- **Parallel workflow:** experiments run as independent server-side jobs, several in parallel.

### 2.2 Honest evaluation: a key design decision

The organisers' notebook tests the Madrid model on **randomly chosen squares**. Neighbouring squares look almost identical, so random testing lets the model "peek": a test square's neighbour is usually in the training set.

- **Our fix:** **spatial-block cross-validation.** We hold out whole ~1 km neighbourhoods at a time.
- **Measured effect:** random testing inflates the Madrid score by about **0.035** (0.629 vs. 0.594 for the same model).
- **For Amsterdam:** method settings were developed while looking at Amsterdam scores, so we split Amsterdam into two halves by neighbourhood. One half ("dev") is used for tuning. The other half ("test") is used only for reporting. Comparing the two showed our early tuning had flattered results by about **0.01**. All headline numbers below are from the held-out half.

### 2.3 Step 1: reproduce the baseline

We re-ran the organisers' Random Forest pipeline and reproduced their Amsterdam numbers almost exactly (25 labels: 0.600 vs. their 0.599).

Reading their code revealed something important: **the organisers' "transfer" step does not use the Madrid model at all.** It assigns each Amsterdam square to the nearest average of the few Amsterdam examples. Nothing learned in Madrid carries over to Amsterdam, which left a clear opening.

### 2.4 Step 2: three parallel research tracks

**Track A: city-proof features and a real transfer.**
- Each square is described by its **percentile rank among its own city's squares each year** (e.g. "brighter than 80% of Amsterdam in 1995"), not by raw reflectance. This cancels city-wide differences in brightness, climate and atmosphere.
- It also adds 14 spectral series (6 bands, 5 standard indices, brightness, two band ratios) summarised over time: mean, variability, early/mid/late periods, trend and largest step. That gives 448 features.
- **Transfer:** the Madrid model gives a first guess for every Amsterdam square. A small model trained on the Amsterdam examples then learns to correct those guesses. Finally, the model **teaches itself** from the Amsterdam squares it is most confident about. It never sees their true labels.
- With *zero* Amsterdam labels, the score rose from **0.34** (organiser model applied directly) to **0.53**.

**Track B: construction-event ("blip") detector.**
- **Physics:** buildings built after 1984 show a step change in their 40-year satellite record at construction time. For every square and every possible year, the detector tests whether a "before/after" split explains the data better than a flat line, giving 119 features: break year, confidence, size and direction of change.
- **It works and it transfers:** for post-1984 buildings it estimates the construction year to within about **4.2 years in Madrid and 3.0 years in Amsterdam**, even though it was never tuned on Amsterdam.
- **Finding:** older areas get steadily **greener** over 40 years (street trees and courtyards mature), while new-build squares show a sharp **loss of vegetation** at construction. This is a simple, explainable age fingerprint.
- **Limit:** it cannot see construction before 1984, so it cannot separate classes 1 and 2.

**Track C: foundation model (Presto).**
- **Presto** is a small transformer (~0.4M parameters) from NASA Harvest, pretrained on millions of global satellite pixel time series. We ran it on CPU (about 5 minutes for all 102,000 squares) to turn each square into a learned "fingerprint" (640 numbers).
- We adapted it to our data. It was pretrained on Sentinel-2 monthly data, so we mapped our Landsat bands onto its inputs, masked the bands we lack, and fed it 10-year windows.
- On its own it is no better than the organisers' features. Combined with ours, it adds a consistent gain (see below).

**Ideas that did not work** (kept for the presentation):
- Predicting a single construction year and then binning it was much worse (0.49 average).
- Prototype matching on richer features gave no gain.
- Transductive clustering of Amsterdam scored 0.53 to 0.61.
- Presto embeddings with prototype matching were worse than the baseline.

### 2.5 Step 3: the combined model

**Final pipeline:** A features + B blip features + C Presto fingerprints, each standardised within its own city → LightGBM trained on Madrid → Amsterdam adaptation (Madrid first guess + Amsterdam correction + self-training).

**Results (Madrid: spatial CV; Amsterdam: held-out half, 10 random draws per budget):**

| Model | Madrid | Ams n=5 | **n=25** | n=50 | n=100 | n=200 | **Ams average** |
|---|---|---|---|---|---|---|---|
| Organiser baseline | 0.594 ± 0.011 | 0.546 | 0.600 | 0.608 | 0.614 | 0.618 | 0.597 |
| Track A only | 0.634 | 0.578 | 0.643 | 0.670 | 0.684 | 0.699 | 0.655 |
| A + B | 0.639 | 0.581 | 0.644 | 0.669 | 0.685 | 0.702 | 0.656 |
| **A + B + C (current best)** | **0.645** | **0.580** | **0.659** | **0.685** | **0.706** | **0.717** | **0.669** |
| *Gain vs. baseline* | *+0.051* | *+0.034* | *+0.059* | *+0.077* | *+0.092* | *+0.099* | *+0.072* |

**Robustness check:** an honest tuning sweep on the dev half (6 settings) moved the scores by less than 0.007, so the method is not fragile and the default settings were kept.

### 2.6 Where the model still struggles

- **Madrid:** confusion is mostly between neighbouring eras. About a third of class 1 (pre-1960) is predicted as class 2 (1960–84), and class 3 leaks into classes 2 and 4.
- **Amsterdam:** class 2 (1945–84) is the weakest, often predicted as class 1.
- Both problems sit at the pre-1984 boundary, where no construction event is visible in the satellite record. This is a physical limit of the data, not just of the model.

---

## Part 3: Status and next steps

### 3.1 Five-step plan

| # | Step | Status |
|---|---|---|
| 1 | Honest baseline | Done |
| 2 | City-proof features | Done (gate passed: +0.06 at n=25) |
| 3 | Better model and real transfer | Done (configuration frozen) |
| 4 | Error analysis and polish | Done (confusion matrices, Street View audit, label selection, peak rule) |
| 5 | Package, freeze and present | Package done (`submission/`); slides drafted with final numbers. Remaining: rehearsal, mentor answers, optional NYC test |

### 3.2 Was running at 18:40 (now finished, see Part 4)

- **Error analysis:** confusion matrices, error maps, errors vs. distance to class boundaries, feature importance, and the required F1 vs. log₂(n) chart, as slide-ready figures.
- **Peak push:** settings that change with the number of labels, to raise the n = 100/200 scores (the peak prize).
- **Smart label selection:** the mentors indicated we may choose which Amsterdam squares to label. We are testing explainable strategies (representative clusters, model uncertainty, spatial spread, rounds) against random choice, with 10 repeats each.

### 3.3 Open questions for the mentors

1. Who chooses the labelled Amsterdam squares: us (a selection strategy) or a random sample?
2. Is the budget 25 per class, or 100 in total?
3. For final scoring, will the organisers run our code with their own sample, or evaluate the model we adapted?

### 3.4 Prize strategy

| Priority | Prize | Approach |
|---|---|---|
| 1 | **Originality** (cheapest win) | Honest validation, a physics-based blip detector with the greenness fingerprint, "Madrid guesses, Amsterdam corrects", and a repurposed NASA foundation model |
| 2 | **Average** | The current model already beats the baseline by +0.07 |
| 3 | **Peak** | Settings that depend on the number of labels (running) |
| 4 | **Low-data (n = 25)** | The hardest prize. Smart label selection (running) and better handling of class 2 |

### 3.5 Caveats an assessor should know

- **Not directly comparable to the organisers' scores:** all our numbers use our own held-out splits. The official scores will come from the organisers' hidden test sets.
- **Transductive (but realistic):** the Amsterdam adaptation uses the *unlabelled* features of all Amsterdam squares (for standardisation, PCA and self-training), but never their labels. This mirrors reality, where all the imagery of a new city is available and only the labels are scarce.
- **Labels are noisy:** each square's label is the area-weighted mean year of all buildings in it, so mixed-age squares near class boundaries are inherently ambiguous.

---

## Part 4: Final results (Day 2 night)

### 4.1 Frozen configuration

Feature groups A + C (blip features B dropped). Madrid LightGBM (Stage 1). Amsterdam: logistic regression (C = 0.2) on the four Madrid log-probabilities plus 40 PCA components, then self-training (LightGBM on confident unlabelled squares, support weighted x5, 50/50 log blend). Peak rule for n >= 50: the self-training LightGBM sees all features and uses only the top 20% of pseudo-labels. Transductive (unlabelled Amsterdam features are used, never their labels).

### 4.2 Final table

Madrid: spatial-block CV, 5 folds x 2. Amsterdam: held-out half, run once, 10 trials per n, mean ± std of macro F1 (`results/FINAL_random_test.json`, `FINAL_repr_test.json`, `R_test_baseline.json`, `R_madrid_cv.json`).

| Model | Madrid | n=5 | n=25 | n=50 | n=100 | n=200 | Ams avg |
|---|---|---|---|---|---|---|---|
| Organiser-style baseline | 0.593 ± 0.012 | 0.545 ± 0.027 | 0.598 ± 0.015 | 0.602 ± 0.007 | 0.609 ± 0.006 | 0.609 ± 0.005 | 0.593 |
| **Final, random support (organisers' protocol)** | **0.642 ± 0.014** | 0.574 ± 0.032 | 0.652 ± 0.016 | 0.695 ± 0.012 | 0.722 ± 0.006 | 0.739 ± 0.004 | **0.677** |
| Final + representative selection (4n labels) | 0.642 ± 0.014 | 0.596 ± 0.036 | 0.652 ± 0.007 | 0.701 ± 0.010 | 0.734 ± 0.004 | 0.758 ± 0.002 | **0.688** |
| *Gain, random support* | *+0.049* | *+0.029* | *+0.054* | *+0.093* | *+0.113* | *+0.130* | *+0.084* |

- The Madrid gain is paired over folds (CI [+0.046, +0.052], 10/10 wins). Amsterdam gains are differences of means; per-trial baseline scores were not stored, so no paired interval is reported for the final model. The earlier paired file (`R_test_paired.json`) refers to the model before the peak rule.
- Fallback (inductive, no unlabelled Amsterdam features): 0.650 at n=25.
- Whole-city run by `submission/run_all.py` (hyper-parameters chosen on half of these pixels, so slightly optimistic): Ams 0.607 / 0.668 / 0.695 / 0.722 / 0.736, avg 0.686 (`submission/outputs/results_random_all.md`).

### 4.3 Decisions (pre-registered kill rule: gain >= +0.005 on the dev-half average and >= 8/10 paired wins)

| Component | Outcome |
|---|---|
| Presto features (C) | Kept: +0.0057 over A alone, 8/10 wins |
| Blip / change-point features (B) | Dropped: +0.002 to +0.003, below threshold. Kept for the physics explanation and error analysis |
| Ordinal model, class-bias calibration, EM prior correction | Dropped: no gain or worse |
| Year regression then binning | Dropped (0.49 average) |
| Self-training | Essential: removing it costs 0.010 to 0.020 (A+C, see `submission/README.md`) |
| Peak rule (n >= 50) | Kept, confirmed on A+C on dev: +0.0155 averaged over n = 50/100/200 (+0.0145, +0.0152, +0.0169), CI [+0.012, +0.018], 10/10 wins on the average (`FINAL_peak_dev.json`) |
| Representative label selection | Kept as an option: k-means with k = 4n on the Stage 2 representation, label the square nearest each centre. Average 0.688 vs 0.677, equal at n=25, +0.020 at n=200, lower variance (std 0.007 vs 0.016 at n=25). No class was missing in any trial. Only usable if the organisers let us choose the labelled squares |

### 4.4 Street View audit (`audit/audit_table.md`)

Informal visual audit (one analyst, Google satellite and Street View, no ground truth): 15 confident errors (true class 2, predicted 1/3/4 with confidence > 0.99) and 10 correct class-2 squares.

- 11 of the 15 errors are non-residential (oil-tank farms, warehouses and depots, schools, offices); the signal of these sites means something other than building age. Suggested fix: a land-use mask.
- 1 is a mixed-age block, 1 a school with renovation and new surroundings, 1 a probable label error (Prinsengracht canal houses recorded as 1949; the model was right), and 1 a genuine model error on clear 1945-84 gallery flats.
- Correct squares are mostly typical 1945-84 brick housing; 3 of 10 are non-residential or park edges, right by luck.
- Photos are used on the slides with an "Imagery: Google" credit.

### 4.5 Submission package (`submission/`, see `submission/README.md`)

- `features.py`, `stage1_madrid.py`, `stage2_amsterdam.py` (`adapt`, `predict`, CLI with `--selection representative` and `--inductive`), `run_all.py` (features, Madrid CV, Stage 1, Stage 2, table and plot), `verify_presto.py`, smoke and full-run logs, `outputs/`, `models/stage1_info.json`.
- Seeds fixed (42; trial t uses 42 + t). Full run about 11 min on 16 cores, no GPU, under 10 GB RAM.
- `ABSTRACT.md` (143 words, limit 150), `JUSTIFICATION.md` (297 words, limit 300), `slides/Hack4Dev_Madrid_BuildingAge.pptx` (14 slides, with speaker notes) and its build script.
- The trained Madrid model (`madrid_lgbm.joblib`) is on the hub and not in git; `stage1_madrid.py` rebuilds it deterministically.

### 4.5b New York stress test (`results/NYC_*.json`, `X/nyc_*.py`)

We built a third city ourselves: 122 summer Landsat scenes (1984-2024, Planetary Computer) plus official NYC building footprints (366k with construction year), giving 136k 30 m squares in Brooklyn, Queens and lower Manhattan, 67% pre-1945. The frozen Madrid model and the same few-shot protocol (10 trials per n) were applied unchanged. Macro F1: baseline 0.283 vs ours 0.349 at n=25; at n=200 0.300 vs 0.426 (random) / 0.472 (representative); averages 0.283 vs 0.363 / 0.391; zero-shot 0.138. A supervised NYC model with all labels (3-fold spatial-block CV) reaches 0.569, so 200 labels per class recover about 83% of it. The gap to the baseline grows with n, as in Amsterdam; absolute scores are lower because NYC is harder. Caveats: Roy 2016 sensor harmonisation may differ from the organisers' processing; NYC construction years are often rounded or imputed; footprints are current only (demolished buildings missing). Figure: `X/nyc_f1_vs_log2n.png`; slide 10.

### 4.6 Remaining

Rehearsal (about 11 min, 4 presenters); answers to the mentor questions in 3.3 (who selects the labelled squares, the budget definition, how our code will be scored); optional test on New York; open checks listed in `submission/slides/NOTES.md`.

## Part 5: Day 3 challenger round & final model

### 5.1 Final model
Feature groups A + C, Madrid LightGBM, Amsterdam logistic regression (C = 0.2) on [Madrid log-probabilities + 40 PCA components], self-training, peak rule for n >= 50, and **neighbour smoothing**: each pixel's final scores are blended 50/50 with the mean of its 5x5 neighbourhood's predicted scores (spatial low-pass filter, Markov-random-field intuition). It acts on predictions only, never on labels. On dev it gained +0.021 (CI [+0.020, +0.022]), 10/10 paired wins (`CH/T/CH_T_dev_summary.json`, `results/FINAL2_dev_verify_paired.json`). A clean run from the raw data reproduces identical features, takes about 20 min, Python 3.12.3.

### 5.2 Final table (`FINAL2_random_test.json`, `FINAL2_repr_test.json`, `R_test_baseline.json`)
Headline = organisers' protocol, random n labels per class (the organisers indicated random sampling). Held-out Amsterdam half, run once, 10 trials.

| Model | Madrid | n=5 | n=25 | n=50 | n=100 | n=200 | Ams avg |
|---|---|---|---|---|---|---|---|
| Organiser baseline | 0.593 ± 0.012 | 0.545 | 0.598 | 0.602 | 0.609 | 0.609 | 0.593 |
| **Final, random support** | **0.642 ± 0.014** | 0.588 ± 0.038 | 0.671 ± 0.019 | 0.710 ± 0.011 | 0.739 ± 0.008 | 0.755 ± 0.005 | **0.692** |
| Optional: representative selection (we choose which squares to label, 4n labels) | 0.642 | 0.643 ± 0.015 | 0.671 ± 0.006 | 0.705 ± 0.009 | 0.747 ± 0.006 | 0.767 ± 0.004 | 0.707 |
| *Gain, random support* | *+0.049* | *+0.043* | *+0.073* | *+0.108* | *+0.130* | *+0.146* | *+0.099* |

Gains are differences of means (no per-trial baseline scores). Paired test-half comparison of the final model against the pre-smoothing model: +0.016 on average, 10/10 wins (`FINAL2_test_paired.json`). Without the transductive steps (no unlabelled Amsterdam data) the score is about 0.02 lower; the older figure of -0.017 was measured before smoothing and no new number was computed.

### 5.3 Challenger round (dev half, paired, kill rule: gain >= +0.005 and >= 8/10 wins)
| Challenger | Result | Verdict |
|---|---|---|
| TabPFN | alone -0.037 (0/10 wins); inside self-training -0.017; as 1/3 blend add-on +0.003 | Killed |
| Metric learning (SupCon, triplet; suggested by the organisers) | best -0.012; Madrid kNN on the embedding 0.62 | Killed |
| XGBoost | +0.0003 Amsterdam, +0.0025 Madrid (CV .6448 vs .6423) | Killed |
| CatBoost | 0.000 | Killed |
| ExtraTrees | -0.005 | Killed |
| 3-model ensemble | +0.003 | Killed |
| Neighbour smoothing | +0.021, 10/10 | **Kept** |

The simple LightGBM stack stays. Smoothing was the only idea that passed.

### 5.4 Validation: folds x repeats (`CH/CV/CV_ANALYSIS.md`, `cv_folds_repeats.png`)
Organisers' random forest on Madrid. Repeats do not change the expected F1, only the precision (SE falls from about 0.002 to 0.0007). More folds are slightly higher (about +0.005 from 3 to 10 folds). Random CV is inflated by about 0.036 compared with spatial-block CV at every setting (0.037, 0.036, 0.037 for 3, 5, 10 folds). Spatial CV is noisier per fit. We therefore report spatial 5x2 for Madrid.

### 5.5 Deck and documents
Deck rebuilt to 16 slides (new slide 6 "Validation choices matter", approach slide with step 6 smoothing, slide 7 with the challenger outcomes, new results table and figure). `submission/ABSTRACT.md` (131 words) and `submission/JUSTIFICATION.md` (277 words) updated; `submission/slides/NOTES.md` holds the sources and the presenter split. Parts 4.2 and 4.5 above describe the earlier (pre-smoothing) freeze and are superseded by this part.

---

*Code, results and this report: GitHub `luxraye/hack4dev-building-age` (private).*
