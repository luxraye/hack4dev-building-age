# Written justification (Hack4Dev 2026, Team Madrid)

We treated the task as cross-city transfer, not just classification. Landsat series differ between Madrid and Amsterdam in climate, haze and materials, so raw reflectance does not travel. We describe each 30 m square by its percentile rank among its own city's squares each year, plus summaries of 14 spectral series and embeddings from NASA Harvest's pretrained Presto model, mapped from Landsat bands to its inputs.

A LightGBM trained on Madrid gives each Amsterdam square a first guess (four log-probabilities). A logistic regression, trained on the 5 to 200 labelled Amsterdam squares per class using those log-probabilities and 40 PCA components, corrects the guess. A second LightGBM then teaches itself from confident unlabelled Amsterdam squares. Amsterdam labels are used only for the support set. The organisers' transfer step never used the Madrid model; ours does.

Validation was designed to avoid flattery. Madrid is scored with spatial-block cross-validation, because random splits inflate scores by about 0.035. Amsterdam is split into dev and test halves by neighbourhood; we tuned on dev and ran test once. Every comparison is paired across ten identical label draws with bootstrap intervals. Components stayed only if they gained at least +0.005 with 8 of 10 wins: Presto and self-teaching stayed; our physics-based change-point detector (+0.003) was dropped from the model but explains errors and the vegetation-loss signature of new buildings. Year regression, ordinal models and prior corrections failed.

Held-out results: +0.075 macro F1 over the baseline on average, +0.054 at 25 labels per class (10/10 wins). Errors fall in adjacent eras and industrial sites; a Street View audit found 11 of 15 worst errors were non-residential. Limits: scores use our splits, and the model needs unlabelled target imagery (inductive fallback costs 0.017).

Word count: 285 (limit 300)
