# Written justification (Hack4Dev 2026, Team Madrid)

We treated the task as cross-city transfer, not just classification. Madrid and Amsterdam differ in climate, haze and materials, so raw reflectance does not travel. We describe each 30 m square by its percentile rank among its own city's squares each year, plus summaries of 14 spectral series and embeddings from NASA Harvest's pretrained Presto model, mapped from Landsat bands to its inputs.

A LightGBM trained on Madrid gives each Amsterdam square a first guess (four log-probabilities). A logistic regression, trained on the 5 to 200 labelled Amsterdam squares per class using those log-probabilities and 40 PCA components, corrects the guess. A second LightGBM then teaches itself from confident unlabelled Amsterdam squares. Amsterdam labels are used only for the support set. The organisers' transfer step never used the Madrid model; ours does.

Validation was designed to avoid flattery. Madrid is scored with spatial-block cross-validation, because random splits inflate scores by about 0.035. Amsterdam is split into dev and test halves by neighbourhood; we tuned on dev, ran test once. Comparisons are paired across ten identical label draws. Components stayed only if they gained at least +0.005 with 8 of 10 wins: Presto, self-teaching and a rule for 50 or more labels (+0.0155) stayed; our change-point detector (+0.003) was dropped from the model but explains the vegetation-loss signature of new buildings. Year regression, ordinal models and prior corrections failed.

Held-out Amsterdam half, run once: 0.677 macro F1 on average (baseline 0.593), +0.054 at 25 labels per class; Madrid spatial CV 0.642 against 0.593. Choosing labelled squares by k-means gives 0.688. Errors fall in adjacent eras and industrial sites; a Street View audit found 11 of 15 worst errors were non-residential. Limits: scores use our splits, and the model uses unlabelled target imagery (inductive fallback: 0.650 at 25 labels).

Word count: 297 (limit 300)
