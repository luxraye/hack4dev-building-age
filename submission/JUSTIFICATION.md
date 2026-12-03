# Written justification (Hack4Dev 2026, Team Madrid)

We treated the task as cross-city transfer, not just classification. Madrid and Amsterdam differ in climate, haze and materials, so raw reflectance does not travel. We describe each 30 m square by its percentile rank among its own city's squares each year, plus summaries of 14 spectral series and embeddings from NASA Harvest's pretrained Presto model.

A LightGBM trained on Madrid gives each Amsterdam square a first guess (four log-probabilities). A logistic regression, trained on the 5 to 200 labelled Amsterdam squares per class using those log-probabilities and 40 PCA components, corrects it. A second LightGBM then teaches itself from confident unlabelled squares, and a final neighbour smoothing blends each square's scores with its 5x5 neighbourhood (predictions only, never labels).

Validation was designed to avoid flattery. Madrid uses spatial-block cross-validation, because random splits inflate scores by about 0.036. Amsterdam is split into dev and test halves by neighbourhood; we tuned on dev and ran test once. Comparisons are paired across ten identical label draws. A component stayed only with a gain of at least +0.005 and 8 of 10 wins: Presto, self-teaching, a rule for 50 or more labels and smoothing (+0.021, 10/10) stayed. A late challenger round (TabPFN, metric learning, XGBoost, CatBoost, ExtraTrees, ensembles) found nothing better.

Held-out Amsterdam half, run once, random labels as in the organisers' protocol: 0.692 macro F1 on average against 0.593 for the baseline (+0.099; +0.073 at 25 labels per class); Madrid spatial CV 0.642 against 0.593. Choosing squares by k-means, if allowed, gives 0.707. Errors fall in adjacent eras and industrial sites. Limits: scores use our splits, and without the transductive steps (unlabelled Amsterdam imagery) the score drops about 0.02.

Word count: 277 (limit 300)
