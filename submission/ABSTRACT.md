# Abstract (Hack4Dev 2026, Group Scyther)

Many fast-growing cities, Gaborone among them, lack reliable records of when buildings were built. We classify building age from 40 years of free Landsat imagery, learning in Madrid and adapting to Amsterdam with 5 to 200 labelled squares per class. Each 30 m square is described by its percentile rank within its own city plus embeddings from NASA Harvest's pretrained Presto model. A Madrid LightGBM gives a first guess; a corrector learned from the Amsterdam labels fixes it, the model teaches itself from confident unlabelled squares, and smoothing over neighbouring squares removes speckle. On a held-out Amsterdam half, run once with random labels, it reaches 0.692 macro F1 on average against 0.593 for the organisers' baseline (+0.099; +0.073 at 25 labels per class). Errors cluster at era boundaries and industrial sites.

Word count: 131 (limit 150)
