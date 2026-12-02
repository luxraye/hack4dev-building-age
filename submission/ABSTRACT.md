# Abstract (Hack4Dev 2026, Team Madrid)

Many fast-growing cities, Gaborone among them, lack reliable records of when buildings were built. We classify building age from 40 years of free Landsat imagery, learning in Madrid and adapting to Amsterdam with only 5 to 200 labelled squares per class. Each 30 m square is described by its percentile rank within its own city, which cancels climate and sensor differences, plus embeddings from NASA Harvest's pretrained Presto model. A LightGBM trained on Madrid gives a first guess; a small corrector learned from the Amsterdam labels fixes it, and the model then teaches itself from confident unlabelled squares. On a held-out Amsterdam half, run once, it reaches 0.677 macro F1 on average against 0.593 for the organisers' baseline (+0.084; +0.054 at 25 labels per class). A construction-event detector explains the physics: new buildings strip vegetation. Errors cluster at era boundaries and industrial sites.

Word count: 143 (limit 150)
