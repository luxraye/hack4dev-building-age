# Hack4Dev 2026: Building Age Classification

Team repo for the Hack4Dev Data Science Hackathon (University of Botswana, 1–4 Dec 2026).

**The task:** classify the construction-age class (1–4) of 30 m Landsat pixels from their 1984–2024 spectral time series. The model is trained on **Madrid** and then adapted to **Amsterdam** using only 5 / 25 / 50 / 100 / 200 labelled pixels per class. The score is macro F1.

| Class | Madrid | Amsterdam |
|---|---|---|
| 1 | before 1960 | before 1945 |
| 2 | 1960–1984 | 1945–1984 |
| 3 | 1984–2004 | 1984–2004 |
| 4 | 2004–2024 | 2004–2024 |

## Layout

| Path | What |
|---|---|
| `common.py` | Shared data loader and evaluation harness. Every experiment is scored with it. |
| `A/` | Track A: city-invariant features and Madrid→Amsterdam transfer |
| `B/` | Track B: construction-event (change-point) features |
| `C/` | Track C: Presto pretrained foundation-model embeddings |
| `results/` | One JSON per experiment (Madrid CV + Amsterdam few-shot scores) |
| `leaderboard.py` | Prints a ranked table of `results/` |

## Evaluation protocol (`common.py`)

- **Madrid:** 5-fold **spatial-block** CV. Whole ~1 km blocks (33×33 pixels) are held out, so neighbouring near-duplicate pixels cannot leak between train and test. Random-pixel CV inflates macro F1 by about 0.035.
- **Amsterdam few-shot:** for each n ∈ {5, 25, 50, 100, 200}, run 10 trials. Each trial samples n labelled pixels per class as the support set, adapts, and scores macro F1 on all the remaining pixels. Seed 42.
- Unlabelled Amsterdam pixels may be used for per-city standardisation. This is transductive: in a new city all the imagery is available, only the labels are scarce.

## Data

Not included in the repo; the datasets belong to the organisers. On the hackathon JupyterHub they are at `~/Building_Age_Classification/data/{madrid_train,amsterdam_data}.parquet`. `common.load_city()` builds a gap-filled (N, 42 years, 6 bands) cube and caches it under `team/cache/`.

To run on the JupyterHub:

```python
import sys; sys.path.insert(0, '/home/participant-f1/team')
from common import *
```
