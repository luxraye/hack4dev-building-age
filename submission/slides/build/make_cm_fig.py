"""Slide 11 figure: row-normalised confusion matrices of the FINAL model.
Madrid: results/R_madrid_cv.json 'final' (A+C LightGBM, spatial-block CV 5 folds x 2 repeats, out-of-fold).
Amsterdam: results/PRED_cm.json (FINAL2 settings, held-out test half, n=25 random per class, pooled over the same 10 draws
as FINAL2_random_test; mean macro F1 0.671). Writes assets/a_confusion.png (run from submission/slides/build)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/home/claude/hack4dev-building-age/results/"
mad = np.array(json.load(open(R + "R_madrid_cv.json"))["final"]["cm"])
ams = np.array(json.load(open(R + "PRED_cm.json"))["cm_rows"])
CL = [1, 2, 3, 4]
plt.rcParams.update({'font.size': 15, 'axes.titlesize': 17, 'axes.labelsize': 15, 'savefig.dpi': 150, 'savefig.bbox': 'tight'})
fig, ax = plt.subplots(1, 2, figsize=(13, 5.8))
for a, (t, cm) in zip(ax, [("Madrid (spatial-block CV, out-of-fold)", mad),
                           ("Amsterdam test half (n=25/class, 10 draws pooled)", ams)]):
    a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            a.text(j, i, "%.2f" % cm[i, j], ha="center", va="center", fontsize=16, color="white" if cm[i, j] > 0.5 else "black")
    a.set_xticks(range(4)); a.set_yticks(range(4)); a.set_xticklabels(CL); a.set_yticklabels(CL)
    a.set_xlabel("Predicted age class"); a.set_ylabel("True age class"); a.set_title(t, fontsize=14)
fig.suptitle("Final model, row-normalised: errors are mostly to the adjacent class", fontsize=18)
fig.savefig("../assets/a_confusion.png")
