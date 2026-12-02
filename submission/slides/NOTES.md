# Slide notes: final numbers and remaining checks

Deck: `Hack4Dev_Madrid_BuildingAge.pptx` (15 slides, speaker notes on all). Rebuild with `node build/build.js` (run from `submission/slides`). The F1 vs log2(n) figure is `assets/f1_vs_log2n_final.png` (baseline, final with random support, final with representative selection; mean +/- std, Okabe-Ito colours). It is regenerated from `results/R_test_baseline.json`, `FINAL_random_test.json`, `FINAL_repr_test.json`.

## Sources of the numbers (all '*' markers removed)
| Slide | Item | Source |
|---|---|---|
| 1 | Abstract (143 words): 0.677 vs 0.593, +0.084, +0.054 at n=25 | FINAL_random_test, R_test_baseline |
| 6 | Peak rule +0.0155, CI [+0.012, +0.018], 10/10 wins | FINAL_peak_dev (dev half, A+C) |
| 7 | Results table (mean and std) | FINAL_random_test, FINAL_repr_test, R_test_baseline, R_madrid_cv |
| 8 | Figure and fact cards | same |
| 9 | Random vs representative selection, 4n budget | FINAL_random_test vs FINAL_repr_test |
| 10 | Confusion matrices, "~58% Presto gain" | earlier A+B+C run (`E/`), labelled as such on the slide |

## Remaining checks for the team
1. **Paired gain over baseline for the final model is not computed.** R_test_baseline has no per-trial scores, so slide 7 shows differences of means (no CI, no win counts); only the Madrid gain is paired (+0.049, 10/10 folds). `results/R_test_paired.json` and the README sentence "9/10 at n=5, 10/10 elsewhere" refer to the earlier model without the peak rule. Either re-run the paired comparison or keep the wording as is. Do not say "10/10 wins" for the final model.
2. **Slide 10** still uses the earlier A+B+C confusion figure (Madrid 0.645). Regenerate with the final A+C model if time allows; the caption says so.
3. **Slide 6** self-training evidence (-0.004 to -0.014) comes from R_dev_decisions; `submission/README.md` says removal cost 0.010-0.020. Check which is right for A+C and make them agree.
4. **Inductive fallback:** 0.650 at n=25 (test) is quoted on slides 6 and 13; README quotes "about 0.02 lower on dev average". Confirm both come from the same configuration.
5. **Representative selection** uses 4n labels with unbalanced classes; check with the mentors that the organisers allow us to choose the labelled squares. If not, present only the random-support row.
6. Slide 11: audit screenshots show the Google Maps interface; keep the "Imagery: Google" credit. The audit is informal (one analyst).
7. Add team member names on slide 14 if wanted.
8. Rehearse: about 45 s per slide, about 11 min total. Presenters: 1 = slides 1-4, 2 = 5-8, 3 = 9-12 (slide 10, the New York stress test, is presented by presenter 3 right after label selection; about 45 s), 4 = 13-15.
9. Prepare mentor answers (see REPORT.md section 3.3) and an optional New York test (slide 13 promises it as a next step only).
10. Export a PDF copy (`build/Hack4Dev_Madrid_BuildingAge.pdf`, LibreOffice render) as a backup; fonts are Cambria and Calibri.
11. New slide 10 "Stress test: a third city (New York)": presented by presenter 3 (after label selection). Figure `assets/nyc_f1_vs_log2n.png` (from `X/nyc_plot.py`, `results/NYC_*.json`). Caveats are in the speaker notes. Slide numbers after 9 shift by one (older notes above use the 14-slide numbering).
