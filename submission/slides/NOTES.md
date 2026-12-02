# Slide notes: numbers to refresh and presenter split

Deck: `Hack4Dev_Madrid_BuildingAge.pptx` (14 slides, speaker notes on all). Rebuild with `node build/build.js` after editing numbers in `build/build.js`.

## Numbers marked '*' (may change after the final run)
| Slide | Item | Current value | Source |
|---|---|---|---|
| 7 | Peak-rule footnote | about +0.022 at n=200 | P_final_test.json (re-confirmation pending) |
| 8 | Peak-rule card | +0.022* | same |
| 9 | Smart selection: +0.017, +0.015 avg, 2x steadier (0.007 vs 0.017), 121 vs 234 labels, bar values 0.652 / 0.635 / 0.521 | S_repr_a, S_rand_bal_a, S_uncdiv_a, S_repr_b, S_rand_unif_b (pipeline group A, not the frozen A+C model) |
| 10 | Confusion matrices (Amsterdam n=25) and "~58% Presto gain" | E/e2_results.json, E/figs/a_confusion.png (earlier A+B+C run) |

## Consistency issues to resolve
- The peak-rule file (P_final_test.json) uses groups ABC (includes blip features), while the frozen model is A+C. Its n=5/25 values (0.580/0.659) differ from R_test_final (0.574/0.652). Do not mix them in one table. Slides cite only the +0.022 gain.
- E/figs/f_f1_vs_samples.png was produced from the older ABC run (0.580, 0.659, 0.685, 0.706, 0.717; baseline 0.546, 0.600...). It does not match the frozen table. Slide 8 uses a regenerated plot (`assets/f1_vs_samples_frozen.png`) from R_test_final.json and R_test_baseline.json. If the final model changes, regenerate it.
- Slide 7 Ams-avg column shows the mean only; no std of the average is stored. Paired CI for the average is shown instead.
- Slide 6 evidence numbers are dev-half paired averages from R_dev_decisions.json (fixed). "0.49" for year regression comes from the progress report.
- Slide 10: "82% of Madrid errors within 10 years of a boundary" while 75% of Madrid squares lie within 10 years, stated on the slide for honesty.
- Audit photos (slide 11) contain the Google Maps interface; credit "Imagery: Google" is on the slide. The tank-farm screenshot shows personal Maps history and was deliberately not used.
- Team member names are not in the deck; add them on slide 14 if wanted.

## Suggested presenters (4), about 45 s per slide, about 11 min total
1. Presenter 1: slides 1-4 (title/abstract, problem, data, approach)
2. Presenter 2: slides 5-8 (validation, decisions, results table, F1 plot)
3. Presenter 3: slides 9-11 (label selection, error analysis, Street View audit)
4. Presenter 4: slides 12-14 (physics, limitations and next steps, thanks)
