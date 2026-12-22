# Results

Every file here was written by a notebook run; none was edited by hand, apart from removing the
`=== REPORT VALUES ===` header line from the two test files, which were copied from the notebook output.

| File | Run | Notebook |
|---|---|---|
| `validation/REPORT_VALUES_val48.json`, `table1_val48.csv` | first preliminary run, 48 validation windows (superseded) | `notebooks/archive/00b_midreport_48_windows` |
| `validation/REPORT_VALUES_val285.json` | zero-shot and Route A sweep, 285 validation windows | `01_validation_zeroshot_routeA` |
| `validation/routeB/REPORT_VALUES_routeB_val.json`, `train_info.json` | Route B, 27 adapters, validation; per-run training logs | `02_validation_routeB` |
| `test/REPORT_VALUES_test571.json` | **single test run**: baselines, zero-shot, Route A | `03_test_zeroshot_routeA` |
| `test/routeB/REPORT_VALUES_routeB_test.json` | **single test run**: Route B with the saved weights | `04_test_routeB` |
| `test/equivalence_check.md` | post-hoc equivalence check, computed by `scripts/equivalence_check.py` | - |

**Field guide.** `table1_clipped` is primary (forecasts clipped to 0-70 mph); `table1_raw` is unclipped.
In `comparisons`, `diff` is the mean per-window MAE difference A minus B in mph (negative = A better), `day_ci`
is the 95% bootstrap interval resampling whole days (the one to quote), `window_ci` resamples single windows
(shown only to see how much the day structure matters), and `rel_pct` is `diff` as a percentage of B's MAE.
For Route B, differences are averaged over the three seeds before bootstrapping.

**Known label error.** The `note` field of `test/REPORT_VALUES_test571.json` says "Validation only; test set
untouched". That string was hard-coded in the validation notebook from which notebook 03 was built.
`evaluated_on` is `"test"` and the span is 4-27 June 2012, so this is the test run.

Per-window predictions (`*.npy`, about 3 MB per method) are not in the repository; the notebooks save them to Drive.
