# Analysis plan: Does Chronos-2 still need the road graph? (AI651 D1)

**Authors:** Junaid Tariq (25280044), Daniyal Tayyub (24280023)

**Status:** Completed internal analysis plan and deviations log.

**First recorded in Git:** 22 December 2026 (`83022a1`).

Section 6 records the settings as frozen on 16 December 2026 before test evaluation.
The first Git commit came after evaluation and does not independently verify that timing.
Sections 1–5 retain the original protocol and predictions; section 6 records changes and identifies
the comparisons actually run.

## 1. Fixed protocol (not changed after seeing test results)

- **Data:** METR-LA, 207 sensors, 34,272 five-minute steps (Torch Spatiotemporal). Primary benchmark.
- **Split:** chronological 70/10/20, boundaries at steps 23,990 and 27,417.
- **Windows:** context C = 288 steps, horizon H = 12 steps. Test windows at stride 12 (about 571 windows).
- **Metrics:** masked MAE (primary), RMSE, MAPE at 15, 30 and 60 minutes. Missing readings are excluded from all metrics.
- **Backbone:** `amazon/chronos-2`. Record the package version and model revision in the experiment log.
- **Missing inputs:** causal forward-fill, identical for every method.
- **Test set:** used only for final reporting. All tuning uses the validation set, with the same tuning budget for every method.
- **Seeds:** 5 for trained models (3 minimum if compute-bound). Zero-shot methods are deterministic.
- **Low-data regime:** the first 3, 5, 10, 25 and 100% of the training period. Validation targets come from the last 20% of each prefix.

## 2. Primary questions, predictions and decision rules

| ID | Question | Comparison | Prediction (written before results) | Decision rule |
|---|---|---|---|---|
| C1 | Does restricting group attention to road neighbours beat native all-sensor group attention? | Route A (k = 4) vs all-sensor Chronos-2 | Route A is at most modestly better. All-sensor Chronos-2 is a multivariate group, where learned weighting is expected to help or be neutral (Fore et al.), so a graph gain has to be earned | Claim "graph helps in-context" only if the paired-bootstrap 95% CI of the MAE difference excludes 0 at 2 of 3 horizons AND the relative gain is at least 1% |
| C2 | Does all-sensor group attention beat per-sensor forecasting? | All-sensor vs per-sensor Chronos-2 | All-sensor is better or equal (multivariate group attention helps or is neutral) | Report either way |
| C3 | Is it the graph or the adapter capacity? | GATv2 adapter vs size-matched MLP vs rewired-graph placebo, at 10% and 100% data | GATv2 beats the rewired placebo; the gap to the MLP is small (uncertain) | Claim "the graph matters" only if GATv2 beats BOTH controls with CI excluding 0 at 2 of 3 horizons. If it beats the placebo but not the MLP, conclude "capacity, not graph" |
| C4 | How much data does a trained STGNN need to catch up? | Graph WaveNet vs best adapter across the prefix sizes | The adapter wins at 10% or less; the STGNN catches up by 25 to 100% (uncertain) | Report the smallest prefix where the STGNN's MAE is at or below the adapter's (CIs overlapping counts as a tie), or "no crossover observed" |
| C5 | Does the adapter improve on the zero-shot forecast it starts from? | Route B vs all-sensor zero-shot | Small improvement (uncertain) | CI of the MAE difference excludes 0 |

**Secondary analyses (exploratory, labelled as such):**
- Sensor-degree terciles.
- Weekday rush hours (07:00 to 09:00 and 16:00 to 19:00).
- Congestion windows: last observed speed below the sensor's 20th percentile of training speeds, defined from past data only.
- Missing-sensor robustness (drop 10, 30, 50% of sensors).

## 3. Statistics

- Paired bootstrap over test windows (2000 resamples, seed 0) for the 95% CI of the mean difference in per-window MAE.
- Across seeds, report mean and standard deviation. Do not average away a seed that fails.
- Only the comparisons in section 2 are primary. Everything else is exploratory and is not used to support the main claim.

## 4. What a null result means

If C1 and C3 fail, the finding is: **the road graph adds no measurable information beyond Chronos-2's own cross-series attention at this scale.** It is reported with confidence intervals and the controls. That is a valid and informative outcome.

## 5. Sanity checks before trusting any number

- [ ] Unit tests pass (`python test_route_lib.py`).
- [ ] Historical average is roughly flat across horizons; last-value error grows with horizon.
- [ ] Per-sensor forecast of a sensor alone equals its forecast inside a batch (independence check).
- [ ] The adapter's epoch-0 error equals the zero-shot error (zero-initialised correction).
- [ ] A trained Graph WaveNet is within about 10% of its published METR-LA MAE (about 2.69, 3.07, 3.53 at 15, 30, 60 minutes, quoted from memory: confirm in the paper). If not, debug before comparing.

## 6. Deviations log (add a row for every change after this commit)

| Date | What changed | Why | Before or after seeing test results? | Effect on claims |
|---|---|---|---|---|
| 2026-12-02 | Mid-report results computed on 48 validation windows instead of test windows | Keep the test set unseen until the final run | Before (test set still unused) | None |
| 2026-12-03 | One per-sensor Chronos-2 forecast went below zero (sensor 85, one window, min -20.6 mph). Decide, for all methods alike, whether to clip forecasts to 0-70 mph | Physically impossible values | Before | Decision to be logged here before the test run; effect on MAE at most 0.002 mph |
| 2026-12-03 | Added analysis: vary k = 4, 8, 16, 32 for road vs rewired neighbours (group size vs road geometry) | Suggested by the validation results | After seeing VALIDATION results, before test | **Exploratory**, not a primary comparison |
| 2026-12-03 | Final confidence intervals resample whole days (block bootstrap) instead of single windows | Neighbouring windows are correlated | Before | Intervals become wider and more honest |
| 2026-12-03 | **Decision:** forecasts of every method are clipped to 0-70 mph, on validation and test alike | Zero-shot Chronos-2 produced values down to -275.6 mph; clipping changed no MAE by more than 0.014 mph | Before | Clipped results are primary; raw results are reported alongside |
| 2026-12-03 | Added secondary confirmatory comparisons for the test run: Route A at k = 16 and k = 32 vs all-sensor Chronos-2 and vs their rewired placebos, with the same decision rule as C1. Chosen from the 285-window validation sweep | Validation suggests group size plus a small road-geometry effect | After seeing VALIDATION results, before test | Pre-registered C1 (k = 4) stays primary; k = 16 and 32 are labelled secondary. Edit this row if you choose different k values, but do so before the test run |
| 2026-12-16 | **Route B fixed before training (no tuning):** adapter inputs are the all-sensor zero-shot forecast, the last 12 speeds, their missing fraction, 24-hour context mean and std, and time of day and week, z-scored with training-prefix statistics. Hidden Chronos-2 embeddings are NOT used. Graph: 8 road neighbours + self, Gaussian road weights as edge features; placebo = degree-preserving rewiring with the same weights moved to the new edges; MLP size-matched (within 2% of parameters). d = 64, 2 heads, 2 layers, AdamW lr 1e-3, weight decay 1e-4, batch 16, up to 60 epochs, early stopping (patience 8) on inner validation from the last 20% of each prefix; seeds 0, 1, 2; prefixes 3%, 10%, 100% | A public Chronos-2 embedding function was not confirmed (risk named in the mid report); k = 8 is the smallest k where road beat random on every horizon in the validation sweep | Before training, before test | Route B tests whether a learned use of the graph helps on top of zero-shot forecasts, not on top of hidden states |
| 2026-12-16 | **FROZEN for the single test run.** chronos-forecasting pinned to 3.0.0 (Route B was trained with it; zero-shot validation results were identical under 2.3.2). All settings as logged above; clipping 0-70 mph; 571 test windows at stride 12; day-block bootstrap. Scored on test: C1 Route A k = 4 vs all-sensor; C2 all-sensor vs per-sensor; C3 Route B gat_road vs mlp and vs gat_rewired at 3%, 10%, 100%; C5 gat_road vs zero-shot at 3%, 10%, 100%; secondary: Route A k = 16 and 32 vs all-sensor and vs rewired. C4 (Graph WaveNet break-even) is not run, for lack of time, and is reported as a limitation (edit this if you decide to run it before the test) | Route B validation results were seen before freezing; no setting was changed after seeing them | Before test | The test numbers are the ones the final report's claims rest on |
| 2026-12-16 | Test run 1 printed a stale figure title ("METR-LA validation") and a stale note ("Validation only; test set untouched") copied from the validation notebook. Labels fixed in the notebooks; the figure was redrawn from the reported test numbers | Labelling bug only | After the test run | None: the run used the 571 test windows (4-27 June 2012), as evaluated_on = test confirms |

## 7. Limitations declared up front

- One primary benchmark (METR-LA); PeMS-Bay is secondary and may overlap with Chronos-2's training data (LargeST 2017).
- Five-minute speed data only; one backbone; a limited number of seeds.
- If compute forces a sensor subset or a larger stride, state the exact values in the report.
