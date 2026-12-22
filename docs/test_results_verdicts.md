# Test-set verdicts: Does Chronos-2 still need the road graph? (AI651 D1)

METR-LA **test** split: 571 windows, 4-27 June 2012, 24 days. Settings frozen and logged before this run (analysis plan, 16 Dec).
Forecasts clipped to 0-70 mph for every method. Intervals are 95% day-block bootstrap. "A - B" in MAE (mph); negative = A better.
Percentages are relative to B. A star (*) means the interval excludes zero.

## Table A: all methods (MAE / RMSE in mph)

| Method | MAE 15 | MAE 30 | MAE 60 | RMSE 60 |
|---|---|---|---|---|
| Historical average (slot of week) | 4.223 | 4.147 | **4.191** | **7.838** |
| Last value | 3.494 | 4.170 | 5.412 | 10.408 |
| Chronos-2 per sensor | 3.105 | 3.775 | 4.973 | 9.972 |
| Chronos-2 all-sensor | 3.018 | 3.641 | 4.775 | 9.580 |
| Route A, k = 4 road | 3.042 | 3.688 | 4.829 | 9.672 |
| Route A, k = 32 road | 3.021 | 3.643 | 4.751 | 9.477 |
| Route B MLP, 100% (mean of 3 seeds) | 2.998 | **3.475** | 4.251 | 8.202 |
| Route B GATv2 road, 100% (mean of 3 seeds) | **2.987** | 3.498 | 4.415 | 8.434 |

## Verdicts on the pre-registered comparisons

| ID | Comparison | 15 min | 30 min | 60 min | Rule | Verdict |
|---|---|---|---|---|---|---|
| C2 | All-sensor - per-sensor | -2.8%* | -3.5%* | -4.0%* | report | **Prediction confirmed**: group attention over all sensors helps |
| C1 (primary) | Route A k = 4 - all-sensor | +0.8%* | +1.3%* | +1.1%* | CI < 0 at 2 of 3 and gain >= 1% | **Negative**: four road neighbours are worse than all sensors |
| C1b | Route A k = 16 - all-sensor | +0.2% | +0.3% | -0.3% | same | Not met: no difference |
| C1c | Route A k = 32 - all-sensor | +0.1% | +0.0% | -0.5%* | same | Not met: one horizon, below 1% |
| C5 | Route B GATv2 road - zero-shot, 100% | -1.0%* | -3.9%* | -7.5%* | CI < 0 | **Met**: training an adapter helps with full data |
| C5 | same, 10% | +0.6%* | -2.4%* | -5.6%* | CI < 0 | Met at 30 and 60 min; slightly worse at 15 min |
| C5 | same, 3% | +5.2%* | +7.0%* | +5.9%* | CI < 0 | **Fails**: with 2.5 days of data the adapter is worse than zero-shot |
| C3 | GATv2 road vs MLP and vs rewired, 3% | MLP -2.2%*, rewired +0.4%* | -4.4%*, -0.9%* | -4.9%*, -2.1%* | beats BOTH at 2 of 3 | Met (but every adapter loses to zero-shot here) |
| C3 | same, 10% | MLP -0.6%*, rewired -0.7%* | -1.7%*, -0.6%* | 0.0%, +0.7%* | beats BOTH at 2 of 3 | **Met**: the road graph helps a low-data adapter at 15 and 30 min |
| C3 | same, 100% | MLP -0.4%, rewired -1.5%* | +0.7%*, -0.3% | +3.9%*, +0.8%* | beats BOTH at 2 of 3 | **Not met**: with full data the no-graph MLP is better at 30 and 60 min |
| C4 | Graph WaveNet break-even | not run | | | | Limitation (logged before the test run) |

Road vs random neighbours inside Route A (secondary): k = 4: -0.7%*, -0.4%*, +0.1%; k = 16: -0.5%*, -0.3%*, -0.3%; k = 32: -0.3%*, -0.2%*, -0.4%*.
The road graph is consistently a little better than a random graph of the same size, but by 0.2-0.7%, smaller than the ~1% seen on validation.

## Answer to the research question
**Mostly no.** Chronos-2's attention over all 207 sensors already captures nearly everything the road graph offers at inference time:
restricting it to four road neighbours hurts, and larger road neighbourhoods only tie it. The graph is worth something in one place:
a small trained adapter with about 8 days of data (10%), where the road graph beats both a same-size network without a graph and a
rewired placebo at 15 and 30 minutes. With the full 83-day training period that advantage disappears and a plain MLP adapter is best.

## Findings the report must state plainly
1. **At 60 minutes, the slot-of-week historical average beats every Chronos-2 method on test**, including the trained adapters
   (MAE 4.191 vs 4.251 for the best adapter and 4.775 zero-shot; RMSE 7.838 vs 8.202). A 24-hour context does not see weekly patterns.
2. **Zero-shot Chronos-2 sometimes collapses** (values far below zero). Clipping changed no test MAE by more than 0.005 mph, but it lowered
   per-sensor RMSE at 60 minutes from 10.028 to 9.972.
3. **Validation to test:** every direction replicated except two: at 100% the GATv2-vs-MLP tie on validation became an MLP win on test,
   and the 10% adapter's 15-minute tie became a small loss. The test period is harder overall (zero-shot 60-minute MAE 4.775 vs 4.071).
4. **Reproducibility check:** zero-shot all-sensor gave identical test numbers in both test runs (A100 and L4).

## Not claimed
No new architecture. No claim that the graph "helps" Chronos-2 in general. Route A's sweep and the k = 16/32 comparisons are secondary.
Graph WaveNet was not run, so the break-even question against a trained spatiotemporal GNN is open.
