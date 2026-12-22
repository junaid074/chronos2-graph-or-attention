# Does Chronos-2 Still Need the Road Graph?

**Explicit spatial priors versus cross-series in-context learning for traffic forecasting (METR-LA)**

Junaid Tariq (25280044) and Daniyal Tayyub (24280023). AI651: Deep Learning for Time, Space, and Graphs, Fall 2026.

Chronos-2 [1] can already share information across sensors through group attention. We test whether the known
road graph of a sensor network still adds information on top of that, keeping Chronos-2 frozen:

- **Route A (no training):** each sensor is forecast together with its *k* nearest road neighbours as one Chronos-2 group, instead of all 207 sensors.
- **Route B (trained):** a small residual adapter (about 28k parameters) corrects the all-sensor zero-shot forecast. Three versions with matched size: GATv2 on the road graph, GATv2 on a degree-preserving **rewired graph (placebo)**, and an **MLP with no graph**.

All settings were fixed on validation data and logged in a pre-registered analysis plan
([`docs/analysis_plan.md`](docs/analysis_plan.md)) before a **single run on the 571 test windows**.
Confidence intervals resample whole days.

## Answer: mostly no

Test set, 571 windows, 4 to 27 June 2012. MAE difference A minus B as a percentage of B; negative means A is better;
`*` means the 95% day-block interval excludes zero.

| Question | 15 min | 30 min | 60 min | Verdict |
|---|---|---|---|---|
| All 207 sensors vs each sensor alone (C2) | -2.8\* | -3.5\* | -4.0\* | Cross-series attention helps, as predicted |
| Route A, 4 road neighbours vs all sensors (C1, primary) | +0.8\* | +1.3\* | +1.1\* | **Negative:** worse at every horizon |
| Route A, 32 road neighbours vs all sensors | +0.1 | +0.0 | -0.5\* | Equivalent within 1% at every horizon |
| Route A, road vs random neighbours (k = 32) | -0.3\* | -0.2\* | -0.4\* | Real but under 1% |
| Route B road-graph adapter vs zero-shot, 100% data (C5) | -1.0\* | -3.9\* | -7.5\* | Training an adapter helps |
| Route B road-graph adapter vs MLP, 10% data (C3) | -0.6\* | -1.7\* | -0.0 | With about 8 days the graph helps at 15 and 30 min (it also beats the placebo there) |
| Route B road-graph adapter vs MLP, 100% data (C3) | -0.4 | +0.7\* | +3.9\* | With 83 days the MLP is better |
| Route B road-graph adapter vs zero-shot, 3% data | +5.2\* | +7.0\* | +5.9\* | With 2.5 days every adapter is worse |

At 60 minutes, a slot-of-week historical average beats every Chronos-2 variant (MAE 4.191 vs 4.251 for the best
adapter and 4.775 zero-shot). Full tables: `python scripts/summarize_results.py`. Verdicts against each
pre-registered decision rule: [`docs/test_results_verdicts.md`](docs/test_results_verdicts.md). Report:
[`report/AI651_D1_Final_Report.pdf`](report/AI651_D1_Final_Report.pdf).

<p align="center"><img src="figures/fig_routeA_ksweep_test.png" width="49%"> <img src="figures/fig_routeB_lowdata_test.png" width="49%"></p>

## Repository layout

```
src/            route_lib.py (data, splits, metrics, graphs, Chronos-2 modes), routeb_lib.py (adapter features, GATv2, MLP, training)
tests/          20 tests, no GPU or network needed
notebooks/      01-02 validation runs, 03-04 the single test run, WITH THE OUTPUTS OF OUR COLAB RUNS
                (each writes its own copy of src/, identical to src/)
  rerun_templates/  the same notebooks without outputs, for re-running
  archive/      the 48-window preliminary run (with outputs) and the first smoke test; older library versions
results/        REPORT_VALUES files written by the notebooks (validation and test), Route B training logs
weights/routeB/ the 27 trained adapters (3 variants x 3 data sizes x 3 seeds), 3.3 MB
scripts/        tables, post-hoc equivalence check and Route A figure, computed from results/ only
figures/        figures used in the report
docs/           pre-registered analysis plan with dated deviations log, test verdicts, proposal, mid-project update
report/         final report (PDF) and LaTeX source
```

## Check the results without a GPU

```bash
pip install numpy pandas matplotlib pytest
pytest tests/                          # 20 tests: splits, leakage, metrics, graphs, Chronos-2 modes (stubbed), Route B features
python scripts/summarize_results.py    # every table in the report, from results/
python scripts/equivalence_check.py    # post-hoc: which differences are smaller than 1% (writes results/test/equivalence_check.md)
python scripts/plot_routeA_ksweep.py   # redraws figures/fig_routeA_ksweep_test.png
```

## Reproduce on Google Colab

The notebooks in `notebooks/` show the outputs of our runs (GPU, timings, tables, figures, REPORT VALUES); open them
on GitHub to see the results without running anything. To re-run, use `notebooks/rerun_templates/`. Each notebook
installs its dependencies, downloads METR-LA from the Torch Spatiotemporal mirror on Hugging Face [2],
and saves to `MyDrive/ai651_d1` on Google Drive. Long runs are chunked and resume after a disconnect.
Set the runtime to an A100 or L4 GPU and use **Runtime -> Run all**.

| Notebook | What it does | Measured time (from our runs) |
|---|---|---|
| `01_validation_zeroshot_routeA` | baselines, zero-shot Chronos-2, Route A k = 4, 8, 16, 32 and placebos on 285 validation windows | 45 min (L4) |
| `02_validation_routeB` | caches zero-shot forecasts, GPU self-test, trains the 27 adapters, scores validation | caching as in 04, plus 10 min training (A100) |
| `03_test_zeroshot_routeA` | the single test run: baselines, zero-shot, Route A k = 4, 16, 32 | 78 min (A100) |
| `04_test_routeB` | loads the 27 saved adapters and scores the test set; it refuses to retrain | about 17 min caching (L4) |

**To reproduce the test numbers without retraining**, copy `weights/routeB/*.pt` to
`MyDrive/ai651_d1/routeB/weights/` and run notebook 04. Expect small floating-point differences across GPUs
(the zero-shot independence check was exactly 0 on an A100 and 7.6e-6 mph on an L4).

Software used: `chronos-forecasting` 3.0.0 (pinned in notebooks 02-04), torch 2.14.1+cu130, numpy 2.4.6.
Zero-shot validation numbers were identical under `chronos-forecasting` 2.3.2.

## Protocol in brief

- **Data:** METR-LA [3], 207 loop detectors, 5-minute speeds, 1 March to 27 June 2012 (34,272 steps, 8.11% missing). We do not redistribute the data; the notebooks download it.
- **Split:** chronological 70/10/20. Context 288 steps (24 h), horizon 12 steps (60 min), scored at 15, 30, 60 min. Windows every 12 steps: 285 validation, 571 test.
- **Missing data:** forward-filled from the past for model input only; masked out of every metric.
- **Clipping:** forecasts of every method clipped to 0-70 mph (zero-shot Chronos-2 produced values down to -275.6 mph on validation).
- **Low-data prefixes for Route B:** first 3% (2.5 days), 10% (8.3 days), 100% (83 days) of the training period; inner validation from the last 20% of each prefix. A 1% prefix is shorter than one 300-step window and yields no samples.
- **Statistics:** paired per-window MAE differences, 95% bootstrap intervals resampling whole calendar days (2,000 resamples).

## Known issues

- `results/test/REPORT_VALUES_test571.json` contains the note "Validation only; test set untouched", a string hard-coded in the validation notebook that test notebook 03 inherited. Its `evaluated_on: "test"`, the 571 windows and the June dates show it is the test run. The label is fixed in the notebooks and logged in the analysis plan.
- The figure printed by test run 03 had the same stale "validation" title; `scripts/plot_routeA_ksweep.py` redraws it from the saved test numbers.
- At k = 16 two sensors, and at k = 32 ten sensors, have fewer reachable road neighbours than k; their remaining slots hold unreachable sensors.
- The analysis plan was kept as a dated log; the deviations table records when each decision was made relative to the test run.

## Limitations

One dataset and one backbone; no trained STGNN baseline (Graph WaveNet was not run); Route B corrects forecasts and
does not read Chronos-2 hidden states; adapter settings were fixed, not tuned; one rewired placebo graph per setting;
intervals rest on 24 test days.

## LLM usage

We used Claude (Anthropic) throughout: for searching and summarising related work (we then checked the cited papers),
drafting the code, tests and notebooks, and drafting the reports. We ran every experiment ourselves on Google Colab,
and every number here comes from the saved result files in `results/`. The research question, the decision to
pre-register, and the final claims are ours.

## References

1. A. F. Ansari et al. Chronos-2: From univariate to universal forecasting. arXiv:2510.15821, 2025.
2. Torch Spatiotemporal processed datasets: https://huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets
3. Y. Li, R. Yu, C. Shahabi, Y. Liu. Diffusion convolutional recurrent neural network: Data-driven traffic forecasting. ICLR 2018.
4. S. Brody, U. Alon, E. Yahav. How attentive are graph attention networks? ICLR 2022.
5. S. Maslov, K. Sneppen. Specificity and stability in topology of protein networks. Science 296, 2002.

Full reference list: [`report/AI651_D1_Final_Report.pdf`](report/AI651_D1_Final_Report.pdf).

## License

Code: MIT (see `LICENSE`). METR-LA and Chronos-2 are subject to their own licences.
