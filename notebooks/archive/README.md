# Archive

- `00a_day1_smoke_test.ipynb`: first smoke-test notebook (no saved outputs).
- `00b_midreport_48_windows.ipynb`: the preliminary run on 48 validation windows, **with its Colab outputs**
  (A100, 2 Dec 2026). Its results are in `results/validation/REPORT_VALUES_val48.json`.

Both embed **older versions of `route_lib.py`** than `src/`: no day-block bootstrap, and a `knn_neighbors` that
could pick a sensor as its own neighbour when it had fewer than k reachable neighbours (this could not happen at
k = 4, the only value they used). The 48-window results were superseded by the 285-window validation run.
