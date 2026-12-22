"""route_lib.py: core utilities for the AI651 D1 project
("Does Chronos-2 still need the road graph?").

Everything above the 'Chronos wrappers' section is plain numpy/pandas and is unit-tested
(test_route_lib.py). The Chronos wrappers need a GPU and the chronos-forecasting package.

Conventions
-----------
x        : (T, N) float array, time-major, raw speeds. Missing readings are marked by `mask` (False = missing).
x_filled : x after a CAUSAL forward-fill (used as model input only, never for scoring).
A window with target start t0 has context x[t0-C : t0] and target x[t0 : t0+H].
"""
import os
import time
import numpy as np

C_DEFAULT = 288          # context length: 24 h at 5-min resolution
H_DEFAULT = 12           # forecast horizon: 60 min
HORIZONS = (3, 6, 12)    # 15, 30, 60 min (1-indexed steps)


# ----------------------------------------------------------------------------- splits & windows
def chrono_split(T, train=0.7, val=0.1):
    """Chronological 70/10/20 split. Returns (train_end, val_end); test is [val_end, T)."""
    return int(T * train), int(T * (train + val))


def make_test_t0(val_end, T, H, stride):
    """Target-start indices for test windows (all targets lie inside the test period)."""
    return np.arange(val_end, T - H + 1, stride)


def lowdata_windows(train_end, frac, C, H, stride=1, val_frac=0.2):
    """Windows for the low-data regime: the FIRST `frac` of the training period only.

    Validation targets come from the last `val_frac` of the prefix; training targets end before
    that point, so train and validation targets never overlap. Contexts may reach back in time.
    Returns (train_t0, val_t0). Empty arrays mean the prefix is too short for even one window.
    """
    L = int(frac * train_end)
    val_start = int(L * (1 - val_frac))
    train_t0 = np.arange(C, val_start - H + 1, stride)
    val_t0 = np.arange(max(val_start, C), L - H + 1, stride)
    return train_t0, val_t0


# ----------------------------------------------------------------------------- missing data
def ffill_causal(x, mask, fill_value):
    """Forward-fill missing readings using ONLY past values (no leakage).
    Leading missing values are set to `fill_value` (per-sensor, e.g. the training-period mean)."""
    x = np.where(mask, x, np.nan).astype(np.float64)
    T, N = x.shape
    first = np.isnan(x[0])
    x[0, first] = fill_value[first]
    for t in range(1, T):
        nan = np.isnan(x[t])
        if nan.any():
            x[t, nan] = x[t - 1, nan]
    return x.astype(np.float32)


def train_mean(x, mask, train_end):
    m = mask[:train_end]
    s = (x[:train_end] * m).sum(0)
    c = np.maximum(m.sum(0), 1)
    return s / c


# ----------------------------------------------------------------------------- targets & metrics
def gather_targets(x, mask, t0s, H):
    """Ground truth and validity mask for each window: both (W, N, H)."""
    idx = np.asarray(t0s)[:, None] + np.arange(H)[None, :]          # (W, H)
    y = x[idx].transpose(0, 2, 1)                                      # (W, N, H)
    m = mask[idx].transpose(0, 2, 1)
    return y, m


def masked_metrics(y_true, y_pred, mask, horizons=HORIZONS, eps=1e-3):
    """Masked MAE / RMSE / MAPE(%) per horizon. Missing readings (mask False) are excluded from ALL
    three metrics; MAPE additionally ignores targets with |y| <= eps."""
    out = {}
    for h in horizons:
        yt, yp, m = y_true[..., h - 1], y_pred[..., h - 1], mask[..., h - 1]
        m = m & np.isfinite(yp)
        d = (yt - yp)[m]
        mape_m = m & (np.abs(yt) > eps)
        out[h] = dict(
            mae=float(np.abs(d).mean()),
            rmse=float(np.sqrt((d ** 2).mean())),
            mape=float((np.abs(yt - yp)[mape_m] / np.abs(yt[mape_m])).mean() * 100),
            n=int(m.sum()),
        )
    return out


def per_window_mae(y_true, y_pred, mask, h=None):
    """MAE per window, averaged over sensors and either all horizon steps (h=None) or only step h
    (1-indexed, e.g. h=12 for 60 min). This is the input to paired bootstrap CIs."""
    if h is not None:
        y_true, y_pred, mask = y_true[..., h - 1:h], y_pred[..., h - 1:h], mask[..., h - 1:h]
    m = mask & np.isfinite(y_pred)
    err = np.where(m, np.abs(y_true - y_pred), 0.0)
    return err.sum(axis=(1, 2)) / np.maximum(m.sum(axis=(1, 2)), 1)


def bootstrap_ci(values, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of the mean over windows (use on paired differences for comparisons)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def block_bootstrap_ci(values, groups, n_boot=2000, seed=0, alpha=0.05):
    """Bootstrap CI of the mean that resamples whole GROUPS (e.g. calendar days) with replacement.
    Use it when neighbouring windows are correlated; it gives wider, more honest intervals."""
    rng = np.random.default_rng(seed)
    v, g = np.asarray(values), np.asarray(groups)
    ug = np.unique(g)
    members = [v[g == u] for u in ug]
    means = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(ug), len(ug))
        means[i] = np.concatenate([members[j] for j in pick]).mean()
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def unreachable_slots(dist, nbrs):
    """Number of sensors whose chosen neighbours include an unreachable (infinite-distance) one."""
    d = _clean_dist(dist)
    d = np.minimum(d, d.T)
    return int(np.isinf(np.take_along_axis(d, nbrs, 1)).any(axis=1).sum())


# ----------------------------------------------------------------------------- naive baselines
def last_value_forecast(x_filled, t0s, H):
    last = x_filled[np.asarray(t0s) - 1]                     # (W, N)
    return np.repeat(last[:, :, None], H, axis=2)             # (W, N, H)


def slot_of_week(index, step_min=5):
    import pandas as pd
    idx = pd.DatetimeIndex(index)
    per_day = 1440 // step_min
    return (idx.dayofweek * per_day + (idx.hour * 60 + idx.minute) // step_min).to_numpy()


def fit_historical_average(x, mask, slots, train_end, n_slots=2016):
    """Mean speed per (sensor, slot-of-week) over the training period, ignoring missing readings."""
    N = x.shape[1]
    ha = np.zeros((n_slots, N))
    overall = train_mean(x, mask, train_end)
    for n in range(N):
        w = mask[:train_end, n].astype(float)
        s = np.bincount(slots[:train_end], weights=x[:train_end, n] * w, minlength=n_slots)
        c = np.bincount(slots[:train_end], weights=w, minlength=n_slots)
        ha[:, n] = np.where(c > 0, s / np.maximum(c, 1), overall[n])
    return ha


def historical_average_forecast(ha, slots, t0s, H):
    idx = np.asarray(t0s)[:, None] + np.arange(H)[None, :]
    return ha[slots[idx]].transpose(0, 2, 1)                  # (W, N, H)


# ----------------------------------------------------------------------------- graphs
def _clean_dist(dist):
    d = np.asarray(dist, dtype=float).copy()
    d[~np.isfinite(d)] = np.inf
    return d


def gaussian_kernel_adj(dist, thr=0.1):
    """DCRNN-style weighted adjacency: exp(-(d/sigma)^2), sigma = std of finite distances, cut below thr."""
    d = _clean_dist(dist)
    sigma = d[np.isfinite(d)].std()
    w = np.exp(-(d / sigma) ** 2)
    w[w < thr] = 0.0
    return w


def knn_neighbors(dist, k):
    """(N, k) indices of each sensor's k nearest road-network neighbours (symmetrised distance)."""
    d = _clean_dist(dist)
    d = np.minimum(d, d.T)
    key = np.where(np.isfinite(d), d, 1e30)      # unreachable sensors sort after every reachable one ...
    np.fill_diagonal(key, 2e30)                  # ... and the sensor itself sorts last, so it is never its own neighbour
    nbrs = np.argsort(key, axis=1, kind="stable")[:, :k]
    np.fill_diagonal(d, np.inf)
    n_bad = int(np.isinf(np.take_along_axis(d, nbrs, 1)).sum())
    if n_bad:
        print(f"WARNING: {n_bad} neighbour slots have infinite distance (unreachable); inspect the graph.")
    return nbrs


def rewire_knn(nbrs, n_swaps=None, seed=0):
    """Degree-preserving directed rewiring (double-edge swaps): the PLACEBO graph. Every node keeps its
    out-degree and in-degree; no self-loops, no duplicate edges; the road geometry is destroyed."""
    rng = np.random.default_rng(seed)
    N, k = nbrs.shape
    edges = [(i, int(j)) for i in range(N) for j in nbrs[i]]
    eset = set(edges)
    n_swaps = n_swaps or 10 * len(edges)
    for _ in range(n_swaps):
        a, b = rng.integers(len(edges), size=2)
        (u, v), (x_, y) = edges[a], edges[b]
        if u == x_ or v == y or u == y or x_ == v:
            continue
        if (u, y) in eset or (x_, v) in eset:
            continue
        eset.remove((u, v)); eset.remove((x_, y)); eset.add((u, y)); eset.add((x_, v))
        edges[a], edges[b] = (u, y), (x_, v)
    out = [[] for _ in range(N)]
    for i, j in edges:
        out[i].append(j)
    return np.array(out)


# ----------------------------------------------------------------------------- Chronos wrappers (GPU)
def _to_np(t):
    return t.detach().cpu().float().numpy() if hasattr(t, "detach") else np.asarray(t)


def _median_index(pipeline, n_q):
    qs = getattr(pipeline, "quantiles", None)
    if qs is not None:
        qs = np.asarray(_to_np(qs), dtype=float)
        if len(qs) == n_q:
            return int(np.argmin(np.abs(qs - 0.5)))
    return n_q // 2


def chronos_median(pipeline, inputs, H):
    """Run pipeline.predict and return a list of (V, H) median forecasts, one per input item.
    Handles (V, Q, H) and (V, H, Q) layouts; the smoke test prints the real layout once."""
    out = pipeline.predict(inputs, prediction_length=H)
    res = []
    for t in out:
        a = _to_np(t)
        if a.ndim == 2:
            a = a[None]
        if a.shape[-1] != H and a.shape[-2] == H:
            a = np.swapaxes(a, -1, -2)
        q = _median_index(pipeline, a.shape[1])
        res.append(a[:, q, :])
    return res


def forecast_windows(pipeline, ctx, H, mode, nbrs=None):
    """ctx: (B, N, C) float32. Returns (B, N, H) median forecasts.
      per_sensor : every sensor is an independent univariate item (no cross-series attention)
      all_sensor : one multivariate item per window with all N sensors as the group (native group attention)
      ego        : Route A. For sensor i, group = [i] + its k neighbours (duplicated ego-groups, since groups
                   are disjoint); only row 0 (the centre sensor) is kept
    """
    B, N, C = ctx.shape
    if mode == "per_sensor":
        inputs = [{"target": ctx[b, i]} for b in range(B) for i in range(N)]
        res = chronos_median(pipeline, inputs, H)
        return np.stack([r[0] for r in res]).reshape(B, N, H)
    if mode == "all_sensor":
        inputs = [{"target": ctx[b]} for b in range(B)]
        return np.stack(chronos_median(pipeline, inputs, H))
    if mode == "ego":
        assert nbrs is not None
        inputs = [{"target": ctx[b][[i, *nbrs[i]]]} for b in range(B) for i in range(N)]
        res = chronos_median(pipeline, inputs, H)
        return np.stack([r[0] for r in res]).reshape(B, N, H)
    raise ValueError(mode)


def n_series(mode, B, N, k=0):
    return B * N * (k + 1 if mode == "ego" else 1)


def run_chunked(pipeline, x_filled, t0s, C, H, mode, out_dir, tag, bs=4, nbrs=None, verbose=True):
    """Forecast every window, saving one .npy per chunk so a Colab disconnect loses at most one chunk.
    Re-running the same call resumes from the existing files. Returns (W, N, H)."""
    os.makedirs(out_dir, exist_ok=True)
    parts, t_start = [], time.time()
    n_done_series = 0
    for j, s in enumerate(range(0, len(t0s), bs)):
        f = os.path.join(out_dir, f"{tag}_{j:05d}.npy")
        if os.path.exists(f):
            parts.append(np.load(f))
            continue
        idx = t0s[s:s + bs]
        ctx = np.stack([x_filled[t - C:t].T for t in idx]).astype(np.float32)   # (B, N, C)
        pred = forecast_windows(pipeline, ctx, H, mode, nbrs).astype(np.float32)
        np.save(f, pred)
        parts.append(pred)
        n_done_series += n_series(mode, len(idx), ctx.shape[1], 0 if nbrs is None else nbrs.shape[1])
        if verbose and (j % 10 == 0):
            el = time.time() - t_start
            print(f"[{tag}] chunk {j}  windows {min(s + bs, len(t0s))}/{len(t0s)}  "
                  f"{n_done_series / max(el, 1e-9):.0f} series/s", flush=True)
    return np.concatenate(parts)


def speed_test(pipeline, x_filled, t0s, C, H, mode, B=2, nbrs=None):
    """Time one small batch; returns series/s (series = items fed to the model)."""
    import torch
    idx = t0s[:B]
    ctx = np.stack([x_filled[t - C:t].T for t in idx]).astype(np.float32)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time()
    out = forecast_windows(pipeline, ctx, H, mode, nbrs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    el = time.time() - t
    return n_series(mode, B, ctx.shape[1], 0 if nbrs is None else nbrs.shape[1]) / el, out


# ----------------------------------------------------------------------------- data loading (Colab)
def build_dist(sensor_ids, edges):
    """Road-distance matrix from an edge table with columns from, to, cost (DCRNN format).
    Pairs not listed are unreachable (inf). Sensor IDs are matched as strings."""
    ids = [str(s).strip() for s in sensor_ids]
    pos = {s: i for i, s in enumerate(ids)}
    d = np.full((len(ids), len(ids)), np.inf, dtype=np.float32)
    f = edges.iloc[:, 0].astype(str).str.strip().to_numpy()
    t = edges.iloc[:, 1].astype(str).str.strip().to_numpy()
    c = edges.iloc[:, 2].to_numpy(dtype=np.float32)
    for a, b, w in zip(f, t, c):
        if a in pos and b in pos:
            d[pos[a], pos[b]] = w
    return d


def load_metrla_raw(root="/content/metr_la"):
    """Load METR-LA from the raw files mirrored at huggingface.co/datasets/TorchSpatiotemporal/ProcessedDatasets
    (traffic/metr_la.zip: metr_la.h5, distances_la.csv, sensor_ids_la.txt). Does NOT need tsl installed.
    Missing readings are coded as 0 in METR-LA, so mask = value != 0."""
    import glob, zipfile
    import pandas as pd
    from huggingface_hub import hf_hub_download
    z = hf_hub_download("TorchSpatiotemporal/ProcessedDatasets", "traffic/metr_la.zip", repo_type="dataset")
    os.makedirs(root, exist_ok=True)
    zipfile.ZipFile(z).extractall(root)
    find = lambda name: sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
    h5, dcsv, idtxt = find("metr_la.h5"), find("distances_la.csv"), find("sensor_ids_la.txt")
    if not (h5 and dcsv and idtxt):
        raise FileNotFoundError(f"expected files not found under {root}: {os.listdir(root)}")
    df = pd.read_hdf(h5[0])
    ids = open(idtxt[0]).read().replace("\n", ",").split(",")
    ids = [s for s in (i.strip() for i in ids) if s]
    cols = [str(c).strip() for c in df.columns]
    if cols != ids:
        raise RuntimeError("sensor order in metr_la.h5 differs from sensor_ids_la.txt; paste this error.")
    x = df.to_numpy(dtype=np.float32)
    mask = np.isfinite(x) & (x != 0)
    dist = build_dist(ids, pd.read_csv(dcsv[0]))
    index = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.date_range("2012-03-01", periods=len(df), freq="5min")
    assert x.shape == (34272, 207), f"unexpected shape {x.shape}"
    miss = 1 - mask.mean()
    assert 0.07 < miss < 0.09, f"missing fraction {miss:.4f}, tsl docs say 0.0811"
    return x, mask, dist, index


def env_info():
    """Versions and GPU, for the reproducibility line of the report."""
    info = {}
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception as e:
        info["torch"] = f"unavailable ({e})"
    try:
        from importlib.metadata import version
        info["chronos-forecasting"] = version("chronos-forecasting")
    except Exception as e:
        info["chronos-forecasting"] = f"unknown ({e})"
    info["numpy"] = np.__version__
    return info


def load_metrla(root="/content/tsl_data"):
    """Load METR-LA through Torch Spatiotemporal. Returns x (T,N), mask (T,N) True=observed, dist (N,N), index.
    Verified expectations (tsl docs): 34272 steps, 207 sensors, 8.11% missing."""
    from tsl.datasets import MetrLA
    ds = MetrLA(root=root)
    df = ds.dataframe()
    x = np.asarray(df.values, dtype=np.float32).reshape(len(df), -1)
    mask = getattr(ds, "mask", None)
    if mask is None:
        raise RuntimeError("tsl dataset has no .mask; paste this error to your assistant.")
    mask = np.asarray(mask).reshape(x.shape).astype(bool)
    dist = np.asarray(getattr(ds, "dist"), dtype=np.float32)
    assert x.shape == (34272, 207), f"unexpected shape {x.shape}"
    miss = 1 - mask.mean()
    assert 0.07 < miss < 0.09, f"missing fraction {miss:.4f}, docs say 0.0811"
    return x, mask, dist, df.index
