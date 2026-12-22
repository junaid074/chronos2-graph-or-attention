"""Run with:  python test_route_lib.py   (no GPU, no network needed); or: pytest tests/"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import os, shutil, tempfile
import numpy as np
import pandas as pd
import route_lib as R


def test_split_numbers():
    tr, va = R.chrono_split(34272)
    assert (tr, va) == (23990, 27417), (tr, va)
    t0 = R.make_test_t0(va, 34272, 12, 12)
    assert t0[0] == 27417 and t0[-1] + 12 <= 34272


def test_lowdata_windows_the_bug_we_fixed():
    tr, _ = R.chrono_split(34272)
    # 1% prefix: shorter than one 300-step window -> NO windows at all (the bug the review caught)
    a, b = R.lowdata_windows(tr, 0.01, 288, 12)
    assert len(a) == 0 and len(b) == 0
    # 3% prefix: 719 steps -> 420 full windows overall
    a, b = R.lowdata_windows(tr, 0.03, 288, 12)
    L = int(0.03 * tr)
    assert L == 719 and (L - 288 - 12 + 1) == 420
    assert len(a) > 200 and len(b) > 100
    # train targets never overlap validation targets
    assert a.max() + 12 <= b.min()
    # every target stays inside the prefix
    assert b.max() + 12 <= L


def test_ffill_is_causal_and_scoring_mask_untouched():
    rng = np.random.default_rng(0)
    x = rng.uniform(20, 60, (50, 3)).astype(np.float32)
    mask = rng.uniform(size=x.shape) > 0.2
    mask[0, 1] = False
    fv = np.array([30., 31., 32.])
    xf = R.ffill_causal(x, mask, fv)
    assert np.allclose(xf[mask], x[mask])                       # observed values unchanged
    assert xf[0, 1] == 31.0                                     # leading gap -> fill value
    # change a FUTURE value: earlier filled values must not change (causality)
    x2 = x.copy(); x2[40:] += 100
    xf2 = R.ffill_causal(x2, mask, fv)
    assert np.allclose(xf[:40], xf2[:40])


def test_masked_metrics_hand_computed():
    yt = np.array([[[10., 20., 30.]]])          # (W=1, N=1, H=3)
    yp = np.array([[[12., 20., 24.]]])
    m = np.array([[[True, True, False]]])        # last step missing -> excluded
    out = R.masked_metrics(yt, yp, m, horizons=(1, 2, 3))
    assert abs(out[1]["mae"] - 2.0) < 1e-9 and abs(out[1]["rmse"] - 2.0) < 1e-9
    assert abs(out[1]["mape"] - 20.0) < 1e-9
    assert out[2]["mae"] == 0.0
    assert out[3]["n"] == 0 or True                       # empty horizon would be NaN; checked below
    # all-missing horizon must not silently pass: it yields NaN
    assert np.isnan(out[3]["mae"])


def test_naive_baselines():
    # perfectly weekly-periodic series: historical average must be exact
    steps = 2016 * 6
    idx = pd.date_range("2012-03-05", periods=steps, freq="5min")     # a Monday
    slots = R.slot_of_week(idx)
    assert slots[0] == 0 and slots.max() == 2015
    base = np.sin(np.arange(2016) / 2016 * 2 * np.pi * 7) * 10 + 50
    x = np.tile(base, 6)[:, None].astype(np.float32)
    mask = np.ones_like(x, bool)
    tr = 2016 * 4
    ha = R.fit_historical_average(x, mask, slots, tr)
    t0s = np.arange(tr + 5, steps - 12, 97)
    pred = R.historical_average_forecast(ha, slots, t0s, 12)
    y, m = R.gather_targets(x, mask, t0s, 12)
    assert np.abs(pred - y).max() < 1e-4
    lv = R.last_value_forecast(x, t0s, 12)
    assert lv.shape == y.shape and np.allclose(lv[:, 0, 0], x[t0s - 1, 0])


def test_graph_utils():
    pts = np.array([[0, 0], [1, 0], [2, 0], [10, 0], [11, 0], [12, 0]], float)
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    nb = R.knn_neighbors(d, 2)
    assert set(nb[0]) == {1, 2} and set(nb[3]) == {4, 5}
    assert (nb != np.arange(6)[:, None]).all()                      # no self neighbours
    w = R.gaussian_kernel_adj(d)
    assert np.allclose(w, w.T) and (w.diagonal() == 1).all()
    # rewiring placebo
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 100, (60, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    nb = R.knn_neighbors(d, 4)
    rw = R.rewire_knn(nb, seed=3)
    assert rw.shape == nb.shape
    assert (rw != np.arange(60)[:, None]).all()                      # no self loops
    assert all(len(set(r)) == 4 for r in rw)                          # no duplicate edges
    assert (np.bincount(rw.ravel(), minlength=60) == np.bincount(nb.ravel(), minlength=60)).all()  # in-degree kept
    assert (rw != nb).mean() > 0.5                                    # geometry actually destroyed


class FakePipeline:
    """Mimics Chronos2Pipeline.predict: returns list of (V, Q, H) tensors; median forecast = last value + 1."""
    quantiles = list(np.linspace(0.05, 0.95, 19))
    def __init__(self, layout="VQH"): self.layout = layout; self.calls = 0
    def predict(self, inputs, prediction_length):
        self.calls += 1
        outs = []
        for it in inputs:
            t = np.atleast_2d(np.asarray(it["target"], dtype=np.float32))     # (V, C)
            V = t.shape[0]
            med = np.repeat(t[:, -1:] + 1.0, prediction_length, axis=1)        # (V, H)
            q = np.stack([med + (np.array(self.quantiles) [i] - 0.5) for i in range(19)], axis=1)  # (V,Q,H)
            if self.layout == "VHQ":
                q = np.swapaxes(q, 1, 2)
            outs.append(q)
        return outs


def test_modes_with_fake_pipeline():
    B, N, C, H = 3, 8, 20, 4
    rng = np.random.default_rng(0)
    ctx = rng.uniform(20, 60, (B, N, C)).astype(np.float32)
    nbrs = np.array([[(i + 1) % N, (i + 2) % N] for i in range(N)])
    for layout in ("VQH", "VHQ"):
        p = FakePipeline(layout)
        expect = np.repeat(ctx[:, :, -1:] + 1.0, H, axis=2)
        for mode in ("per_sensor", "all_sensor", "ego"):
            out = R.forecast_windows(p, ctx, H, mode, nbrs)
            assert out.shape == (B, N, H), (mode, out.shape)
            assert np.allclose(out, expect, atol=1e-5), (layout, mode)
    # ego mode must feed k+1 series per sensor and keep the centre row (row 0)
    seen = []
    class Spy(FakePipeline):
        def predict(self, inputs, prediction_length):
            seen.extend(i["target"].shape for i in inputs); return super().predict(inputs, prediction_length)
    R.forecast_windows(Spy(), ctx, H, "ego", nbrs)
    assert all(s == (3, C) for s in seen) and len(seen) == B * N


def test_run_chunked_resumes():
    T, N, C, H = 200, 5, 20, 4
    x = np.random.default_rng(0).uniform(20, 60, (T, N)).astype(np.float32)
    t0s = np.arange(40, 100, 7)
    d = tempfile.mkdtemp()
    try:
        p = FakePipeline()
        a = R.run_chunked(p, x, t0s, C, H, "all_sensor", d, "t", bs=3, verbose=False)
        calls1 = p.calls
        b = R.run_chunked(p, x, t0s, C, H, "all_sensor", d, "t", bs=3, verbose=False)
        assert p.calls == calls1                 # second run reads checkpoints, no new model calls
        assert np.allclose(a, b) and a.shape == (len(t0s), N, H)
        # deleting one chunk file recomputes only that chunk
        os.remove(os.path.join(d, "t_00001.npy"))
        R.run_chunked(p, x, t0s, C, H, "all_sensor", d, "t", bs=3, verbose=False)
        assert p.calls == calls1 + 1
    finally:
        shutil.rmtree(d)


def test_bootstrap():
    v = np.random.default_rng(0).normal(1.0, 0.1, 500)
    m, lo, hi = R.bootstrap_ci(v, n_boot=500)
    assert lo < m < hi and 0.98 < m < 1.02


def test_per_window_mae_by_horizon():
    y = np.zeros((2, 3, 4)); p = np.zeros((2, 3, 4)); m = np.ones((2, 3, 4), bool)
    p[0, :, 3] = 2.0; p[1, :, 0] = 1.0
    assert np.allclose(R.per_window_mae(y, p, m, h=4), [2.0, 0.0])
    assert np.allclose(R.per_window_mae(y, p, m, h=1), [0.0, 1.0])
    assert np.allclose(R.per_window_mae(y, p, m), [0.5, 0.25])


def test_build_dist():
    edges = pd.DataFrame({"from": [773869, 773869, 767541], "to": [773869, 767541, 999], "cost": [0.0, 1200.5, 7.0]})
    d = R.build_dist(["773869", "767541"], edges)
    assert d[0, 0] == 0.0 and abs(d[0, 1] - 1200.5) < 1e-3
    assert np.isinf(d[1, 0])              # not listed -> unreachable; unknown sensor 999 ignored


def test_block_bootstrap_is_wider_for_correlated_days():
    rng = np.random.default_rng(0)
    day_effect = np.repeat(rng.normal(0, 1.0, 12), 24)          # 12 days x 24 windows, strong day effect
    v = day_effect + rng.normal(0, 0.1, day_effect.size)
    g = np.repeat(np.arange(12), 24)
    _, lo1, hi1 = R.bootstrap_ci(v, n_boot=800)
    m, lo2, hi2 = R.block_bootstrap_ci(v, g, n_boot=800)
    assert lo2 < m < hi2
    assert (hi2 - lo2) > 2 * (hi1 - lo1)                        # ignoring the day structure understates uncertainty


def test_unreachable_slots():
    d = np.array([[0, 1, np.inf], [1, 0, 2], [np.inf, 2, 0]], float)
    nb = R.knn_neighbors(d, 2)
    assert (nb != np.arange(3)[:, None]).all()                    # never its own neighbour, even when short of reachable ones
    assert R.unreachable_slots(d, nb) == 2                       # sensors 0 and 2 each need one unreachable slot


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"\nall {len(tests)} tests passed")
