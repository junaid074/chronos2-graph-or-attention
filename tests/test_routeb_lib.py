"""Run with:  python test_routeb_lib.py   (numpy only; torch parts are tested by the notebook's self-test cell)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd
import route_lib as R
import routeb_lib as B

rng = np.random.default_rng(0)
T, N, C, H = 3000, 10, 288, 12
idx = pd.date_range("2012-03-05", periods=T, freq="5min")
slots = R.slot_of_week(idx)
x = (50 + 10 * np.sin(np.arange(T) / 288 * 2 * np.pi)[:, None] + rng.normal(0, 3, (T, N))).astype(np.float32)
mask = rng.uniform(size=x.shape) > 0.1
x_filled = R.ffill_causal(x, mask, R.train_mean(x, mask, 1000))
t0s = np.array([400, 700, 1500, 2500])
zs = (x_filled[t0s - 1][:, :, None] + rng.normal(0, 1, (len(t0s), N, H))).astype(np.float32)


def test_prefix_stats_use_prefix_only():
    mu, sd = B.prefix_stats(x, mask, 1000)
    x2 = x.copy(); x2[1000:] += 100
    mu2, sd2 = B.prefix_stats(x2, mask, 1000)
    assert np.allclose(mu, mu2) and np.allclose(sd, sd2)
    m = mask[:1000, 3]
    assert abs(mu[3] - x[:1000, 3][m].mean()) < 1e-3


def test_features_use_only_the_past():
    mu, sd = B.prefix_stats(x, mask, 1000)
    X, zsz = B.build_features(x_filled, mask, t0s, zs, slots, mu, sd, C)
    assert X.shape == (len(t0s), N, B.N_FEATURES) and B.N_FEATURES == 31
    # for each window, change every reading at and after its t0: its features must not move
    for i, t in enumerate(t0s):
        xf3 = x_filled.copy(); m3 = mask.copy(); xf3[t:] += 50; m3[t:] = ~m3[t:]
        Xi = B.build_features(xf3, m3, [t], zs[[i]], slots, mu, sd, C)[0][0]
        assert np.allclose(Xi, X[i], atol=1e-5), f"window {i} uses data at or after t0"


def test_feature_values():
    mu, sd = B.prefix_stats(x, mask, 1000)
    X, zsz = B.build_features(x_filled, mask, t0s, zs, slots, mu, sd, C)
    w, n = 2, 4
    t = t0s[w]
    assert np.allclose(X[w, n, :12], (zs[w, n] - mu[n]) / sd[n], atol=1e-5)
    assert np.allclose(X[w, n, 12:24], (x_filled[t - 12:t, n] - mu[n]) / sd[n], atol=1e-4)
    assert abs(X[w, n, 24] - (1 - mask[t - 12:t, n].mean())) < 1e-6
    ctx = x_filled[t - C:t, n].astype(np.float64)
    assert abs(X[w, n, 25] - (ctx.mean() - mu[n]) / sd[n]) < 1e-4
    assert abs(X[w, n, 26] - ctx.std() / sd[n]) < 1e-3
    assert np.all(np.abs(X[..., 27:]) <= 1.0 + 1e-6)


def test_targets_round_trip():
    mu, sd = B.prefix_stats(x, mask, 1000)
    X, zsz = B.build_features(x_filled, mask, t0s, zs, slots, mu, sd, C)
    rz, m = B.residual_targets(x, mask, t0s, zsz, mu, sd, H)
    y, mm = R.gather_targets(x, mask, t0s, H)
    rec = B.to_mph(zs, rz, sd, clip=(-1e9, 1e9))
    assert np.allclose(rec[mm], y[mm], atol=1e-3)               # a perfect correction recovers the truth
    assert np.allclose(B.to_mph(zs, np.zeros_like(rz), sd), np.clip(zs, 0, 70))   # zero correction = zero-shot


def test_adapter_graphs():
    pts = rng.uniform(0, 100, (40, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    A, E, g = B.adapter_graph(d, 8)
    assert A.sum(1).tolist() == [9] * 40 and A.diagonal().all()
    w = R.gaussian_kernel_adj(np.minimum(d, d.T), thr=0.0)
    off = A & ~np.eye(40, dtype=bool)
    assert np.allclose(E[off], w[off])                            # real road weights on real edges
    Ar, Er, gr = B.adapter_graph(d, 8, rewired=True, seed=1)
    assert Ar.sum(1).tolist() == [9] * 40                         # same out-degree (+ self)
    assert (Ar.sum(0) == A.sum(0)).all()                          # same in-degree
    for i in range(40):                                           # same weights per sensor, moved to new edges
        assert np.allclose(np.sort(Er[i][Ar[i] & (np.arange(40) != i)]), np.sort(E[i][A[i] & (np.arange(40) != i)]))
    assert (Ar != A).sum() > 40                                   # geometry actually changed


def test_parameter_matching():
    d = 64
    assert B.matched_hidden(d) == 97
    g, m = B.gat_layer_params(d), B.mlp_block_params(d, B.matched_hidden(d))
    assert abs(g - m) / g < 0.01, (g, m)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"\nall {len(tests)} Route B tests passed")
