"""routeb_lib.py: Route B, a small trained adapter on top of frozen Chronos-2 (AI651 D1).

The adapter never changes Chronos-2. For every sensor and window it reads features built from:
  * the all-sensor zero-shot Chronos-2 forecast (12 steps),
  * the last 12 observed speeds, the fraction of them that were missing,
  * the mean and standard deviation of the 24-hour context,
  * time of day and time of week (sin/cos),
all z-scored with the per-sensor mean and std of the TRAINING PREFIX only. It predicts a correction in
z-space; the final forecast is  zero-shot + correction * std.  The output layer starts at zero, so an
untrained adapter reproduces the zero-shot forecast exactly.

Three variants with (almost) the same number of parameters:
  mlp          : no graph, each sensor processed on its own
  gat_road     : GATv2 over each sensor's k road neighbours (+ itself), edge feature = Gaussian road weight
  gat_rewired  : same GATv2 over a degree-preserving rewired graph; the road weights are moved with the
                 edges, so the edge-weight distribution is identical but the geometry is destroyed

Numpy parts are unit-tested locally (test_routeb_lib.py). Torch parts are checked by the notebook's
self-test cell on the GPU before any training.
"""
import copy
import numpy as np
import route_lib as R

N_LAST = 12
FEATURE_NAMES = ([f"zeroshot_t+{h}" for h in range(1, 13)] + [f"last_t-{h}" for h in range(12, 0, -1)]
                 + ["missing_frac_last12", "ctx_mean", "ctx_std", "sin_day", "cos_day", "sin_week", "cos_week"])
N_FEATURES = len(FEATURE_NAMES)   # 31


# ----------------------------------------------------------------------------- numpy: features & targets
def prefix_stats(x, mask, L):
    """Per-sensor mean and std of OBSERVED readings in the first L steps (the training prefix only)."""
    m = mask[:L].astype(np.float64)
    v = x[:L].astype(np.float64)
    cnt = np.maximum(m.sum(0), 1.0)
    mu = (v * m).sum(0) / cnt
    sd = np.sqrt((((v - mu) ** 2) * m).sum(0) / cnt)
    sd = np.where(sd < 1e-3, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def build_features(x_filled, mask, t0s, zs, slots, mu, sd, C=288):
    """X: (W, N, 31) features using only data BEFORE each t0, plus the zero-shot forecast in z-space (W, N, H)."""
    t0s = np.asarray(t0s)
    T, N = x_filled.shape
    mu3, sd3 = mu[None, :, None], sd[None, :, None]
    zsz = (zs - mu3) / sd3                                                   # (W, N, H)
    idx = t0s[:, None] + np.arange(-N_LAST, 0)[None, :]                      # (W, 12), all < t0
    last = (x_filled[idx].transpose(0, 2, 1) - mu3) / sd3                    # (W, N, 12)
    miss = 1.0 - mask[idx].transpose(0, 2, 1).mean(-1, keepdims=True)       # (W, N, 1)
    xf = x_filled.astype(np.float64)
    cs = np.vstack([np.zeros((1, N)), np.cumsum(xf, 0)])
    cs2 = np.vstack([np.zeros((1, N)), np.cumsum(xf ** 2, 0)])
    s = cs[t0s] - cs[t0s - C]                                                # sums over [t0-C, t0)
    s2 = cs2[t0s] - cs2[t0s - C]
    cmean = s / C
    cstd = np.sqrt(np.maximum(s2 / C - cmean ** 2, 0.0))
    cmean_z = ((cmean - mu[None]) / sd[None])[..., None]
    cstd_z = (cstd / sd[None])[..., None]
    sl = slots[t0s].astype(np.float64)
    tow = np.stack([np.sin(2 * np.pi * (sl % 288) / 288), np.cos(2 * np.pi * (sl % 288) / 288),
                    np.sin(2 * np.pi * sl / 2016), np.cos(2 * np.pi * sl / 2016)], -1)   # (W, 4)
    tow = np.repeat(tow[:, None, :], N, axis=1)
    X = np.concatenate([zsz, last, miss, cmean_z, cstd_z, tow], -1).astype(np.float32)
    assert X.shape[-1] == N_FEATURES
    return X, zsz.astype(np.float32)


def residual_targets(x, mask, t0s, zsz, mu, sd, H=12):
    """Correction the adapter should learn, in z-space, and its validity mask: (W, N, H) each."""
    y, m = R.gather_targets(x, mask, t0s, H)
    rz = (y - mu[None, :, None]) / sd[None, :, None] - zsz
    rz = np.where(m, rz, 0.0).astype(np.float32)
    return rz, m.astype(np.float32)


def to_mph(zs_mph, delta_z, sd, clip=(0.0, 70.0)):
    """Final forecast in mph: zero-shot + correction * std, clipped to the physical range."""
    return np.clip(zs_mph + delta_z * sd[None, :, None], *clip)


# ----------------------------------------------------------------------------- numpy: adapter graphs
def adapter_graph(dist, k, rewired=False, seed=0):
    """Dense (N, N) attention mask A (row i may attend to column j) and edge weights E.
    Every sensor attends to itself plus k neighbours. Road weights are Gaussian-kernel weights of the
    symmetrised road distance. For the rewired placebo the same per-slot weights travel with the new edges."""
    d = R._clean_dist(dist)
    d = np.minimum(d, d.T)
    w = R.gaussian_kernel_adj(d, thr=0.0)
    nb = R.knn_neighbors(dist, k)
    w_slot = np.take_along_axis(w, nb, 1)                    # (N, k) weights of the real road edges
    g = R.rewire_knn(nb, seed=seed) if rewired else nb
    N = d.shape[0]
    A = np.zeros((N, N), bool)
    E = np.zeros((N, N), np.float32)
    rows = np.repeat(np.arange(N), k)
    A[rows, g.ravel()] = True
    E[rows, g.ravel()] = w_slot.ravel()
    A[np.arange(N), np.arange(N)] = True
    E[np.arange(N), np.arange(N)] = 1.0
    return A, E, g


# ----------------------------------------------------------------------------- parameter matching
def gat_layer_params(d):
    return 3 * d * d + 7 * d        # Wl, Wr, out (with bias), edge proj (no bias), attention vector, LayerNorm


def mlp_block_params(d, hid):
    return 2 * d * hid + hid + 3 * d


def matched_hidden(d):
    """Hidden width that makes one MLP block about as large as one GATv2 layer."""
    return int(round((3 * d * d + 4 * d) / (2 * d + 1)))


# ----------------------------------------------------------------------------- torch: models & training
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAVE_TORCH = True
except ImportError:          # local numpy-only testing
    HAVE_TORCH = False

if HAVE_TORCH:
    class GATv2Layer(nn.Module):
        """Dense GATv2 (Brody et al., 2022) with a scalar edge feature, residual connection and LayerNorm."""
        def __init__(self, d=64, heads=2):
            super().__init__()
            assert d % heads == 0
            self.h, self.dk = heads, d // heads
            self.Wl = nn.Linear(d, d)
            self.Wr = nn.Linear(d, d)
            self.We = nn.Linear(1, d, bias=False)
            self.a = nn.Parameter(torch.randn(heads, self.dk) * 0.1)
            self.out = nn.Linear(d, d)
            self.norm = nn.LayerNorm(d)

        def forward(self, h, A, E):
            B, N, d = h.shape
            xl = self.Wl(h).view(B, N, self.h, self.dk)
            xr = self.Wr(h).view(B, N, self.h, self.dk)
            e = self.We(E.unsqueeze(-1)).view(N, N, self.h, self.dk)
            s = F.leaky_relu(xl[:, :, None] + xr[:, None, :] + e[None], 0.2)      # (B, Ni, Nj, h, dk)
            logits = (s * self.a).sum(-1)                                         # (B, Ni, Nj, h)
            logits = logits.masked_fill(~A[None, :, :, None], float("-inf"))
            alpha = torch.softmax(logits, dim=2)
            msg = torch.einsum("bijh,bjhd->bihd", alpha, xr).reshape(B, N, d)
            return self.norm(h + self.out(msg))

    class MLPBlock(nn.Module):
        """Per-sensor block, size-matched to a GATv2 layer; ignores the graph."""
        def __init__(self, d=64, hid=97):
            super().__init__()
            self.f1, self.f2, self.norm = nn.Linear(d, hid), nn.Linear(hid, d), nn.LayerNorm(d)

        def forward(self, h, A=None, E=None):
            return self.norm(h + self.f2(F.gelu(self.f1(h))))

    class Adapter(nn.Module):
        def __init__(self, n_features=N_FEATURES, H=12, d=64, heads=2, n_layers=2, graph=True):
            super().__init__()
            self.graph = graph
            self.inp = nn.Linear(n_features, d)
            self.layers = nn.ModuleList([GATv2Layer(d, heads) if graph else MLPBlock(d, matched_hidden(d))
                                         for _ in range(n_layers)])
            self.head = nn.Linear(d, H)
            nn.init.zeros_(self.head.weight)        # untrained adapter = zero-shot forecast
            nn.init.zeros_(self.head.bias)

        def forward(self, X, A=None, E=None):
            h = self.inp(X)
            for layer in self.layers:
                h = layer(h, A, E)
            return self.head(h)

    def n_params(model):
        return sum(p.numel() for p in model.parameters())

    def _masked_mae(p, r, m):
        return (torch.abs(p - r) * m).sum(), m.sum()

    def train_adapter(model, Xtr, Rtr, Mtr, Xva, Rva, Mva, A, E, device, epochs=60, patience=8, bs=16,
                      lr=1e-3, wd=1e-4, seed=0):
        """AdamW on masked Huber loss in z-space; early stopping on the inner-validation masked MAE.
        Returns training info; the model ends at its best inner-validation state."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        At = torch.as_tensor(A, device=device)
        Et = torch.as_tensor(E, device=device)
        T_ = lambda a: torch.as_tensor(a, device=device)

        def evaluate():
            model.eval()
            tot, cnt = 0.0, 0.0
            with torch.no_grad():
                for s in range(0, len(Xva), bs):
                    a, c = _masked_mae(model(T_(Xva[s:s + bs]), At, Et), T_(Rva[s:s + bs]), T_(Mva[s:s + bs]))
                    tot += a.item(); cnt += c.item()
            return tot / max(cnt, 1.0)

        init = best = evaluate()
        best_state, bad, hist = copy.deepcopy(model.state_dict()), 0, [init]
        ep = 0
        for ep in range(1, epochs + 1):
            model.train()
            for b in np.array_split(rng.permutation(len(Xtr)), max(1, int(np.ceil(len(Xtr) / bs)))):
                p = model(T_(Xtr[b]), At, Et)
                m = T_(Mtr[b])
                loss = (F.huber_loss(p, T_(Rtr[b]), reduction="none", delta=1.0) * m).sum() / m.sum().clamp(min=1.0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            v = evaluate()
            hist.append(v)
            if v < best - 1e-5:
                best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(best_state)
        return dict(init_inner_val_mae_z=init, best_inner_val_mae_z=best, epochs_run=ep, history=hist)

    def predict_adapter(model, X, A, E, device, bs=32):
        model.eval()
        At, Et = torch.as_tensor(A, device=device), torch.as_tensor(E, device=device)
        out = []
        with torch.no_grad():
            for s in range(0, len(X), bs):
                out.append(model(torch.as_tensor(X[s:s + bs], device=device), At, Et).cpu().numpy())
        return np.concatenate(out)

    def self_test(device, N=20, k=3, seed=0):
        """Checks that must pass on the GPU before any training. Returns a dict of results; raises on failure."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        res = {}
        # 1) attention respects the mask: changing a NON-neighbour leaves node 0 unchanged
        A = np.zeros((N, N), bool); A[np.arange(N), np.arange(N)] = True
        A[0, [1, 2, 3]] = True
        E = np.where(A, 0.5, 0.0).astype(np.float32)
        layer = GATv2Layer(16, 2).to(device).eval()
        h = torch.randn(1, N, 16, device=device)
        At, Et = torch.as_tensor(A, device=device), torch.as_tensor(E, device=device)
        with torch.no_grad():
            base = layer(h, At, Et)[0, 0]
            h2 = h.clone(); h2[0, 10] += 5.0           # 10 is not a neighbour of 0
            same = layer(h2, At, Et)[0, 0]
            h3 = h.clone(); h3[0, 2] += 5.0            # 2 is a neighbour of 0
            diff = layer(h3, At, Et)[0, 0]
        res["non_neighbour_change"] = float((base - same).abs().max())
        res["neighbour_change"] = float((base - diff).abs().max())
        assert res["non_neighbour_change"] < 1e-5, "attention leaks to non-neighbours"
        assert res["neighbour_change"] > 1e-4, "attention ignores neighbours"
        # 2) zero-initialised head: untrained adapter outputs exactly zero correction
        for graph in (True, False):
            mdl = Adapter(graph=graph).to(device).eval()
            with torch.no_grad():
                out = mdl(torch.randn(2, N, N_FEATURES, device=device), At, Et)
            assert float(out.abs().max()) == 0.0, "adapter does not start at the zero-shot forecast"
        # 3) parameter counts match
        pg, pm = n_params(Adapter(graph=True)), n_params(Adapter(graph=False))
        res["params_gat"], res["params_mlp"] = pg, pm
        assert abs(pg - pm) / pg < 0.02, f"parameter counts differ: {pg} vs {pm}"
        # 4) a tiny adapter can fit a correction (gradient path works)
        Xs = rng.normal(size=(64, N, N_FEATURES)).astype(np.float32)
        Rs = (0.5 * Xs[..., :12]).astype(np.float32)
        Ms = np.ones_like(Rs)
        info = train_adapter(Adapter(graph=True), Xs[:48], Rs[:48], Ms[:48], Xs[48:], Rs[48:], Ms[48:], A, E,
                             device, epochs=15, patience=15, bs=8, lr=3e-3)
        res["fit_init"], res["fit_best"] = info["init_inner_val_mae_z"], info["best_inner_val_mae_z"]
        assert info["best_inner_val_mae_z"] < 0.7 * info["init_inner_val_mae_z"], "adapter cannot learn a simple correction"
        return res
