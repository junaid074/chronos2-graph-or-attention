"""Tests route_lib.load_metrla_raw without network or PyTables: the download and the HDF5 read are stubbed,
so file discovery, the sensor-order check, the missing-value mask and the distance matrix are what is tested.
Run with:  python tests/test_loader.py   or   pytest tests/"""
import os, sys, types, zipfile, tempfile
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import route_lib as R


def _fake_archive(tmp):
    ids = [str(700000 + i) for i in range(207)]
    rng = np.random.default_rng(0)
    vals = rng.uniform(20, 70, (34272, 207)).astype(np.float32)
    vals[rng.uniform(size=vals.shape) < 0.081] = 0.0                     # METR-LA codes missing readings as 0
    df = pd.DataFrame(vals, index=pd.date_range("2012-03-01", periods=34272, freq="5min"),
                      columns=[int(i) for i in ids])                      # columns are ints in the real h5
    zpath = os.path.join(tmp, "metr_la.zip")
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("metr_la/metr_la.h5", b"stub")
        z.writestr("metr_la/sensor_ids_la.txt", ",".join(ids))
        rows = ["from,to,cost"] + [f"{ids[i]},{ids[j]},{abs(i - j) * 100.0}"
                                   for i in range(207) for j in range(max(0, i - 3), min(207, i + 4))]
        z.writestr("metr_la/distances_la.csv", "\n".join(rows))
    return zpath, df


def test_load_metrla_raw():
    tmp = tempfile.mkdtemp()
    zpath, df = _fake_archive(tmp)
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = lambda repo, fname, repo_type=None: zpath
    old_hub, old_read = sys.modules.get("huggingface_hub"), pd.read_hdf
    sys.modules["huggingface_hub"] = hub
    try:
        pd.read_hdf = lambda path: df
        x, mask, dist, index = R.load_metrla_raw(os.path.join(tmp, "root"))
        assert x.shape == (34272, 207) and mask.dtype == bool
        assert abs((1 - mask.mean()) - 0.081) < 0.005
        assert dist[0, 0] == 0 and dist[0, 1] == 100.0 and np.isinf(dist[0, 10])
        assert set(R.knn_neighbors(dist, 4)[10]) == {8, 9, 11, 12}
        assert isinstance(index, pd.DatetimeIndex) and index[0] == pd.Timestamp("2012-03-01")
        bad = df.copy(); bad.columns = list(reversed(bad.columns))          # sensor order mismatch must fail loudly
        pd.read_hdf = lambda path: bad
        try:
            R.load_metrla_raw(os.path.join(tmp, "root2"))
            raise AssertionError("sensor-order check did not fire")
        except RuntimeError:
            pass
    finally:
        pd.read_hdf = old_read
        if old_hub is None:
            sys.modules.pop("huggingface_hub", None)
        else:
            sys.modules["huggingface_hub"] = old_hub


if __name__ == "__main__":
    test_load_metrla_raw(); print("loader test passed")
