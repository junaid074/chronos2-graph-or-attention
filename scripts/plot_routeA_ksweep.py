"""Redraw the Route A test figure from the saved test results (the figure printed by test run 1 carried a
stale 'validation' title; the numbers are the test numbers). Usage:  python scripts/plot_routeA_ksweep.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import ROOT, test_files

za, _ = test_files()
t = za["table1_clipped"]
ks = sorted(int(k) for k in za["ksweep_mae"])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (h, col) in zip(axes, [(15, "MAE 15"), (60, "MAE 60")]):
    ax.plot(ks, [t[f"routeA_k{k}"][col] for k in ks], "o-", color="#B8860B", label="Route A, road neighbours")
    ax.plot(ks, [t[f"routeA_k{k}_rewired"][col] for k in ks], "s--", color="#2EA4B6", label="Route A, random (rewired) neighbours")
    ax.axhline(t["chronos2_all_sensor"][col], color="#0F1530", lw=1.2, label="all 207 sensors")
    ax.axhline(t["chronos2_per_sensor"][col], color="#C0392B", lw=1.2, ls=":", label="each sensor alone")
    ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels(ks)
    ax.set_xlabel("neighbours per sensor (k)"); ax.set_ylabel("MAE (mph)"); ax.set_title(f"{h}-minute horizon")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8, loc="best")
fig.suptitle(f"METR-LA {za['evaluated_on']}, {za['windows']} windows, zero-shot Chronos-2", fontsize=10)
fig.tight_layout()
path = os.path.join(ROOT, "figures", "fig_routeA_ksweep_test.png")
fig.savefig(path, dpi=200)
print("saved", path)
