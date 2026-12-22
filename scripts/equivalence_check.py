"""POST-HOC equivalence check (not in the pre-registered plan): is the whole 95% day-block interval of
each test comparison inside +-MARGIN% of the reference method's MAE? The 1% margin is the minimum
meaningful gain fixed in the analysis plan. Using 95% intervals is stricter than the usual 90% (TOST).
Usage:  python scripts/equivalence_check.py [margin_percent]   (writes results/test/equivalence_check.md)"""
import os, sys
from _common import ROOT, test_files, routeb_table

margin = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
za, rb = test_files()
t1, tb = za["table1_clipped"], routeb_table(rb)
HK = {"15min": "MAE 15", "30min": "MAE 30", "60min": "MAE 60"}


def ref_a(name):
    if name.startswith("C2"):
        return t1["chronos2_per_sensor"]
    k = name.split(":")[0][1:]
    return t1["chronos2_all_sensor"] if "all_sensor" in name else t1[f"routeA_k{k}_rewired"]


def ref_b(name):
    frac = name.split("%")[0] + "%"
    if name.endswith("zero-shot"):
        return tb[("zero-shot all-sensor", "-")]
    return tb[("mlp", frac)] if name.endswith("- mlp") else tb[("gat_rewired", frac)]


lines = [f"# Equivalence check on the test set (post-hoc, margin +-{margin:g}% of the reference MAE)\n",
         "EQUIV: the whole 95% day-block interval lies inside the margin, so any true difference is smaller than it.",
         "BETTER/WORSE: the interval excludes 0 and part of it lies outside the margin. MIXED: neither.\n",
         "| Comparison (A - B) | 15 min | 30 min | 60 min |", "|---|---|---|---|"]
for name, c, ref in [(n, c, ref_a(n)) for n, c in za["comparisons"].items()] + \
                    [(n, c, ref_b(n)) for n, c in rb["comparisons"].items()]:
    cells = []
    for h, col in HK.items():
        lo, hi = (100 * v / ref[col] for v in c[h]["day_ci"])
        if -margin < lo and hi < margin:
            v = "EQUIV"
        elif hi < 0:
            v = "BETTER"
        elif lo > 0:
            v = "WORSE"
        else:
            v = "MIXED"
        cells.append(f"[{lo:+.2f}, {hi:+.2f}] {v}")
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
out = "\n".join(lines) + "\n"
print(out)
with open(os.path.join(ROOT, "results", "test", "equivalence_check.md"), "w") as f:
    f.write(out)
