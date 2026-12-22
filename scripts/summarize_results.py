"""Print the main result tables (markdown) straight from the saved test files.
Usage:  python scripts/summarize_results.py"""
from decimal import Decimal, ROUND_HALF_UP
from _common import test_files, routeb_table, sig


def r1(x):
    """Round half up to one decimal (the JSON stores two), matching the report."""
    return Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


za, rb = test_files()
t1 = za["table1_clipped"]
tb = routeb_table(rb)
H = [("15min", "MAE 15"), ("30min", "MAE 30"), ("60min", "MAE 60")]

print(f"## Test set: {za['windows']} windows, {za['span'][0][:10]} to {za['span'][1][:10]} ({za['days']} days)\n")
print("| Method | MAE 15 | MAE 30 | MAE 60 | RMSE 60 |\n|---|---|---|---|---|")
names = {"historical_average": "Historical average (slot of week)", "last_value": "Last value",
         "chronos2_per_sensor": "Chronos-2 per sensor", "chronos2_all_sensor": "Chronos-2 all-sensor"}
for k, lab in list(names.items()) + [(f"routeA_k{k}{s}", f"Route A k = {k}{' rewired' if s else ' road'}")
                                      for k in (4, 16, 32) for s in ("", "_rewired")]:
    r = t1[k]
    print(f"| {lab} | {r['MAE 15']:.3f} | {r['MAE 30']:.3f} | {r['MAE 60']:.3f} | {r['RMSE 60']:.3f} |")
for (m, d), r in tb.items():
    if d == "-":
        continue
    print(f"| Route B {m}, {d} (mean of 3 seeds) | {r['MAE 15']:.3f} | {r['MAE 30']:.3f} | {r['MAE 60']:.3f} | {r['RMSE 60']:.3f} |")

print("\n## Paired comparisons (A - B, % of B; * = 95% day-block interval excludes 0)\n")
print("| Comparison | 15 min | 30 min | 60 min |\n|---|---|---|---|")
for name, c in list(za["comparisons"].items()) + list(rb["comparisons"].items()):
    cells = [f"{r1(c[h]['rel_pct']):+}{'*' if sig(c[h].get('day_ci')) else ''}" for h, _ in H]
    print(f"| {name} | " + " | ".join(cells) + " |")
