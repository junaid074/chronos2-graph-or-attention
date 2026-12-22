# Equivalence check on the test set (post-hoc, margin +-1% of the reference MAE)

EQUIV: the whole 95% day-block interval lies inside the margin, so any true difference is smaller than it.
BETTER/WORSE: the interval excludes 0 and part of it lies outside the margin. MIXED: neither.

| Comparison (A - B) | 15 min | 30 min | 60 min |
|---|---|---|---|
| C2 all_sensor - per_sensor | [-2.94, -2.09] BETTER | [-3.89, -2.57] BETTER | [-4.41, -2.71] BETTER |
| k4: routeA - all_sensor | [+0.34, +1.03] WORSE | [+0.74, +1.61] WORSE | [+0.50, +1.52] WORSE |
| k4: routeA - rewired | [-0.93, -0.41] EQUIV | [-0.60, -0.06] EQUIV | [-0.32, +0.51] EQUIV |
| k16: routeA - all_sensor | [-0.08, +0.44] EQUIV | [-0.07, +0.54] EQUIV | [-0.58, +0.05] EQUIV |
| k16: routeA - rewired | [-0.64, -0.26] EQUIV | [-0.52, -0.07] EQUIV | [-0.56, +0.06] EQUIV |
| k32: routeA - all_sensor | [-0.15, +0.30] EQUIV | [-0.22, +0.29] EQUIV | [-0.81, -0.16] EQUIV |
| k32: routeA - rewired | [-0.42, -0.09] EQUIV | [-0.41, -0.02] EQUIV | [-0.64, -0.17] EQUIV |
| 3% C5 gat_road - zero-shot | [+3.48, +5.82] WORSE | [+4.55, +8.19] WORSE | [+3.61, +7.01] WORSE |
| 3% mlp - zero-shot | [+5.17, +8.31] WORSE | [+8.17, +13.27] WORSE | [+7.49, +13.03] WORSE |
| 3% C3a gat_road - mlp | [-2.63, -1.31] BETTER | [-4.91, -2.94] BETTER | [-5.81, -3.23] BETTER |
| 3% C3b gat_road - gat_rewired | [+0.10, +0.54] EQUIV | [-1.02, -0.54] BETTER | [-2.17, -1.61] BETTER |
| 10% C5 gat_road - zero-shot | [+0.14, +0.90] EQUIV | [-3.20, -1.25] BETTER | [-6.36, -3.77] BETTER |
| 10% mlp - zero-shot | [+0.58, +1.49] WORSE | [-1.65, +0.33] MIXED | [-6.65, -3.33] BETTER |
| 10% C3a gat_road - mlp | [-0.87, -0.15] EQUIV | [-2.23, -0.91] BETTER | [-0.67, +0.67] EQUIV |
| 10% C3b gat_road - gat_rewired | [-0.99, -0.23] EQUIV | [-1.12, -0.02] BETTER | [+0.07, +1.08] WORSE |
| 100% C5 gat_road - zero-shot | [-1.35, -0.55] BETTER | [-4.41, -2.69] BETTER | [-7.99, -5.60] BETTER |
| 100% mlp - zero-shot | [-1.06, -0.18] BETTER | [-5.22, -2.98] BETTER | [-11.79, -7.92] BETTER |
| 100% C3a gat_road - mlp | [-0.70, +0.04] EQUIV | [+0.04, +1.20] WORSE | [+2.43, +4.46] WORSE |
| 100% C3b gat_road - gat_rewired | [-1.65, -0.94] BETTER | [-0.68, +0.22] EQUIV | [+0.14, +1.16] WORSE |
