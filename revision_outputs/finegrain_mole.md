# Fine-grained search around MolE's configuration

MolE only, around 1000 trees / `max_depth` 100 / `eta` 0.1, `subsample` 1.0, `tree_method = exact` on CPU.

## 1. Tree depth near 100

A depth-100 fit grows its deepest tree to 55 levels, mean 41, so a cap of 80 or 120 never binds. The fits below are on MolE's own split, printed at full precision.

| max_depth | Test PR-AUC |
|---|---|
| 100 (baseline) | 0.7802476927958255 |
| 80 | 0.7802476927958255 |
| 120 | 0.7802476927958255 |

Result: identical to the last digit. Varying `max_depth` above roughly 55 changes nothing at all, so that part of the finer grid can be skipped.

## 2. Learning rate

Each learning rate over the same five scaffold splits, so differences are paired split by split.

| eta | Val. PR-AUC | Test PR-AUC | Paired diff vs 0.1 | SE | t |
|---|---|---|---|---|---|
| 0.1 (baseline) | 0.6486 ± 0.0534 | 0.7481 ± 0.0366 | - | - | - |
| 0.05 | 0.6469 ± 0.0565 | 0.7506 ± 0.0373 | +0.0025 | 0.0040 | +0.62 |
| 0.15 | 0.6426 ± 0.0503 | 0.7453 ± 0.0312 | -0.0028 | 0.0047 | -0.59 |

Per-split test PR-AUC:

| Split | eta 0.1 | eta 0.05 | eta 0.15 |
|---|---|---|---|
| original | 0.7802 | 0.7834 | 0.7654 |
| seed1 | 0.7312 | 0.7406 | 0.7332 |
| seed2 | 0.7406 | 0.7536 | 0.7523 |
| seed3 | 0.6997 | 0.6927 | 0.6979 |
| seed4 | 0.7887 | 0.7825 | 0.7777 |

A paired t on five splits has four degrees of freedom, so |t| must exceed 2.78 for significance at the 5% level. Treat anything below that as no evidence of a difference, not as a small difference.
