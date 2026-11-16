# Table 1 under MolE's published configuration, held fixed

`scripts/run_fixed_config.py --tree_method exact`. No hyperparameter search: every row uses MolE's selected configuration (n_estimators = 1000, max_depth = 100, eta = 0.1, subsample = 1.0), with raw features (NaN to 0), no standardisation, no early stopping, no column subsampling and no class weighting, on the published 957/120/120 scaffold split. Tree method: **exact trees on CPU**.

## Main table

| Representation | Features | Val pooled | Test pooled | Test per-strain | vs MolE (pooled) | Table 1 per-strain | diff vs Table 1 |
|---|---|---|---|---|---|---|---|
| MolE | 1040 | 0.7021 | 0.7802 | 0.7976 | +0.0000 | 0.6818 | +0.1158 |
| RDKit descriptors | 138 | 0.6500 | 0.7013 | 0.7109 | -0.0789 | 0.6977 | +0.0132 |
| MolE + RDKit | 1138 | 0.6854 | 0.7393 | 0.7526 | -0.0409 | 0.6861 | +0.0665 |
| MolE + GPT-4o-mini | 1078 | 0.6854 | 0.7808 | 0.7890 | +0.0005 | 0.6825 | +0.1065 |
| MolE + GPT-4.1-mini | 1163 | 0.6882 | 0.7684 | 0.7804 | -0.0119 | 0.6844 | +0.0960 |
| MolE + GPT-4o | 1306 | 0.6858 | 0.7626 | 0.7729 | -0.0177 | 0.6898 | +0.0831 |
| MolE + GPT-4.1 | 1236 | 0.6846 | 0.7219 | 0.7327 | -0.0583 | 0.6962 | +0.0365 |
| MolE + GPT-5.1 | 1549 | 0.7137 | 0.6434 | 0.6520 | -0.1368 | 0.6594 | -0.0074 |
| MolE + GPT-5.2 | 1258 | 0.6836 | 0.7579 | 0.7641 | -0.0223 | 0.7102 | +0.0539 |

## Determinism

Every row's repeated fits are identical to 10 decimal places. The configuration fixes `subsample = 1.0` and leaves `colsample_bytree = 1.0`, so nothing in the fit is stochastic and the random seed has no effect. No standard deviation is reported, because it would be exactly zero by construction rather than an estimate of anything.

| Representation | Fits | Distinct test values | Identical |
|---|---|---|---|
| MolE | 9 | 1 | True |
| RDKit descriptors | 7 | 1 | True |
| MolE + RDKit | 4 | 1 | True |
| MolE + GPT-4o-mini | 1 | 1 | True |
| MolE + GPT-4.1-mini | 1 | 1 | True |
| MolE + GPT-4o | 1 | 1 | True |
| MolE + GPT-4.1 | 1 | 1 | True |
| MolE + GPT-5.1 | 1 | 1 | True |
| MolE + GPT-5.2 | 5 | 1 | True |

## Compute

30 fits, 32.5 CPU-hours of fitting (1951 minutes), xgboost 3.2.0.
