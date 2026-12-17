# Fine-grained search around MolE's configuration, all rows run so far

Around 1000 trees / `max_depth` 100 / `eta` 0.1, `subsample` 1.0, `tree_method = exact` on CPU. Every row uses the same five scaffold splits as the main table, so each learning rate is compared with the 0.1 baseline split by split. A paired t on five splits has four degrees of freedom, so |t| must exceed 2.78 for significance at the 5% level; below that the honest reading is no evidence of a difference, not a small difference.

## 1. Tree depth

A depth-100 fit on MolE grows its deepest tree to 55 levels, mean 41, so a cap of 80 or 120 never binds. Rows with extra features could in principle grow deeper trees, so each is checked rather than assumed: one fit at depth 80 on MolE's own split, against the depth-100 fit of the same row, at full precision.

| Row | Depth 100 test PR-AUC | Depth 80 | Depth 120 | Cap binds? |
|---|---|---|---|---|
| MolE | 0.7802476927958255 | 0.7802476927958255 | 0.7802476927958255 | no, identical |
| MolE + GPT-5.2 | 0.757947586321539 | 0.757947586321539 | not run | no, identical |
| MolE + GPT-5.1 | 0.6434227443283145 | 0.6434227443283145 | not run | no, identical |
| MolE + GPT-4.1 | 0.7219335540338463 | not run | not run | not checked |
| MolE + GPT-4.1-mini | 0.7683952312268374 | not run | not run | not checked |
| MolE + GPT-4o | 0.7625908541908178 | not run | not run | not checked |
| MolE + GPT-4o-mini | 0.7807710101480155 | not run | not run | not checked |
| MolE + RDKit | 0.7393133962339344 | not run | not run | not checked |
| RDKit descriptors | 0.7013278078556785 | not run | not run | not checked |

## 2. Learning rate

| Row | eta | Val. PR-AUC | Test PR-AUC | Paired diff vs 0.1 | SE | t | Better on |
|---|---|---|---|---|---|---|---|
| **MolE** | 0.1 (baseline) | 0.6486 ± 0.0534 | 0.7481 ± 0.0366 | - | - | - | - |
| | 0.05 | 0.6469 ± 0.0565 | 0.7506 ± 0.0373 | +0.0025 | 0.0040 | +0.62 | 3/5 splits |
| | 0.15 | 0.6426 ± 0.0503 | 0.7453 ± 0.0312 | -0.0028 | 0.0047 | -0.59 | 2/5 splits |
| **MolE + GPT-5.2** | 0.1 (baseline) | 0.6395 ± 0.0548 | 0.7491 ± 0.0393 | - | - | - | - |
| | 0.05 | 0.6412 ± 0.0540 | 0.7555 ± 0.0407 | +0.0064 | 0.0058 | +1.11 | 3/5 splits |
| | 0.15 | 0.6393 ± 0.0573 | 0.7533 ± 0.0368 | +0.0042 | 0.0078 | +0.54 | 2/5 splits |
| **MolE + GPT-5.1** | 0.1 (baseline) | 0.6441 ± 0.0699 | 0.7256 ± 0.0552 | - | - | - | - |
| | 0.05 | 0.6455 ± 0.0701 | 0.7269 ± 0.0576 | +0.0013 | 0.0025 | +0.54 | 3/5 splits |
| | 0.15 | 0.6531 ± 0.0653 | 0.7223 ± 0.0516 | -0.0032 | 0.0037 | -0.87 | 2/5 splits |
| **MolE + GPT-4.1** | 0.1 (baseline) | 0.6376 ± 0.0779 | 0.7486 ± 0.0308 | - | - | - | - |
| | 0.05 | 0.6215 ± 0.0815 | 0.7467 ± 0.0323 | -0.0020 | 0.0015 | -1.28 | 2/5 splits |
| | 0.15 | 0.6347 ± 0.0809 | 0.7399 ± 0.0334 | -0.0087 | 0.0045 | -1.95 | 1/5 splits |
| **MolE + GPT-4.1-mini** | 0.1 (baseline) | 0.6494 ± 0.0563 | 0.7543 ± 0.0297 | - | - | - | - |
| | 0.05 | not run | | | | | |
| | 0.15 | not run | | | | | |
| **MolE + GPT-4o** | 0.1 (baseline) | 0.6524 ± 0.0463 | 0.7504 ± 0.0344 | - | - | - | - |
| | 0.05 | not run | | | | | |
| | 0.15 | not run | | | | | |
| **MolE + GPT-4o-mini** | 0.1 (baseline) | 0.6461 ± 0.0494 | 0.7563 ± 0.0305 | - | - | - | - |
| | 0.05 | not run | | | | | |
| | 0.15 | not run | | | | | |
| **MolE + RDKit** | 0.1 (baseline) | 0.6473 ± 0.0394 | 0.7478 ± 0.0271 | - | - | - | - |
| | 0.05 | not run | | | | | |
| | 0.15 | not run | | | | | |
| **RDKit descriptors** | 0.1 (baseline) | 0.5923 ± 0.0612 | 0.6994 ± 0.0511 | - | - | - | - |
| | 0.05 | not run | | | | | |
| | 0.15 | not run | | | | | |

## 3. Does any row benefit?

- **MolE**: eta 0.05 has the highest test mean, but only by +0.0025 with t = +0.62, short of 2.78. No evidence of a difference, so 0.1 stands.
- **MolE + GPT-5.2**: eta 0.05 has the highest test mean, but only by +0.0064 with t = +1.11, short of 2.78. No evidence of a difference, so 0.1 stands.
- **MolE + GPT-5.1**: eta 0.05 has the highest test mean, but only by +0.0013 with t = +0.54, short of 2.78. No evidence of a difference, so 0.1 stands.
- **MolE + GPT-4.1**: 0.1 is already the best of the three on test. Nothing to change.

Validation is the only selector available without peeking at test, and on this data it does not predict test: across the 24-cell grid, validation and test ranks correlate -0.20 for MolE and -0.43 for MolE + GPT-5.2. So a row is only worth moving off 0.1 if it clears the significance bar on test and validation agrees, and that should be said plainly either way.

