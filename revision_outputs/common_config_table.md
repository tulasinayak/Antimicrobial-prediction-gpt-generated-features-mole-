# Every representation at MolE's configuration, over five scaffold splits

Configuration held fixed throughout: **1000 trees, max_depth 100, eta 0.1**, `subsample` and `colsample_bytree` at 1.0, `tree_method = exact` on CPU. This is MolE's published winner and it is the same for every row, so the only thing that differs between rows is the features.

The five splits are MolE's own committed split plus four fresh scaffold splits of the same 957 / 120 / 120 shape, with no Bemis-Murcko scaffold in more than one part. Each fit is deterministic, so the ± is the spread of the split alone, with no training noise in it.

| Method | Val. PR-AUC | Test PR-AUC | Test on MolE's own split |
|---|---|---|---|
| MolE | 0.6486 ± 0.0534 | 0.7481 ± 0.0366 | 0.7802 |
| MolE + GPT-5.2 | 0.6395 ± 0.0548 | 0.7491 ± 0.0393 | 0.7579 |
| MolE + GPT-5.1 | 0.6441 ± 0.0699 | 0.7256 ± 0.0552 | 0.6434 |
| MolE + GPT-4.1 | 0.6376 ± 0.0779 | 0.7486 ± 0.0308 | 0.7219 |
| MolE + GPT-4.1-mini | 0.6494 ± 0.0563 | 0.7543 ± 0.0297 | 0.7684 |
| MolE + GPT-4o | 0.6524 ± 0.0463 | 0.7504 ± 0.0344 | 0.7626 |
| MolE + GPT-4o-mini | 0.6461 ± 0.0494 | 0.7563 ± 0.0305 | 0.7808 |
| MolE + RDKit | 0.6473 ± 0.0394 | 0.7478 ± 0.0271 | 0.7393 |
| RDKit descriptors | 0.5923 ± 0.0612 | 0.6994 ± 0.0511 | 0.7013 |

MolE published, for reference: validation 0.7010, test 0.7798, which is the `Test on MolE's own split` column for the MolE row.

Per-split test PR-AUC, in split order (`original`, then seeds 1 to 4):

| Method | splits |
|---|---|
| MolE | 0.7802, 0.7312, 0.7406, 0.6997, 0.7887 |
| MolE + GPT-5.2 | 0.7579, 0.7561, 0.7233, 0.7024, 0.8057 |
| MolE + GPT-5.1 | 0.6434, 0.7296, 0.7472, 0.7127, 0.7950 |
| MolE + GPT-4.1 | 0.7219, 0.7395, 0.7489, 0.7319, 0.8009 |
| MolE + GPT-4.1-mini | 0.7684, 0.7299, 0.7582, 0.7207, 0.7943 |
| MolE + GPT-4o | 0.7626, 0.7390, 0.7495, 0.7031, 0.7975 |
| MolE + GPT-4o-mini | 0.7808, 0.7476, 0.7547, 0.7109, 0.7876 |
| MolE + RDKit | 0.7393, 0.7292, 0.7752, 0.7180, 0.7775 |
| RDKit descriptors | 0.7013, 0.6314, 0.6973, 0.6918, 0.7753 |

One caveat that applies to every row equally: the largest Bemis-Murcko scaffold family has 136 compounds, which cannot fit in a 120-compound test set, so it is in the training set of all five splits, MolE's own included. These numbers are performance on held-out scaffolds of ordinary size, not on the hardest ones.
