# Test PR-AUC at the fine-grained learning rates

Every number is the mean over the same five scaffold splits: MolE's own split and four further splits of the same 957/120/120 shape, with no Bemis-Murcko scaffold spanning two parts. Every fit uses 1000 trees, `max_depth` 100 and `subsample` 1.0, `tree_method = exact` on CPU, so the only thing that changes across a row is the learning rate. The spread is the spread of the split: with `subsample` and `colsample_bytree` at 1.0 each fit is deterministic, so there is no fit noise in it.

| Method | eta 0.05 | eta 0.1 (published) | eta 0.15 |
|---|---|---|---|
| MolE | 0.7506 ± 0.0373 | 0.7481 ± 0.0366 | 0.7453 ± 0.0312 |
| MolE + GPT-5.2 | 0.7555 ± 0.0407 | 0.7491 ± 0.0393 | 0.7533 ± 0.0368 |
| MolE + GPT-5.1 | 0.7269 ± 0.0576 | 0.7256 ± 0.0552 | 0.7223 ± 0.0516 |
| MolE + GPT-4.1 | 0.7467 ± 0.0323 | 0.7486 ± 0.0308 | 0.7399 ± 0.0334 |

## Paired against eta 0.1

The five splits are shared, so each difference is taken split by split. A paired t on five splits has four degrees of freedom, so |t| must exceed 2.78 for significance at the 5% level.

| Method | eta | Difference | SE | t | Better on | Verdict |
|---|---|---|---|---|---|---|
| MolE | 0.05 | +0.0025 | 0.0040 | +0.62 | 3/5 splits | no evidence of a difference |
| MolE | 0.15 | -0.0028 | 0.0047 | -0.59 | 2/5 splits | no evidence of a difference |
| MolE + GPT-5.2 | 0.05 | +0.0064 | 0.0058 | +1.11 | 3/5 splits | no evidence of a difference |
| MolE + GPT-5.2 | 0.15 | +0.0042 | 0.0078 | +0.54 | 2/5 splits | no evidence of a difference |
| MolE + GPT-5.1 | 0.05 | +0.0013 | 0.0025 | +0.54 | 3/5 splits | no evidence of a difference |
| MolE + GPT-5.1 | 0.15 | -0.0032 | 0.0037 | -0.87 | 2/5 splits | no evidence of a difference |
| MolE + GPT-4.1 | 0.05 | -0.0020 | 0.0015 | -1.28 | 2/5 splits | no evidence of a difference |
| MolE + GPT-4.1 | 0.15 | -0.0087 | 0.0045 | -1.95 | 1/5 splits | no evidence of a difference |

On tree depth, the other half of the suggestion: a depth-100 fit on MolE grows its deepest tree to 55 levels, so a cap of 80 or 120 never binds, and depth 80, 100 and 120 give bit-identical models, test PR-AUC 0.7802476927958255 on all three. Only a cap of 50 or below changes anything.

One caveat that applies to every row equally: the largest Bemis-Murcko scaffold family has 136 compounds, which cannot fit in a 120-compound test set, so it is in the training set of all five splits, MolE's own included. These are scores on held-out scaffolds of ordinary size, not on the hardest ones.

