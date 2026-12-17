# Summary table

One row per representation. Configuration is `n_estimators / max_depth / eta`, chosen by that row's own 24-configuration grid on validation PR-AUC, with `subsample` and `colsample_bytree` fixed at 1.0. `tree_method = exact` on CPU throughout.

The error bar is a bootstrap over the 120 test compounds, 4000 draws, resampling compounds so all 40 strains of a drawn compound move together. It leaves the point estimate untouched. It is **not** the spread across strains or across folds: those are narrower and measure how much strains or folds differ from each other, not how uncertain the estimate is.

| Method | Config | Val. PR-AUC | Test PR-AUC | Test bootstrap SD | Test 95% interval | Scaffold CV |
|---|---|---|---|---|---|---|
| MolE | 1000 / 100 / 0.1 | 0.7021 | 0.7802 | 0.0594 | [0.6368, 0.8697] | 0.6499 |
| MolE + gpt-5.2 | 1000 / 5 / 0.1 | 0.6949 | 0.7163 | 0.0729 | [0.5463, 0.8301] | 0.6482 |
| RDKit descriptors | 300 / 10 / 0.1 | 0.6717 | 0.6747 | 0.0784 | [0.5003, 0.7999] | 0.5914 |
| MolE + RDKit | 1000 / 5 / 0.1 | 0.7153 | 0.6716 | 0.0801 | [0.4908, 0.7996] | pending |

MolE published, for reference: validation 0.7010, test 0.7798.


`Scaffold CV` is the same configuration re-fitted over five scaffold-grouped folds: a different quantity, performance on new compounds rather than on this split, reported alongside rather than instead. It is expected to be lower, because the single split is favourable.
