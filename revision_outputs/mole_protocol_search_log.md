# Hyperparameter search log: MolE alone, MolE's protocol

Every fit below used `tree_method="hist"` on GPU. The script hardcodes it
(`scripts/run_mole_protocol_search.py`, `fit_one`), so all 125 fits share one tree method.

Raw logs: `data/mole_protocol_configs_mole_only.csv` (25 configurations, means over their
5 fits) and `data/mole_protocol_fits_mole_only.csv` (all 125 individual fits).

## 1. The search space

MolE's grid, from `workflow/02.model_training.ipynb`:

```
n_estimators   [30, 100, 300, 500, 1000]
max_depth      [5, 10, 50, 100]
eta            [0.3, 0.1, 0.05, 1]
subsample      [0.3, 0.5, 0.8, 1.0]

320 configurations in total
```

5 trials x 5 draws = 25 draws with replacement, **23 distinct configurations, 7.2% of the grid**.

## 2. Coverage per value

Each value's draw count against the uniform expectation, which checks the sampler:

```
n_estimators   30:4x  100:7x  300:3x  500:6x  1000:5x     (expected 5.00x)
max_depth      5:6x  10:7x  50:6x  100:6x                 (expected 6.25x)
eta            0.3:8x  0.1:4x  0.05:7x  1:6x              (expected 6.25x)
subsample      0.3:7x  0.5:4x  0.8:6x  1.0:8x             (expected 6.25x)
```

No value is starved, so the draws are faithful.

## 3. Every configuration drawn, with its scores

`val` and `test` are means over that configuration's 5 fits. `det` marks the
deterministic configurations (`subsample = 1.0`), which are fitted once.

```
tr cf   n_est depth   eta subs   det      val    test
 0  0     500   100  0.30  0.8 False   0.6749  0.6968  <-- SELECTED
 0  1    1000   100  1.00  0.8 False   0.5107  0.5433
 0  2     500    50  0.10  0.5 False   0.6620  0.7225
 0  3     300    10  0.30  0.8 False   0.6702  0.7096
 0  4    1000    10  0.05  0.3 False   0.6728  0.7018
 1  0     100     5  0.05  0.3 False   0.6511  0.7211
 1  1     500   100  1.00  1.0  True   0.6565  0.7164
 1  2     100     5  1.00  0.3 False   0.3764  0.3173
 1  3     500   100  0.30  1.0  True   0.6885  0.7395  <-- SELECTED
 1  4     300    10  0.30  0.8 False   0.6805  0.6983
 2  0      30     5  0.30  0.8 False   0.6493  0.6861
 2  1     100    50  0.05  0.5 False   0.6709  0.7608
 2  2    1000     5  0.10  1.0  True   0.6895  0.6948  <-- SELECTED
 2  3     500    50  1.00  0.8 False   0.5657  0.5589
 2  4      30     5  0.05  1.0  True   0.6022  0.7273
 3  0     100    10  0.05  1.0  True   0.6518  0.7207
 3  1    1000     5  0.30  1.0  True   0.6821  0.6851
 3  2     300    10  0.10  1.0  True   0.6835  0.7073  <-- SELECTED
 3  3    1000   100  1.00  0.5 False   0.3172  0.2531
 3  4     100    10  1.00  0.3 False   0.3232  0.3230
 4  0     100    50  0.30  1.0  True   0.6798  0.7344  <-- SELECTED
 4  1     500    10  0.30  0.3 False   0.4114  0.3999
 4  2      30   100  0.05  0.3 False   0.6271  0.7442
 4  3     100    50  0.05  0.5 False   0.6763  0.7747
 4  4      30    50  0.10  0.3 False   0.6486  0.7690
```

## 4. Their winning configuration is not in that list

Theirs is `n_estimators=1000, max_depth=100, eta=0.1, subsample=1.0`.

Exact matches among the 25 draws: **0**.

Draws by how many of its four values they match:

```
0 of 4 values:  10 draws
1 of 4 values:   8 draws
2 of 4 values:   6 draws
3 of 4 values:   1 draws
4 of 4 values:   0 draws
```

- P(a single draw is it) = 1/320
- P(drawn in one trial of 5 draws) = 1.55%
- P(drawn anywhere in 25 draws) = 7.5%

Missing it is the expected outcome, not a defect in the search.

## 5. The search did not reject it, it never saw it

Their configuration's validation score on this same `hist` path is **0.6905** (`results/mole_original_protocol/summary_hist_xgb3.2.0.json`),
higher than the validation score of every configuration the search selected:

| Trial | Selected | Its val | Their config's val | Margin |
|---|---|---|---|---|
| 0 | 500 / 100 / 0.3 / 0.8 | 0.6749 | 0.6905 | +0.0156 |
| 1 | 500 / 100 / 0.3 / 1.0 | 0.6885 | 0.6905 | +0.0020 |
| 2 | 1000 / 5 / 0.1 / 1.0 | 0.6895 | 0.6905 | +0.0010 |
| 3 | 300 / 10 / 0.1 / 1.0 | 0.6835 | 0.6905 | +0.0070 |
| 4 | 100 / 50 / 0.3 / 1.0 | 0.6798 | 0.6905 | +0.0107 |

Had it been drawn it would have been selected in all five trials.

## 6. What the protocol therefore reports

| Trial | Selected configuration | Val | Test |
|---|---|---|---|
| 0 | 500 / 100 / 0.3 / 0.8 | 0.6749 | 0.6968 |
| 1 | 500 / 100 / 0.3 / 1.0 | 0.6885 | 0.7395 |
| 2 | 1000 / 5 / 0.1 / 1.0 | 0.6895 | 0.6948 |
| 3 | 300 / 10 / 0.1 / 1.0 | 0.6835 | 0.7073 |
| 4 | 100 / 50 / 0.3 / 1.0 | 0.6798 | 0.7344 |

**Validation 0.6832 +/- 0.0061, test 0.7146 +/- 0.0211** over the five trials.

Five different configurations were selected, which is where the spread comes from.
For reference, the same published configuration under `hist` scores 0.7655 on test, and under `exact` 0.7802.
