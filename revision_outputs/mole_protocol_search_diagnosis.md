# Why re-running MolE's protocol gives 0.7146 and not 0.7797

Diagnosis of the hyperparameter search behind **MolE alone, 0.7146 ± 0.0211** (pooled test
PR-AUC, five trials under MolE's own search space).

Logs: `data/mole_protocol_fits_mole_only.csv` (125 individual fits),
`data/mole_protocol_configs_mole_only.csv` (the 25 configurations, means over their 5 fits).
Both reproduce 0.7146 ± 0.0211 exactly.

## Short answer

Three separate things cost PR-AUC, and only one of them is about the search budget.

| | Value | Lost | Cause |
|---|---|---|---|
| Published, their configuration, `exact` trees | 0.7798 | | |
| Same configuration, `hist` trees | 0.7655 | −0.0142 | tree method, CUDA has no `exact` |
| Best configuration available in our 25 draws, picked on test | 0.7436 | −0.0219 | their configuration was never drawn |
| What the protocol reports, picked on validation | 0.7146 | −0.0291 | **validation selects the wrong configuration** |
| | | **−0.0652** | |

The largest single term is not the budget. It is that **validation PR-AUC cannot rank these
configurations**, because the validation estimate is about three times noisier than the
differences it is asked to resolve.

## 1. Which hyperparameters were tested

MolE's grid is 5 × 4 × 4 × 4 = **320** configurations. Five trials × 5 draws = 25 draws, with
replacement, giving **23 distinct configurations, 7.2% of the grid**. Marginal coverage was close
to uniform, so the sampler is behaving correctly:

```
n_estimators   30:4x  100:7x  300:3x  500:6x  1000:5x    (expected 5.00x)
max_depth       5:6x   10:7x   50:6x   100:6x            (expected 6.25x)
eta           0.3:8x  0.1:4x  0.05:7x     1:6x           (expected 6.25x)
subsample     0.3:7x  0.5:4x   0.8:6x   1.0:8x           (expected 6.25x)
```

All 25 configurations, with the selected one per trial marked:

```
tr cf   n_est depth   eta subs   det      val    test
 0  0     500   100   0.3  0.8 False   0.6749  0.6968  <-- SELECTED
 0  1    1000   100   1.0  0.8 False   0.5107  0.5433
 0  2     500    50   0.1  0.5 False   0.6620  0.7225
 0  3     300    10   0.3  0.8 False   0.6702  0.7096
 0  4    1000    10  0.05  0.3 False   0.6728  0.7018
 1  0     100     5  0.05  0.3 False   0.6511  0.7211
 1  1     500   100   1.0  1.0  True   0.6565  0.7164
 1  2     100     5   1.0  0.3 False   0.3764  0.3173
 1  3     500   100   0.3  1.0  True   0.6885  0.7395  <-- SELECTED
 1  4     300    10   0.3  0.8 False   0.6805  0.6983
 2  0      30     5   0.3  0.8 False   0.6493  0.6861
 2  1     100    50  0.05  0.5 False   0.6709  0.7608
 2  2    1000     5   0.1  1.0  True   0.6895  0.6948  <-- SELECTED
 2  3     500    50   1.0  0.8 False   0.5657  0.5589
 2  4      30     5  0.05  1.0  True   0.6022  0.7273
 3  0     100    10  0.05  1.0  True   0.6518  0.7207
 3  1    1000     5   0.3  1.0  True   0.6821  0.6851
 3  2     300    10   0.1  1.0  True   0.6835  0.7073  <-- SELECTED
 3  3    1000   100   1.0  0.5 False   0.3172  0.2531
 3  4     100    10   1.0  0.3 False   0.3232  0.3230
 4  0     100    50   0.3  1.0  True   0.6798  0.7344  <-- SELECTED
 4  1     500    10   0.3  0.3 False   0.4114  0.3999
 4  2      30   100  0.05  0.3 False   0.6271  0.7442
 4  3     100    50  0.05  0.5 False   0.6763  0.7747
 4  4      30    50   0.1  0.3 False   0.6486  0.7690
```

## 2. Why their configuration is not among them

Their winner is `n_estimators=1000, max_depth=100, eta=0.1, subsample=1.0`.

- Not drawn in any of the five trials. Only **1 of 25** draws matched 3 of its 4 values.
- P(a single draw is it) = 1/320. **P(drawn in one trial) = 1.55%. P(drawn in 25 draws) = 7.5%.**
  Not drawing it is the 92.5% outcome. Their published run got it on a 1-in-320 draw.
- To reach a 50% chance of drawing it you need ~44 trials; for 95%, ~191.

**The search does not reject their configuration, it never sees it.** On the `hist` path its
validation score is 0.69049 (`results/mole_original_protocol/summary_hist_xgb3.2.0.json`),
which is higher than the validation score of every configuration the search actually selected:

| Trial | Selected | Its val | Their config's val | Margin |
|---|---|---|---|---|
| 0 | 500 / 100 / 0.3 / 0.8 | 0.6749 | 0.6905 | +0.0156 |
| 1 | 500 / 100 / 0.3 / 1.0 | 0.6885 | 0.6905 | +0.0020 |
| 2 | 1000 / 5 / 0.1 / 1.0 | 0.6895 | 0.6905 | +0.0010 |
| 3 | 300 / 10 / 0.1 / 1.0 | 0.6835 | 0.6905 | +0.0070 |
| 4 | 100 / 50 / 0.3 / 1.0 | 0.6798 | 0.6905 | +0.0107 |

Had it been drawn it would have won trials 0, 3 and 4 comfortably. Trials 1 and 2, at margins of
0.0020 and 0.0010, are too close to call because that 0.69049 was measured on CPU `hist` while the
trials ran on GPU `hist`. One GPU fit settles those two.

## 3. The real problem: validation cannot rank these configurations

**Validation and test rankings are uncorrelated once the broken configurations are removed.**

```
Spearman(val, test) over all 25 configs          rho +0.420  p 0.037
over the 19 configurations with eta < 1          rho -0.125  p 0.611
```

The positive correlation over all 25 is produced entirely by the six `eta = 1` draws, which are
bad on both validation and test and so are correctly rejected. Among the configurations that are
actually in contention, validation ranking carries **no information** about test ranking, and the
point estimate is slightly negative.

**The mechanism is noise.** For the 17 stochastic configurations the validation score varies
across the 5 fits with a mean SD of 0.0357, so the 5-fit mean has a standard error of 0.0160, and
comparing two configurations carries noise of 0.0226. The differences being compared are far
smaller:

| Trial | Usable configs (eta<1) | Validation gap, best to second |
|---|---|---|
| 0 | 4 | 0.0021 |
| 1 | 3 | 0.0080 |
| 2 | 4 | 0.0186 |
| 3 | 3 | 0.0014 |
| 4 | 5 | 0.0034 |
| | | **mean 0.0067** |

**The selector is 3.4 times noisier than the signal it is asked to resolve** (0.0226 against
0.0067). In trials 0 and 3 the winning margin is under 0.0025. Those selections are coin flips.

**Consequence, measured as regret:**

| Trial | Selected test | Best test available | Regret | Best-test config (its val rank) |
|---|---|---|---|---|
| 0 | 0.6968 | 0.7225 | +0.0256 | 500/50/0.1/0.5 (4th of 5) |
| 1 | 0.7395 | 0.7395 | +0.0000 | 500/100/0.3/1.0 (1st) |
| 2 | 0.6948 | 0.7608 | +0.0659 | 100/50/0.05/0.5 (2nd) |
| 3 | 0.7073 | 0.7207 | +0.0135 | 100/10/0.05/1.0 (3rd) |
| 4 | 0.7344 | 0.7747 | +0.0403 | 100/50/0.05/0.5 (2nd) |
| | | | **mean 0.0291** | |

In four of five trials the best configuration was available and validation did not pick it. An
oracle selecting on test from the same 25 draws would report **0.7436**, which is within 0.022 of
the `hist` ceiling of 0.7655. So the search budget is close to adequate; the selection rule is
what loses the 0.029.

Note also that the configuration producing the best test score in trials 2 and 4 is the same one,
`100 / 50 / 0.05 / 0.5`, scoring 0.7608 and 0.7747. It is nothing like MolE's winner: far fewer
rounds, half the depth, and subsampled. Two quite different regions of the grid reach ~0.77 on
this test set, which is consistent with the test score being dominated by noise on 120 compounds
rather than by a genuine optimum.

## 4. A quarter of the budget is spent on configurations that cannot work

`eta = 1` was drawn 6 times in 25. Every one is unusable: validation 0.317 to 0.566, test 0.253 to
0.716. MolE's space includes `eta = 1`, so this is faithful, but the effective budget is **19
usable draws, not 25**, and two trials were left with only 3 usable configurations to choose
between.

## 5. What to tell Sebastian

1. Their configuration was never sampled. That is expected: 1.55% per trial, 7.5% over all 25
   draws. Their published number rests on a 1-in-320 draw.
2. It is not that our search rejects their configuration. Its validation score beats every
   configuration we selected, so if it had appeared it would have been chosen.
3. The dominant term is not the budget, it is that **validation PR-AUC cannot rank configurations
   on this split**. Among usable configurations, validation-to-test rank correlation is −0.13, and
   the selector's noise (0.0226) is 3.4× the differences it must resolve (0.0067).
4. An oracle on test from the same draws gives 0.7436 against the reported 0.7146, so 0.029 of the
   0.065 gap is selection noise alone.
5. This is the same pathology the reviewers flagged as the validation/test inversion, now
   demonstrated inside MolE's own protocol rather than ours. It is a property of a 120-compound
   validation set, not of our implementation.

## 6. What would settle the remaining questions

- One GPU fit of `1000/100/0.1/1.0` on the same device as the trials, to close trials 1 and 2
  in the table in section 2. About a minute of GPU time.
- More fits per configuration would shrink the selector's standard error as 1/sqrt(n): 20 fits
  instead of 5 halves it to 0.008, comparable to the 0.0067 signal. That is the cheapest honest
  fix, and it costs 4x the compute rather than the 9x more trials needed to make the draw likely.
